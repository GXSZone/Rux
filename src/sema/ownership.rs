//! Ownership scanning, path extraction, and move/borrow argument
//! classification helpers for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on `super::{borrow, diagnostic, type_info}`
//! and `crate::core` (never imports `super` analyzer entrypoints).

use super::borrow::BorrowChecker;
use super::borrow_scope::MutBorrowOrigin;
use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::type_info::{is_struct_non_copy, is_type_copy};
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

#[inline]
pub(super) fn is_builtin_callee(cname: &str) -> bool {
    cname.starts_with("__rux_")
        || matches!(
            cname,
            "fs_write"
                | "fs_size"
                | "fs_read_byte"
                | "os_alloc_page"
                | "process_exit"
                | "__elem_borrow"
                | "to_string"
                | "String::new"
                | "String::from"
                | "String::push_str"
                | "String::push_byte"
                | "String::push"
                | "String::len"
                | "String::is_empty"
                | "String::clear"
                | "String::as_bytes"
                | "String::as_str"
                | "String::byte_at"
                | "Vec::new"
                | "Vec::with_capacity"
                | "Vec::push"
                | "Vec::pop"
                | "Vec::len"
                | "Vec::is_empty"
                | "Vec::clear"
                | "HashMap::new"
                | "HashMap::with_capacity"
                | "HashMap::insert"
                | "HashMap::get"
                | "HashMap::remove"
                | "HashMap::contains_key"
                | "HashMap::len"
                | "HashMap::is_empty"
                | "HashMap::clear"
                | "HashMap::index"
                | "Option::copied"
                | "Option::cloned"
                | "fs::write"
                | "fs::read"
                | "fs::read_to_string"
                | "fs::metadata_len"
                | "env::args"
                | "process::exit"
        )
}

pub(super) enum CallArgOwnership {
    None,
    Move(SymbolId),
    MoveField(SymbolId, Vec<SymbolId>),
    MoveIndex(SymbolId),
    BorrowToOwned(SymbolId),
    BorrowExprToOwned,
}

pub(super) fn scan_last_uses(
    table: &AstTable,
    start: usize,
    len: usize,
    depth_anchors: &mut Vec<usize>,
    sym_depths: &mut HashMap<SymbolId, usize>,
    checker: &mut BorrowChecker,
) {
    let mut saved_depths: Vec<(SymbolId, Option<usize>)> = Vec::new();
    let cur_depth = depth_anchors.len();
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, init, .. } => {
                scan_expr(table, init, idx, depth_anchors, sym_depths, checker);
                let prev = sym_depths.insert(name, cur_depth);
                saved_depths.push((name, prev));
            }
            StmtView::Move { source, dest } => {
                let anchor = effective_anchor_for(source, depth_anchors, sym_depths);
                checker.record_use(source, idx, anchor);
                let prev = sym_depths.insert(dest, cur_depth);
                saved_depths.push((dest, prev));
            }
            StmtView::Assign { value, .. } => {
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::FieldAssign { base, value, .. } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.record_use(base, idx, anchor);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::PathFieldAssign { target_expr, value } => {
                scan_expr(table, target_expr, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::IndexAssign { base, index, value } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.record_use(base, idx, anchor);
                scan_expr(table, index, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::DerefAssign { target, value } => {
                let anchor = effective_anchor_for(target, depth_anchors, sym_depths);
                checker.record_use(target, idx, anchor);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                let w_anchor = idx.max(body_start as usize + body_len as usize);
                depth_anchors.push(w_anchor);
                scan_expr(table, cond, idx, depth_anchors, sym_depths, checker);
                scan_last_uses(
                    table,
                    body_start as usize,
                    body_len as usize,
                    depth_anchors,
                    sym_depths,
                    checker,
                );
                depth_anchors.pop();
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr(table, cond, idx, depth_anchors, sym_depths, checker);
                depth_anchors.push(idx);
                scan_last_uses(
                    table,
                    then_start as usize,
                    then_len as usize,
                    depth_anchors,
                    sym_depths,
                    checker,
                );
                if else_len > 0 {
                    scan_last_uses(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        depth_anchors,
                        sym_depths,
                        checker,
                    );
                }
                depth_anchors.pop();
            }
            StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::Break | StmtView::Continue => {}
        }
    }
    for (sym, prev) in saved_depths.into_iter().rev() {
        if let Some(d) = prev {
            sym_depths.insert(sym, d);
        } else {
            sym_depths.remove(&sym);
        }
    }
}

#[inline]
fn effective_anchor_for(
    sym: SymbolId,
    depth_anchors: &[usize],
    sym_depths: &HashMap<SymbolId, usize>,
) -> Option<usize> {
    let decl_d = sym_depths.get(&sym).copied().unwrap_or(0);
    depth_anchors
        .get(decl_d..)
        .and_then(|s| s.iter().copied().max())
}

fn scan_expr(
    table: &AstTable,
    expr_id: ExprId,
    stmt_idx: usize,
    depth_anchors: &mut Vec<usize>,
    sym_depths: &mut HashMap<SymbolId, usize>,
    checker: &mut BorrowChecker,
) {
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match expr {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
            let anchor = effective_anchor_for(s, depth_anchors, sym_depths);
            checker.record_use(s, stmt_idx, anchor);
        }
        ExprView::BorrowField { base, .. } => {
            let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
            checker.record_use(base, stmt_idx, anchor);
        }
        ExprView::Deref(t)
        | ExprView::FieldAccess { base: t, .. }
        | ExprView::SliceLen(t)
        | ExprView::Try(t)
        | ExprView::Cast { expr: t, .. } => {
            scan_expr(table, t, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr(table, base, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, start, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, end, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::ArrayIndex { base, index } => {
            let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
            checker.record_use(base, stmt_idx, anchor);
            scan_expr(table, index, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr(table, base, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, index, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr(table, lhs, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, rhs, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        }
        | ExprView::Call {
            list_start,
            arg_count: list_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                scan_expr(table, item, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr(table, item, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            depth_anchors.push(stmt_idx);
            scan_last_uses(
                table,
                stmt_start as usize,
                stmt_len as usize,
                depth_anchors,
                sym_depths,
                checker,
            );
            scan_expr(table, tail, stmt_idx, depth_anchors, sym_depths, checker);
            depth_anchors.pop();
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr(table, scrutinee, stmt_idx, depth_anchors, sym_depths, checker);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr(table, arm.body, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr(table, cond, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, then_expr, stmt_idx, depth_anchors, sym_depths, checker);
            if has_else {
                scan_expr(table, else_expr, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        _ => {}
    }
}

pub(super) fn infer_init_types(table: &AstTable, init: ExprId) -> (Option<usize>, Option<usize>) {
    match table.pod.expr_node(init).map(|(v, _)| v) {
        Some(ExprView::EnumInit { enum_name, .. }) => {
            (table.enums.iter().position(|e| e.name == enum_name), None)
        }
        Some(ExprView::StructInit { struct_name, .. }) => (
            None,
            table.structs.iter().position(|s| s.name == struct_name),
        ),
        Some(ExprView::Call { callee, .. }) => {
            let cname = table.symbols.resolve(callee);
            if cname == "Vec::pop" {
                let opt_idx = table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "Option");
                return (opt_idx, None);
            }
            if cname == "__rux_fs_read_to_string" {
                let r_idx = table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "__Result_String_i32")
                    .or_else(|| {
                        table
                            .enums
                            .iter()
                            .position(|e| table.symbols.resolve(e.name) == "Result")
                    });
                return (r_idx, None);
            }
            if cname == "__rux_fs_read" {
                let r_idx = table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "__Result_Vec_u8_i32")
                    .or_else(|| {
                        table
                            .enums
                            .iter()
                            .position(|e| table.symbols.resolve(e.name) == "Result")
                    });
                return (r_idx, None);
            }
            if let Some(f) = table.functions.iter().find(|f| f.name == callee) {
                match f.return_ty.classify() {
                    TypeKind::Enum(idx) => return (Some(idx), None),
                    TypeKind::Struct(idx) => return (None, Some(idx)),
                    _ => {}
                }
            }
            (None, None)
        }
        _ => (None, None),
    }
}

fn is_known_local_or_builtin_type_prefix(table: &AstTable, pfx: &str) -> bool {
    matches!(
        pfx,
        "String"
            | "Vec"
            | "HashMap"
            | "Option"
            | "Result"
            | "str"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "isize"
            | "bool"
    ) || table
        .structs
        .iter()
        .any(|s| table.symbols.resolve(s.name) == pfx)
        || table
            .enums
            .iter()
            .any(|e| table.symbols.resolve(e.name) == pfx)
}

fn callee_matches_imports(table: &AstTable, callee: SymbolId, cname: &str) -> bool {
    if table.imports.is_empty() {
        return false;
    }
    if table
        .imports
        .iter()
        .any(|imp| imp.item_name == Some(callee))
    {
        return true;
    }
    let Some((prefix, _)) = cname.split_once("::") else {
        return false;
    };
    if is_known_local_or_builtin_type_prefix(table, prefix) {
        return false;
    }
    if prefix == "Self" {
        return true;
    }
    let type_prefix = cname.rsplit_once("::").map(|(l, _)| l).unwrap_or(prefix);
    table.imports.iter().any(|imp| {
        let mod_name = table.symbols.resolve(imp.module_name);
        if mod_name == prefix || mod_name == type_prefix {
            return true;
        }
        if let Some(item) = imp.item_name {
            let iname = table.symbols.resolve(item);
            if iname == prefix || iname == type_prefix || format!("{}::{}", mod_name, iname) == type_prefix
            {
                return true;
            }
            if let Some(rest) = cname.strip_prefix(mod_name).and_then(|s| s.strip_prefix("::")) {
                if rest == iname || rest.starts_with(&format!("{}::", iname)) {
                    return true;
                }
            }
        }
        false
    })
}

pub(super) fn verify_call_target(
    table: &AstTable,
    callee: SymbolId,
    span: Span,
    report: &mut SemaReport,
) {
    let cname = table.symbols.resolve(callee);
    if is_builtin_callee(cname)
        || table.functions.iter().any(|f| f.name == callee)
        || callee_matches_imports(table, callee, cname)
    {
        return;
    }

    let mut candidates: Vec<&str> = vec!["fs_write", "fs_size", "fs_read_byte", "os_alloc_page"];
    for f in &table.functions {
        candidates.push(table.symbols.resolve(f.name));
    }
    for imp in &table.imports {
        if let Some(it) = imp.item_name {
            candidates.push(table.symbols.resolve(it));
        }
    }
    let suggested = suggest_closest(cname, candidates.iter().copied());
    let help = suggested.map(|sug| format!("did you mean function `{}`?", sug));
    let callee_end = (span.start + cname.len() as u32).min(span.end);
    let fix = suggested.map(|sug| CodeFix {
        title: format!("Replace callee with `{}`", sug),
        span: Span::new(span.start, callee_end),
        replacement: sug.to_string(),
    });
    report.push_rich(
        "E0425",
        format!("Cannot find function `{}` in this scope", cname),
        span,
        Vec::new(),
        help,
        fix,
    );
}

pub(super) fn emit_borrow_move_error(
    table: &AstTable,
    arg_sym: SymbolId,
    callee: Option<SymbolId>,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let aname = table.symbols.resolve(arg_sym);
    let mut labels = Vec::new();
    if let Some(decl_sp) = checker.decl_span(arg_sym) {
        labels.push(DiagnosticLabel {
            span: decl_sp,
            message: format!("[1] `{}` is declared as a borrowed reference here", aname),
        });
    }
    let target_desc = callee
        .map(|c| format!("owned parameter of `{}`", table.symbols.resolve(c)))
        .unwrap_or_else(|| "owned binding".to_string());
    labels.push(DiagnosticLabel {
        span: sp,
        message: format!("[2] cannot move out of borrowed `{}` into {}", aname, target_desc),
    });
    let help = callee.map(|c| {
        format!(
            "consider changing `{}` parameter to borrow `&...` instead of taking ownership",
            table.symbols.resolve(c)
        )
    });
    report.push_rich(
        "E0507",
        format!("Cannot move out of `{}` which is behind a reference", aname),
        sp,
        labels,
        help,
        None,
    );
}

pub(super) fn emit_borrow_type_mismatch(
    table: &AstTable,
    callee: Option<SymbolId>,
    sp: Span,
    report: &mut SemaReport,
) {
    let msg = match callee {
        Some(c) => format!(
            "Mismatched types: expected owned value for `{}`, found reference",
            table.symbols.resolve(c)
        ),
        None => "Mismatched types: expected owned value, found reference".to_string(),
    };
    report.push_rich(
        "E0308",
        msg,
        sp,
        vec![DiagnosticLabel {
            span: sp,
            message: "expected owned non-Copy value, found `&...` reference".to_string(),
        }],
        Some("pass an owned value or change the expected parameter type to `&...`".to_string()),
        None,
    );
}

pub(super) fn emit_index_move_error(
    table: &AstTable,
    root_sym: SymbolId,
    sp: Span,
    report: &mut SemaReport,
) {
    let rname = if root_sym != SymbolId::NONE {
        table.symbols.resolve(root_sym)
    } else {
        "container"
    };
    report.push_rich(
        "E0507",
        format!("Cannot move out of indexed element of `{}`", rname),
        sp,
        vec![DiagnosticLabel {
            span: sp,
            message: format!("cannot move out of indexed content behind `{}`", rname),
        }],
        Some(
            "borrow the indexed element or clone/read a Copy field instead of moving ownership"
                .to_string(),
        ),
        None,
    );
}

pub(super) fn extract_index_root(table: &AstTable, mut expr_id: ExprId) -> Option<SymbolId> {
    for _ in 0..16 {
        let (view, _) = table.pod.expr_node(expr_id)?;
        match view {
            ExprView::ArrayIndex { base, .. } => return Some(base),
            ExprView::SliceIndex { base, .. } => {
                let mut cur = base;
                for _ in 0..16 {
                    match table.pod.expr_node(cur).map(|(v, _)| v) {
                        Some(
                            ExprView::Var(s)
                            | ExprView::Borrow { target: s, .. }
                            | ExprView::BorrowField { base: s, .. }
                            | ExprView::ArrayIndex { base: s, .. },
                        ) => return Some(s),
                        Some(
                            ExprView::FieldAccess { base: b, .. }
                            | ExprView::SliceIndex { base: b, .. }
                            | ExprView::Deref(b),
                        ) => cur = b,
                        _ => return Some(SymbolId::NONE),
                    }
                }
                return Some(SymbolId::NONE);
            }
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => {
                expr_id = base;
            }
            _ => return None,
        }
    }
    None
}

#[inline]
pub(super) fn extract_field_path(
    table: &AstTable,
    expr_id: ExprId,
) -> Option<(SymbolId, Vec<SymbolId>)> {
    super::type_info::extract_field_path_shared(table, expr_id)
}

pub(super) fn stmts_diverge(table: &AstTable, start: usize, len: usize) -> bool {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Return(_) | StmtView::Break | StmtView::Continue => return true,
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                let then_div = stmts_diverge(table, then_start as usize, then_len as usize);
                if else_len > 0 {
                    let else_div = stmts_diverge(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                    );
                    if then_div && else_div {
                        return true;
                    }
                } else if matches!(
                    table.pod.expr_node(cond).map(|(v, _)| v),
                    Some(ExprView::BoolLit(true))
                ) && then_div
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn detect_iter_borrowed_collection(
    table: &AstTable,
    body_start: usize,
    body_len: usize,
) -> Option<SymbolId> {
    for idx in body_start..(body_start + body_len.min(6)) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. } => {
                let Some((view, _)) = table.pod.expr_node(init) else {
                    continue;
                };
                match view {
                    ExprView::Call {
                        callee,
                        list_start,
                        arg_count,
                    } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 2 => {
                        let args = table.pod.expr_list(list_start, arg_count);
                        if let (
                            Some((
                                ExprView::Borrow {
                                    kind: BorrowKind::Shared,
                                    target,
                                },
                                _,
                            )),
                            Some((
                                ExprView::ArrayIndex { index, .. }
                                | ExprView::SliceIndex { index, .. },
                                _,
                            )),
                        ) = (table.pod.expr_node(args[0]), table.pod.expr_node(args[1]))
                        {
                            if let Some((ExprView::Var(isym), _)) = table.pod.expr_node(index) {
                                if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                    return Some(target);
                                }
                            }
                        }
                    }
                    ExprView::ArrayIndex { base, index } => {
                        if let Some((ExprView::Var(isym), _)) = table.pod.expr_node(index) {
                            if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                return Some(base);
                            }
                        }
                    }
                    ExprView::SliceIndex { base, index } => {
                        if let (Some((ExprView::Var(coll), _)), Some((ExprView::Var(isym), _))) =
                            (table.pod.expr_node(base), table.pod.expr_node(index))
                        {
                            if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                return Some(coll);
                            }
                        }
                    }
                    _ => {}
                }
            }
            StmtView::IfStmt { cond, .. } => {
                if let Some((ExprView::Binary { lhs, .. }, _)) = table.pod.expr_node(cond) {
                    if let Some((
                        ExprView::Call {
                            callee,
                            list_start,
                            arg_count,
                        },
                        _,
                    )) = table.pod.expr_node(lhs)
                    {
                        if table.symbols.resolve(callee) == "__rux_hashmap_slot_occupied"
                            && arg_count >= 1
                        {
                            let arg0 = table.pod.expr_list(list_start, arg_count)[0];
                            if let Some((
                                ExprView::Borrow { target, .. } | ExprView::Var(target),
                                _,
                            )) = table.pod.expr_node(arg0)
                            {
                                return Some(target);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn should_move_var_for_let(
    table: &AstTable,
    ty: TypeId,
    init: ExprId,
    checker: &BorrowChecker,
) -> CallArgOwnership {
    if let Some(idx_root) = extract_index_root(table, init) {
        let eff_ty = if ty != TypeId::UNKNOWN {
            Some(ty)
        } else {
            checker.infer_expr_type(table, init)
        };
        let non_copy = eff_ty.is_some_and(|t| {
            !matches!(
                t,
                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
            ) && !is_type_copy(table, t)
        });
        if non_copy {
            return CallArgOwnership::MoveIndex(idx_root);
        }
        return CallArgOwnership::None;
    }
    match table.pod.expr_node(init).map(|(v, _)| v) {
        Some(ExprView::Var(src_sym)) => {
            if checker.is_ref_var(src_sym) {
                if ty != TypeId::UNKNOWN
                    && !matches!(
                        ty,
                        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                    )
                    && !is_type_copy(table, ty)
                {
                    return CallArgOwnership::BorrowToOwned(src_sym);
                }
                return CallArgOwnership::None;
            }
            if checker.var_is_non_copy(table, src_sym) {
                return CallArgOwnership::Move(src_sym);
            }
            if ty != TypeId::UNKNOWN && !is_type_copy(table, ty) {
                return CallArgOwnership::Move(src_sym);
            }
            CallArgOwnership::None
        }
        Some(ExprView::FieldAccess { .. }) => {
            let Some((base_sym, fields)) = extract_field_path(table, init) else {
                return CallArgOwnership::None;
            };
            let eff_ty = if ty != TypeId::UNKNOWN {
                Some(ty)
            } else {
                checker.infer_expr_type(table, init)
            };
            let non_copy = eff_ty.is_some_and(|t| {
                !matches!(
                    t,
                    TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                ) && !is_type_copy(table, t)
            });
            if !non_copy {
                return CallArgOwnership::None;
            }
            if checker.is_ref_var(base_sym)
                || checker
                    .field_ref_kind_along_path(table, base_sym, &fields)
                    .is_some()
            {
                if ty != TypeId::UNKNOWN {
                    return CallArgOwnership::BorrowToOwned(base_sym);
                }
                return CallArgOwnership::None;
            }
            CallArgOwnership::MoveField(base_sym, fields)
        }
        Some(ExprView::Deref(inner)) => {
            let non_copy_deref = checker
                .infer_expr_type(table, init)
                .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t.strip_ref()));
            if non_copy_deref {
                if let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(inner) {
                    if checker.is_ref_var(src_sym) {
                        return CallArgOwnership::BorrowToOwned(src_sym);
                    }
                }
                if let Some(idx_root) = extract_index_root(table, inner) {
                    return CallArgOwnership::MoveIndex(idx_root);
                }
                if let Some((
                    ExprView::Call {
                        callee,
                        list_start,
                        arg_count,
                    },
                    _,
                )) = table.pod.expr_node(inner)
                {
                    if table.symbols.resolve(callee) == "HashMap::index" && arg_count >= 1 {
                        let recv = table.pod.expr_list(list_start, arg_count)[0];
                        let root_sym = extract_index_root(table, recv)
                            .or_else(|| match table.pod.expr_node(recv).map(|(v, _)| v) {
                                Some(
                                    ExprView::Var(s)
                                    | ExprView::Borrow { target: s, .. }
                                    | ExprView::BorrowField { base: s, .. },
                                ) => Some(s),
                                _ => None,
                            })
                            .unwrap_or(SymbolId::NONE);
                        return CallArgOwnership::MoveIndex(root_sym);
                    }
                }
            }
            CallArgOwnership::None
        }
        Some(ExprView::Borrow { .. }) => {
            if ty != TypeId::UNKNOWN
                && !matches!(
                    ty,
                    TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                )
                && !is_type_copy(table, ty)
            {
                CallArgOwnership::BorrowExprToOwned
            } else {
                CallArgOwnership::None
            }
        }
        _ => CallArgOwnership::None,
    }
}

fn classify_call_arg_ownership(
    table: &AstTable,
    callee: SymbolId,
    arg_idx: usize,
    arg_expr: ExprId,
    checker: &BorrowChecker,
) -> CallArgOwnership {
    let Some((view, _)) = table.pod.expr_node(arg_expr) else {
        return CallArgOwnership::None;
    };
    let found_fn = table
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| f.name == callee);

    if let Some(idx_root) = extract_index_root(table, arg_expr) {
        if let Some((callee_idx, func)) = found_fn {
            if arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some() {
                return CallArgOwnership::None;
            }
            if table.param_borrow(callee_idx, arg_idx).is_some() {
                return CallArgOwnership::None;
            }
            if let Some(&(_, param_ty)) = func.params.get(arg_idx) {
                if matches!(
                    param_ty,
                    TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                ) {
                    return CallArgOwnership::None;
                }
                if param_ty != TypeId::UNKNOWN {
                    let param_non_copy = match param_ty.classify() {
                        TypeKind::Struct(sidx) => is_struct_non_copy(table, sidx),
                        _ => !is_type_copy(table, param_ty),
                    };
                    if param_non_copy {
                        return CallArgOwnership::MoveIndex(idx_root);
                    }
                    return CallArgOwnership::None;
                }
            }
        }
        if checker.infer_expr_type(table, arg_expr).is_some_and(|t| {
            !matches!(
                t,
                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
            ) && !is_type_copy(table, t)
        }) {
            return CallArgOwnership::MoveIndex(idx_root);
        }
        return CallArgOwnership::None;
    }

    match view {
        ExprView::Var(arg_sym) => {
            if let Some((callee_idx, func)) = found_fn {
                if arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some()
                {
                    return CallArgOwnership::None;
                }
                if table.param_borrow(callee_idx, arg_idx).is_some() {
                    return CallArgOwnership::None;
                }
                if let Some(&(_, param_ty)) = func.params.get(arg_idx) {
                    if matches!(
                        param_ty,
                        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                    ) {
                        return CallArgOwnership::None;
                    }
                    if param_ty != TypeId::UNKNOWN {
                        let param_non_copy = match param_ty.classify() {
                            TypeKind::Struct(sidx) => is_struct_non_copy(table, sidx),
                            _ => !is_type_copy(table, param_ty),
                        };
                        if param_non_copy {
                            if checker.is_ref_var(arg_sym) {
                                return CallArgOwnership::BorrowToOwned(arg_sym);
                            }
                            return CallArgOwnership::Move(arg_sym);
                        }
                        return CallArgOwnership::None;
                    }
                }
            }
            if checker.var_is_non_copy(table, arg_sym) {
                return CallArgOwnership::Move(arg_sym);
            }
            CallArgOwnership::None
        }
        ExprView::FieldAccess { .. } => {
            let Some((base_sym, fields)) = extract_field_path(table, arg_expr) else {
                return CallArgOwnership::None;
            };
            if let Some((callee_idx, func)) = found_fn {
                if arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some()
                {
                    return CallArgOwnership::None;
                }
                if table.param_borrow(callee_idx, arg_idx).is_some() {
                    return CallArgOwnership::None;
                }
                if let Some(&(_, param_ty)) = func.params.get(arg_idx) {
                    if matches!(
                        param_ty,
                        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                    ) {
                        return CallArgOwnership::None;
                    }
                    if param_ty != TypeId::UNKNOWN {
                        let param_non_copy = match param_ty.classify() {
                            TypeKind::Struct(sidx) => is_struct_non_copy(table, sidx),
                            _ => !is_type_copy(table, param_ty),
                        };
                        if param_non_copy {
                            if checker.is_ref_var(base_sym)
                                || checker
                                    .field_ref_kind_along_path(table, base_sym, &fields)
                                    .is_some()
                            {
                                return CallArgOwnership::BorrowToOwned(base_sym);
                            }
                            return CallArgOwnership::MoveField(base_sym, fields);
                        }
                        return CallArgOwnership::None;
                    }
                }
            }
            if checker
                .infer_expr_type(table, arg_expr)
                .is_some_and(|t| !is_type_copy(table, t))
            {
                if checker.is_ref_var(base_sym)
                    || checker
                        .field_ref_kind_along_path(table, base_sym, &fields)
                        .is_some()
                {
                    return CallArgOwnership::BorrowToOwned(base_sym);
                }
                return CallArgOwnership::MoveField(base_sym, fields);
            }
            CallArgOwnership::None
        }
        ExprView::Borrow { .. } => {
            if let Some((callee_idx, func)) = found_fn {
                let explicit_owned = table
                    .fn_param_borrows
                    .get(callee_idx)
                    .and_then(|v| v.get(arg_idx))
                    .copied()
                    == Some(None);
                if explicit_owned {
                    if let Some(&(_, param_ty)) = func.params.get(arg_idx) {
                        if param_ty != TypeId::UNKNOWN
                            && !matches!(
                                param_ty,
                                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                            )
                            && !is_type_copy(table, param_ty)
                        {
                            return CallArgOwnership::BorrowExprToOwned;
                        }
                    }
                }
            }
            CallArgOwnership::None
        }
        _ => CallArgOwnership::None,
    }
}

pub(super) fn apply_call_arg_ownership(
    table: &AstTable,
    callee: SymbolId,
    arg_idx: usize,
    arg_expr: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    match classify_call_arg_ownership(table, callee, arg_idx, arg_expr, checker) {
        CallArgOwnership::None => {}
        CallArgOwnership::Move(arg_sym) => {
            checker.mark_var_moved(table, arg_sym, sp, report);
        }
        CallArgOwnership::MoveField(base_sym, fields) => {
            checker.mark_field_path_moved(table, base_sym, &fields, sp, report);
        }
        CallArgOwnership::MoveIndex(idx_root) => {
            emit_index_move_error(table, idx_root, sp, report);
        }
        CallArgOwnership::BorrowToOwned(arg_sym) => {
            emit_borrow_move_error(table, arg_sym, Some(callee), sp, checker, report);
        }
        CallArgOwnership::BorrowExprToOwned => {
            emit_borrow_type_mismatch(table, Some(callee), sp, report);
        }
    }
}

pub(super) fn consume_collection_value_arg(
    table: &AstTable,
    callee: SymbolId,
    container_sym: Option<SymbolId>,
    expected_ty: Option<TypeId>,
    arg_expr: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some((view, _)) = table.pod.expr_node(arg_expr) else {
        return;
    };
    let expected_is_ref = expected_ty.is_some_and(|t| t.is_explicit_ref());
    let expected_non_copy = !expected_is_ref
        && expected_ty.is_some_and(|t| {
            !matches!(
                t,
                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
            ) && !is_type_copy(table, t)
        });
    let fallback_unknown = expected_ty.is_none();
    if expected_ty.is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
        && checker.expr_borrowed_kind(table, arg_expr, 0) == Some(BorrowKind::Shared)
    {
        report.push_simple(
            "E0596",
            format!(
                "Cannot pass shared `&` reference where `&mut` is required by `{}`",
                table.symbols.resolve(callee)
            ),
            sp,
        );
        return;
    }
    if let Some(idx_root) = extract_index_root(table, arg_expr) {
        let is_non_copy = expected_non_copy
            || (fallback_unknown
                && checker
                    .infer_expr_type(table, arg_expr)
                    .is_some_and(|t| !is_type_copy(table, t)));
        if is_non_copy {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    match view {
        ExprView::Var(arg_sym) => {
            let is_non_copy = expected_non_copy
                || (fallback_unknown && checker.underlying_type_is_non_copy(table, arg_sym));
            if checker.is_ref_var(arg_sym) {
                if is_non_copy {
                    emit_borrow_move_error(table, arg_sym, Some(callee), sp, checker, report);
                } else if expected_ty
                    .is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
                    && checker.ref_kind(arg_sym) == Some(BorrowKind::Mutable)
                {
                    checker.acquire_container_mut_handle_loan(
                        table,
                        container_sym,
                        arg_sym,
                        sp,
                        report,
                    );
                }
            } else if is_non_copy || checker.var_is_non_copy(table, arg_sym) {
                checker.mark_var_moved(table, arg_sym, sp, report);
            }
        }
        ExprView::FieldAccess { .. } => {
            let Some((base_sym, fields)) = extract_field_path(table, arg_expr) else {
                return;
            };
            let is_non_copy = expected_non_copy
                || (fallback_unknown
                    && checker
                        .infer_expr_type(table, arg_expr)
                        .is_some_and(|t| !is_type_copy(table, t)));
            if is_non_copy {
                if checker.is_ref_var(base_sym)
                    || checker
                        .field_ref_kind_along_path(table, base_sym, &fields)
                        .is_some()
                {
                    emit_borrow_move_error(table, base_sym, Some(callee), sp, checker, report);
                } else {
                    checker.mark_field_path_moved(table, base_sym, &fields, sp, report);
                }
            }
        }
        ExprView::Borrow { .. } => {
            if expected_non_copy {
                emit_borrow_type_mismatch(table, Some(callee), sp, report);
            }
        }
        _ => {}
    }
}

pub(super) fn check_owned_rvalue_move(
    table: &AstTable,
    value: ExprId,
    target_sym: Option<SymbolId>,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    if let Some(idx_root) = extract_index_root(table, value) {
        if checker.infer_expr_type(table, value).is_some_and(|t| {
            !matches!(
                t,
                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
            ) && !is_type_copy(table, t)
        }) {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    let target_non_copy = target_sym.is_some_and(|t| checker.var_is_non_copy(table, t));
    match table.pod.expr_node(value).map(|(v, _)| v) {
        Some(ExprView::Var(src_sym)) => {
            if Some(src_sym) != target_sym {
                if checker.is_ref_var(src_sym) && target_non_copy {
                    emit_borrow_move_error(table, src_sym, None, sp, checker, report);
                } else if !checker.is_ref_var(src_sym) && checker.var_is_non_copy(table, src_sym) {
                    checker.mark_var_moved(table, src_sym, sp, report);
                }
            }
        }
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((base_sym, fields)) = extract_field_path(table, value) {
                let non_copy = checker
                    .infer_expr_type(table, value)
                    .is_some_and(|t| !is_type_copy(table, t));
                if non_copy {
                    if (checker.is_ref_var(base_sym)
                        || checker
                            .field_ref_kind_along_path(table, base_sym, &fields)
                            .is_some())
                        && target_non_copy
                    {
                        emit_borrow_move_error(table, base_sym, None, sp, checker, report);
                    } else if !checker.is_ref_var(base_sym)
                        && checker
                            .field_ref_kind_along_path(table, base_sym, &fields)
                            .is_none()
                    {
                        checker.mark_field_path_moved(table, base_sym, &fields, sp, report);
                    }
                }
            }
        }
        _ => {}
    }
}

fn push_unique_origin(out: &mut Vec<MutBorrowOrigin>, orig: MutBorrowOrigin) {
    if !out.contains(&orig) {
        out.push(orig);
    }
}

fn ty_may_contain_mut_ref(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 16 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(e) | TypeKind::Array(e, _) => ty_may_contain_mut_ref(table, e, depth + 1),
        TypeKind::Map(_, v) => ty_may_contain_mut_ref(table, v, depth + 1),
        TypeKind::Struct(sidx) => table.structs.get(sidx).is_some_and(|s| {
            s.fields.iter().enumerate().any(|(fi, f)| {
                table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable)
                    || ty_may_contain_mut_ref(table, f.ty, depth + 1)
            })
        }),
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|e| {
            e.variants.iter().any(|v| {
                v.payload_types
                    .iter()
                    .any(|&p| ty_may_contain_mut_ref(table, p, depth + 1))
            })
        }),
        _ => false,
    }
}

fn fn_ret_may_contain_mut_ref(table: &AstTable, callee: SymbolId) -> bool {
    let Some(fn_idx) = table.functions.iter().position(|f| f.name == callee) else {
        return false;
    };
    table.ret_borrow(fn_idx) == Some(BorrowKind::Mutable)
        || ty_may_contain_mut_ref(table, table.functions[fn_idx].return_ty, 0)
}

pub(super) fn extract_store_root_sym(table: &AstTable, mut expr_id: ExprId) -> Option<SymbolId> {
    for _ in 0..32 {
        match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => return Some(sym),
            ExprView::BorrowField { base, .. }
            | ExprView::ArrayIndex { base, .. } => return Some(base),
            ExprView::FieldAccess { base, .. }
            | ExprView::SliceIndex { base, .. }
            | ExprView::Deref(base) => expr_id = base,
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                expr_id = *table.pod.expr_list(list_start, arg_count).last()?;
            }
            _ => return None,
        }
    }
    None
}

fn collect_expr_mut_origins(
    table: &AstTable,
    expr_id: ExprId,
    checker: &BorrowChecker,
    out: &mut Vec<MutBorrowOrigin>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 24 {
        return;
    }
    for &o in checker.get_expr_mut_origins(expr_id) {
        push_unique_origin(out, o);
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        }
        | ExprView::BorrowField {
            kind: BorrowKind::Mutable,
            base: target,
            ..
        } => {
            for &o in checker.mut_origins_of(target) {
                push_unique_origin(out, o);
            }
            push_unique_origin(out, checker.make_mut_origin(target));
        }
        ExprView::Var(sym) => {
            for &o in checker.mut_origins_of(sym) {
                push_unique_origin(out, o);
            }
            if checker.var_scope_depth(sym) == 0
                && checker.ref_kind(sym) == Some(BorrowKind::Mutable)
            {
                push_unique_origin(out, checker.make_mut_origin(sym));
            }
        }
        ExprView::Deref(base) | ExprView::Try(base) => {
            collect_expr_mut_origins(table, base, checker, out, depth + 1);
        }
        ExprView::FieldAccess { base, .. } | ExprView::SliceIndex { base, .. } => {
            let may_contain = checker.infer_expr_type(table, expr_id).is_none_or(|t| {
                matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    || ty_may_contain_mut_ref(table, t, 0)
            });
            if may_contain {
                collect_expr_mut_origins(table, base, checker, out, depth + 1);
            }
        }
        ExprView::ArrayIndex { base, .. } => {
            let may_contain = checker.infer_expr_type(table, expr_id).is_none_or(|t| {
                matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    || ty_may_contain_mut_ref(table, t, 0)
            });
            if may_contain {
                for &o in checker.mut_origins_of(base) {
                    push_unique_origin(out, o);
                }
            }
        }
        ExprView::ArrayLit {
            list_start,
            list_len,
        }
        | ExprView::StructInit {
            list_start,
            list_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, list_len) {
                collect_expr_mut_origins(table, e, checker, out, depth + 1);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, payload_len as u16) {
                collect_expr_mut_origins(table, e, checker, out, depth + 1);
            }
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            collect_expr_mut_origins(table, then_expr, checker, out, depth + 1);
            if has_else {
                collect_expr_mut_origins(table, else_expr, checker, out, depth + 1);
            }
        }
        ExprView::Match {
            arm_start,
            arm_count,
            ..
        } => {
            for arm in table.pod.match_arms(arm_start, arm_count) {
                collect_expr_mut_origins(table, arm.body, checker, out, depth + 1);
            }
        }
        ExprView::Block { tail, .. } => {
            collect_expr_mut_origins(table, tail, checker, out, depth + 1);
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            let args = table.pod.expr_list(list_start, arg_count);
            if cname == "__elem_borrow" {
                for &e in args {
                    collect_expr_mut_origins(table, e, checker, out, depth + 1);
                }
            } else if cname == "HashMap::get" {
                if let Some(&first) = args.first() {
                    collect_expr_mut_origins(table, first, checker, out, depth + 1);
                }
            } else if fn_ret_may_contain_mut_ref(table, callee) {
                for &e in args {
                    collect_expr_mut_origins(table, e, checker, out, depth + 1);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn record_let_mut_origins(
    table: &AstTable,
    name: SymbolId,
    init: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, init, checker, &mut origins, 0);
    checker.set_mut_origins(name, origins);
}

pub(super) fn update_assign_mut_origins(
    table: &AstTable,
    target: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    checker.set_mut_origins(target, origins);
}

pub(super) fn merge_store_mut_origins(
    table: &AstTable,
    target_sym: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    checker.merge_mut_origins(target_sym, &origins);
}

pub(super) fn merge_deref_mut_origins(
    table: &AstTable,
    target: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    if !origins.is_empty() {
        let host_syms: Vec<SymbolId> = checker
            .mut_origins_of(target)
            .iter()
            .map(|o| o.sym)
            .collect();
        for hsym in host_syms {
            checker.merge_mut_origins(hsym, &origins);
        }
        checker.merge_mut_origins(target, &origins);
    }
}

fn path_has_deref_or_mut_ref_prefix(
    table: &AstTable,
    mut expr_id: ExprId,
    checker: &BorrowChecker,
) -> bool {
    let mut is_leaf = true;
    for _ in 0..32 {
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return false;
        };
        if !is_leaf
            && checker
                .infer_expr_type(table, expr_id)
                .is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
        {
            return true;
        }
        match view {
            ExprView::Deref(_) => return true,
            ExprView::FieldAccess { base, field } => {
                if !is_leaf {
                    if let Some(bty) = checker.infer_expr_type(table, base) {
                        if let TypeKind::Struct(sidx) = bty.classify() {
                            if let Some(sdef) = table.structs.get(sidx) {
                                if let Some(fi) = sdef.fields.iter().position(|f| f.name == field) {
                                    if table.struct_field_borrow(sidx, fi)
                                        == Some(BorrowKind::Mutable)
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                is_leaf = false;
                expr_id = base;
            }
            ExprView::SliceIndex { base, .. } => {
                is_leaf = false;
                expr_id = base;
            }
            ExprView::ArrayIndex { base, .. } => {
                return checker.is_ref_var(base);
            }
            ExprView::Var(sym) => {
                return checker.is_ref_var(sym);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                is_leaf = false;
                let Some(&last) = table.pod.expr_list(list_start, arg_count).last() else {
                    return false;
                };
                expr_id = last;
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn check_and_merge_direct_assign_origins(
    table: &AstTable,
    base: SymbolId,
    value: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let deref_write = checker.is_ref_var(base);
    check_mut_escape_store(table, base, value, sp, checker, report, deref_write);
    if deref_write {
        merge_deref_mut_origins(table, base, value, checker);
    } else {
        merge_store_mut_origins(table, base, value, checker);
    }
}

pub(super) fn check_and_merge_path_assign_origins(
    table: &AstTable,
    target_expr: ExprId,
    value: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(root_sym) = extract_store_root_sym(table, target_expr) else {
        return;
    };
    let deref_write =
        checker.is_ref_var(root_sym) || path_has_deref_or_mut_ref_prefix(table, target_expr, checker);
    check_mut_escape_store(table, root_sym, value, sp, checker, report, deref_write);
    if deref_write {
        merge_deref_mut_origins(table, root_sym, value, checker);
    } else {
        merge_store_mut_origins(table, root_sym, value, checker);
    }
}

pub(super) fn record_block_mut_origins(
    table: &AstTable,
    block_expr: ExprId,
    tail: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    if tail != ExprId::NONE {
        collect_expr_mut_origins(table, tail, checker, &mut origins, 0);
    }
    checker.set_expr_mut_origins(block_expr, origins);
}

pub(super) fn bind_match_arm_mut_origins(
    table: &AstTable,
    scrutinee: ExprId,
    arm: &MatchArm,
    mut_mask: u8,
    ref_mask: u8,
    checker: &mut BorrowChecker,
) {
    let mut base_origins = Vec::new();
    collect_expr_mut_origins(table, scrutinee, checker, &mut base_origins, 0);
    let scrut_root_origin = extract_store_root_sym(table, scrutinee)
        .filter(|&root| checker.is_non_ref_declared_local(root))
        .map(|root| checker.make_mut_origin(root));
    let cnt = (arm.binding_count as usize).min(arm.bindings.len());
    for bi in 0..cnt {
        let bsym = arm.bindings[bi];
        if bsym == SymbolId::NONE {
            continue;
        }
        let mut origins = base_origins.clone();
        let is_ref_mut = (ref_mask & (1u8 << bi)) != 0 && (mut_mask & (1u8 << bi)) != 0;
        if is_ref_mut {
            if let Some(ro) = scrut_root_origin {
                push_unique_origin(&mut origins, ro);
            }
        }
        if !origins.is_empty() {
            checker.merge_mut_origins(bsym, &origins);
        }
    }
}

pub(super) fn record_match_arm_mut_origins(
    table: &AstTable,
    match_expr: ExprId,
    arm_body: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, arm_body, checker, &mut origins, 0);
    if !origins.is_empty() {
        checker.extend_expr_mut_origins(match_expr, &origins);
    }
}

pub(super) fn check_mut_escape_return(
    table: &AstTable,
    expr_id: ExprId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, expr_id, checker, &mut origins, 0);
    let mut reported = Vec::new();
    for orig in origins {
        if orig.is_non_ref_local && !reported.contains(&orig.sym) {
            reported.push(orig.sym);
            let name = table.symbols.resolve(orig.sym);
            report.push_simple(
                "E0515",
                format!(
                    "Cannot return value referencing local variable `{}`",
                    name
                ),
                sp,
            );
        }
    }
}

pub(super) fn check_mut_escape_store(
    table: &AstTable,
    target_sym: SymbolId,
    value: ExprId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
    deref_write: bool,
) {
    if target_sym == SymbolId::NONE || !checker.is_declared_var(target_sym) {
        return;
    }
    let dst_depth = checker.min_effective_store_depth(target_sym, deref_write);
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    let mut reported = Vec::new();
    for orig in origins {
        if orig.is_non_ref_local
            && dst_depth < orig.decl_depth
            && !reported.contains(&orig.sym)
        {
            reported.push(orig.sym);
            let name = table.symbols.resolve(orig.sym);
            report.push_simple(
                "E0597",
                format!("`{}` does not live long enough", name),
                sp,
            );
        }
    }
}
