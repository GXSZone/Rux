//! Ownership scanning, path extraction, and move/borrow argument
//! classification helpers for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on `super::{borrow, diagnostic, type_info}`,
//! and `crate::core` (never imports `super` analyzer entrypoints).

use super::borrow::{BorrowCheckOp, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp};
use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::type_info::{extract_field_path_shared, is_struct_non_copy, is_type_copy};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

#[inline]
pub(super) fn is_builtin_callee(cname: &str) -> bool {
    cname.starts_with("__rux_")
        || cname.starts_with("intrinsic::")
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
                | "f32::abs"
                | "f32::sqrt"
                | "f32::to_bits"
                | "f32::from_bits"
                | "f64::abs"
                | "f64::sqrt"
                | "f64::to_bits"
                | "f64::from_bits"
                | "ptr::null"
                | "ptr::null_mut"
                | "ptr::read"
                | "ptr::write"
                | "ptr::add"
                | "ptr::sub"
                | "ptr::offset"
                | "ptr::byte_add"
                | "ptr::byte_sub"
                | "ptr::is_null"
                | "ptr::cast"
                | "core::ptr::null"
                | "core::ptr::null_mut"
                | "core::ptr::read"
                | "core::ptr::write"
                | "core::ptr::add"
                | "core::ptr::sub"
                | "core::ptr::offset"
                | "core::ptr::byte_add"
                | "core::ptr::byte_sub"
                | "core::ptr::is_null"
                | "std::ptr::null"
                | "std::ptr::null_mut"
                | "std::ptr::read"
                | "std::ptr::write"
                | "std::ptr::add"
                | "std::ptr::sub"
                | "std::ptr::offset"
                | "std::ptr::byte_add"
                | "std::ptr::byte_sub"
                | "std::ptr::is_null"
                | "size_of"
                | "align_of"
                | "mem::size_of"
                | "mem::align_of"
                | "core::mem::size_of"
                | "core::mem::align_of"
                | "std::mem::size_of"
                | "std::mem::align_of"
        )
        || super::unsafe_check::is_atomic_builtin_callee(cname)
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
                checker.flow(FlowOp::RecordUse(source, idx, anchor));
                let prev = sym_depths.insert(dest, cur_depth);
                saved_depths.push((dest, prev));
            }
            StmtView::Assign { value, .. } => {
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::FieldAssign { base, value, .. } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(base, idx, anchor));
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign { ptr_expr: target_expr, value } => {
                scan_expr(table, target_expr, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::IndexAssign { base, index, value } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(base, idx, anchor));
                scan_expr(table, index, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::DerefAssign { target, value } => {
                let anchor = effective_anchor_for(target, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(target, idx, anchor));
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
            checker.flow(FlowOp::RecordUse(s, stmt_idx, anchor));
        }
        ExprView::BorrowField { base, .. } => {
            let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
            checker.flow(FlowOp::RecordUse(base, stmt_idx, anchor));
        }
        ExprView::Deref(t)
        | ExprView::UnaryNeg(t)
        | ExprView::UnsafeBlock(t)
        | ExprView::RawAddrOf { target: t, .. }
        | ExprView::UnionInit { value: t, .. }
        | ExprView::FieldAccess { base: t, .. }
        | ExprView::SliceLen(t)
        | ExprView::Try(t)
        | ExprView::Transmute { expr: t, .. }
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
            checker.flow(FlowOp::RecordUse(base, stmt_idx, anchor));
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
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx) {
                for op in &spec.operands {
                    if op.expr != ExprId::NONE {
                        scan_expr(table, op.expr, stmt_idx, depth_anchors, sym_depths, checker);
                    }
                    if let Some(sym) = op.out_target {
                        let anchor = effective_anchor_for(sym, depth_anchors, sym_depths);
                        checker.flow(FlowOp::RecordUse(sym, stmt_idx, anchor));
                    }
                }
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
            | "f32"
            | "f64"
            | "bool"
            | "AtomicBool"
            | "AtomicI32"
            | "AtomicU32"
            | "AtomicI64"
            | "AtomicU64"
            | "AtomicIsize"
            | "AtomicUsize"
            | "AtomicPtr"
            | "Ordering"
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
    if let Some(decl_sp) = match checker.query(table, BorrowQuery::DeclSpan(arg_sym)) { BorrowQueryResult::Span(s) => s, _ => None } {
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
    extract_field_path_shared(table, expr_id)
}

fn expr_diverges(table: &AstTable, expr_id: ExprId, depth: usize) -> bool {
    if expr_id == ExprId::NONE || depth >= 16 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return false;
    };
    match view {
        ExprView::Call { callee, .. } => table.symbols.resolve(callee) == "intrinsic::abort",
        ExprView::UnsafeBlock(inner) => expr_diverges(table, inner, depth + 1),
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            stmts_diverge(table, stmt_start as usize, stmt_len as usize)
                || expr_diverges(table, tail, depth + 1)
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            has_else
                && expr_diverges(table, then_expr, depth + 1)
                && expr_diverges(table, else_expr, depth + 1)
        }
        _ => false,
    }
}

pub(super) fn stmts_diverge(table: &AstTable, start: usize, len: usize) -> bool {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Return(_) | StmtView::Break | StmtView::Continue => return true,
            StmtView::Expr(eid) if expr_diverges(table, eid, 0) => return true,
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
            match checker.query(table, BorrowQuery::InferExprType(init)) { BorrowQueryResult::Type(t) => t, _ => None }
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
            if matches!(checker.query(table, BorrowQuery::IsRefVar(src_sym)), BorrowQueryResult::Bool(true)) {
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
            if matches!(checker.query(table, BorrowQuery::VarIsNonCopy(src_sym)), BorrowQueryResult::Bool(true)) {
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
                match checker.query(table, BorrowQuery::InferExprType(init)) { BorrowQueryResult::Type(t) => t, _ => None }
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
            if matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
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
            let non_copy_deref = match checker.query(table, BorrowQuery::InferExprType(init)) { BorrowQueryResult::Type(t) => t, _ => None }
                .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t.strip_ref()));
            if non_copy_deref {
                if let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(inner) {
                    if matches!(checker.query(table, BorrowQuery::IsRefVar(src_sym)), BorrowQueryResult::Bool(true)) {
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
        if match checker.query(table, BorrowQuery::InferExprType(arg_expr)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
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
                            if matches!(checker.query(table, BorrowQuery::IsRefVar(arg_sym)), BorrowQueryResult::Bool(true)) {
                                return CallArgOwnership::BorrowToOwned(arg_sym);
                            }
                            return CallArgOwnership::Move(arg_sym);
                        }
                        return CallArgOwnership::None;
                    }
                }
            }
            if matches!(checker.query(table, BorrowQuery::VarIsNonCopy(arg_sym)), BorrowQueryResult::Bool(true)) {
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
                            if matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                                || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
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
            if match checker.query(table, BorrowQuery::InferExprType(arg_expr)) { BorrowQueryResult::Type(t) => t, _ => None }
                .is_some_and(|t| !is_type_copy(table, t))
            {
                if matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                    || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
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
            checker.check(table, BorrowCheckOp::MarkVarMoved { source: arg_sym, span: sp }, report);
        }
        CallArgOwnership::MoveField(base_sym, fields) => {
            checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: base_sym, fields: &fields, span: sp }, report);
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
        && match checker.query(table, BorrowQuery::ExprBorrowedKind(arg_expr, 0)) { BorrowQueryResult::Borrow(b) => b, _ => None } == Some(BorrowKind::Shared)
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
                && match checker.query(table, BorrowQuery::InferExprType(arg_expr)) { BorrowQueryResult::Type(t) => t, _ => None }
                    .is_some_and(|t| !is_type_copy(table, t)));
        if is_non_copy {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    match view {
        ExprView::Var(arg_sym) => {
            let is_non_copy = expected_non_copy
                || (fallback_unknown && matches!(checker.query(table, BorrowQuery::UnderlyingTypeIsNonCopy(arg_sym)), BorrowQueryResult::Bool(true)));
            if matches!(checker.query(table, BorrowQuery::IsRefVar(arg_sym)), BorrowQueryResult::Bool(true)) {
                if is_non_copy {
                    emit_borrow_move_error(table, arg_sym, Some(callee), sp, checker, report);
                } else if expected_ty
                    .is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
                    && match checker.query(table, BorrowQuery::RefKind(arg_sym)) { BorrowQueryResult::Borrow(b) => b, _ => None } == Some(BorrowKind::Mutable)
                {
                    checker.check(table, BorrowCheckOp::AcquireContainerMutHandleLoan { container_sym: container_sym, arg_sym: arg_sym, span: sp }, report);
                }
            } else if is_non_copy || matches!(checker.query(table, BorrowQuery::VarIsNonCopy(arg_sym)), BorrowQueryResult::Bool(true)) {
                checker.check(table, BorrowCheckOp::MarkVarMoved { source: arg_sym, span: sp }, report);
            }
        }
        ExprView::FieldAccess { .. } => {
            let Some((base_sym, fields)) = extract_field_path(table, arg_expr) else {
                return;
            };
            let is_non_copy = expected_non_copy
                || (fallback_unknown
                    && match checker.query(table, BorrowQuery::InferExprType(arg_expr)) { BorrowQueryResult::Type(t) => t, _ => None }
                        .is_some_and(|t| !is_type_copy(table, t)));
            if is_non_copy {
                if matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                    || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
                        .is_some()
                {
                    emit_borrow_move_error(table, base_sym, Some(callee), sp, checker, report);
                } else {
                    checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: base_sym, fields: &fields, span: sp }, report);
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
        if match checker.query(table, BorrowQuery::InferExprType(value)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
            !matches!(
                t,
                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
            ) && !is_type_copy(table, t)
        }) {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    let target_non_copy = target_sym.is_some_and(|t| matches!(checker.query(table, BorrowQuery::VarIsNonCopy(t)), BorrowQueryResult::Bool(true)));
    match table.pod.expr_node(value).map(|(v, _)| v) {
        Some(ExprView::Var(src_sym)) => {
            if Some(src_sym) != target_sym {
                if matches!(checker.query(table, BorrowQuery::IsRefVar(src_sym)), BorrowQueryResult::Bool(true)) && target_non_copy {
                    emit_borrow_move_error(table, src_sym, None, sp, checker, report);
                } else if !matches!(checker.query(table, BorrowQuery::IsRefVar(src_sym)), BorrowQueryResult::Bool(true)) && matches!(checker.query(table, BorrowQuery::VarIsNonCopy(src_sym)), BorrowQueryResult::Bool(true)) {
                    checker.check(table, BorrowCheckOp::MarkVarMoved { source: src_sym, span: sp }, report);
                }
            }
        }
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((base_sym, fields)) = extract_field_path(table, value) {
                let non_copy = match checker.query(table, BorrowQuery::InferExprType(value)) { BorrowQueryResult::Type(t) => t, _ => None }
                    .is_some_and(|t| !is_type_copy(table, t));
                if non_copy {
                    if (matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                        || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
                            .is_some())
                        && target_non_copy
                    {
                        emit_borrow_move_error(table, base_sym, None, sp, checker, report);
                    } else if !matches!(checker.query(table, BorrowQuery::IsRefVar(base_sym)), BorrowQueryResult::Bool(true))
                        && match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields)) { BorrowQueryResult::Borrow(b) => b, _ => None }
                            .is_none()
                    {
                        checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: base_sym, fields: &fields, span: sp }, report);
                    }
                }
            }
        }
        _ => {}
    }
}

