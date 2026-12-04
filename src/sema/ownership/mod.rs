//! Ownership scanning, path extraction, and move/borrow argument
//! classification helpers for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on `super::{borrow, diagnostic, types}`,
//! and `crate::core` (never imports `super` analyzer entrypoints).

mod closure;
mod mut_origins;
mod scan;

pub(in crate::sema) use closure::{
    apply_callable_arg_move, check_callable_local_var_call, check_closure_captures,
    check_closure_trait_method_call, check_fn_ptr_call,
};
pub(in crate::sema) use mut_origins::{check_mut_origins, extract_store_root_sym, MutOriginOp};
pub(in crate::sema) use scan::{
    detect_iter_borrowed_collection, scan_last_uses, stmts_diverge,
};

use super::borrow::{BorrowCheckOp, BorrowChecker, BorrowQuery, BorrowQueryResult};
use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::types::{
    extract_field_path_shared, is_async_builtin_callee, is_atomic_builtin_callee,
    is_struct_non_copy, is_type_copy,
};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

#[inline]
pub(in crate::sema) fn is_builtin_callee(cname: &str) -> bool {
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
                | "String::len" | "String::is_empty" | "String::capacity" | "String::clear"
                | "String::as_bytes" | "String::as_str" | "String::as_ptr" | "String::byte_at"
                | "Vec::new" | "Vec::with_capacity" | "Vec::push" | "Vec::pop"
                | "Vec::len" | "Vec::is_empty" | "Vec::capacity" | "Vec::clear"
                | "Vec::as_ptr" | "Vec::as_mut_ptr"
                | "Array::as_ptr" | "Array::as_mut_ptr"
                | "str::as_ptr" | "str::as_mut_ptr"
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
        || is_atomic_builtin_callee(cname)
        || is_async_builtin_callee(cname)
}

enum CallArgOwnership {
    None,
    Move(SymbolId),
    MoveField(SymbolId, Vec<SymbolId>),
    MoveIndex(SymbolId),
    BorrowToOwned(SymbolId),
    BorrowExprToOwned,
}

pub(in crate::sema) fn infer_init_types(
    table: &AstTable,
    init: ExprId,
) -> (Option<usize>, Option<usize>) {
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
            if iname == prefix
                || iname == type_prefix
                || format!("{}::{}", mod_name, iname) == type_prefix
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

pub(in crate::sema) fn verify_call_target(
    table: &AstTable,
    callee: SymbolId,
    span: Span,
    report: &mut SemaReport,
) {
    let cname = table.symbols.resolve(callee);
    if is_builtin_callee(cname)
        || (super::trait_sys::is_std_rt_enabled(table) && super::trait_sys::is_std_builtin_callee(cname))
        || table.functions.iter().any(|f| f.name == callee)
        || table.cold.pools().ext.view().extern_fns.iter().any(|ef| ef.local_name == callee)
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

fn emit_borrow_move_error(
    table: &AstTable,
    arg_sym: SymbolId,
    callee: Option<SymbolId>,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let aname = table.symbols.resolve(arg_sym);
    let mut labels = Vec::new();
    if let Some(decl_sp) = match checker.query(table, BorrowQuery::DeclSpan(arg_sym)) {
        BorrowQueryResult::Span(s) => s,
        _ => None,
    } {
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
        message: format!(
            "[2] cannot move out of borrowed `{}` into {}",
            aname, target_desc
        ),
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

fn emit_borrow_type_mismatch(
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

fn emit_index_move_error(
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

fn extract_index_root(
    table: &AstTable,
    mut expr_id: ExprId,
) -> Option<SymbolId> {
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
pub(in crate::sema) fn extract_field_path(
    table: &AstTable,
    expr_id: ExprId,
) -> Option<(SymbolId, Vec<SymbolId>)> {
    extract_field_path_shared(table, expr_id)
}

#[inline]
fn is_borrowed_or_copy_special(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
    )
}

pub(in crate::sema) fn check_rvalue_index_move(
    table: &AstTable,
    expr_id: ExprId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    if let Some(idx_root) = extract_index_root(table, expr_id) {
        if match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
            BorrowQueryResult::Type(t) => t,
            _ => None,
        }
        .is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t))
        {
            emit_index_move_error(table, idx_root, sp, report);
        }
    }
}

pub(in crate::sema) fn apply_let_ownership(
    table: &AstTable,
    ty: TypeId,
    init: ExprId,
    name: SymbolId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    match should_move_var_for_let(table, ty, init, checker) {
        CallArgOwnership::None => {}
        CallArgOwnership::Move(src_sym) => {
            if src_sym != name {
                checker.check(
                    table,
                    BorrowCheckOp::CheckMoveSource {
                        source: src_sym,
                        span: sp,
                    },
                    report,
                );
                checker.check(
                    table,
                    BorrowCheckOp::CopySrcTypeHintsIfMissing(src_sym, name),
                    report,
                );
            }
        }
        CallArgOwnership::MoveField(base_sym, fields) => {
            checker.check(
                table,
                BorrowCheckOp::MarkFieldPathMoved {
                    base: base_sym,
                    fields: &fields,
                    span: sp,
                },
                report,
            );
        }
        CallArgOwnership::MoveIndex(idx_root) => {
            emit_index_move_error(table, idx_root, sp, report);
        }
        CallArgOwnership::BorrowToOwned(src_sym) => {
            emit_borrow_move_error(table, src_sym, None, sp, checker, report);
        }
        CallArgOwnership::BorrowExprToOwned => {
            emit_borrow_type_mismatch(table, None, sp, report);
        }
    }
}

fn should_move_var_for_let(
    table: &AstTable,
    ty: TypeId,
    init: ExprId,
    checker: &BorrowChecker,
) -> CallArgOwnership {
    if let Some(idx_root) = extract_index_root(table, init) {
        let eff_ty = if ty != TypeId::UNKNOWN {
            Some(ty)
        } else {
            match checker.query(table, BorrowQuery::InferExprType(init)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            }
        };
        let non_copy = eff_ty.is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t));
        if non_copy {
            return CallArgOwnership::MoveIndex(idx_root);
        }
        return CallArgOwnership::None;
    }
    match table.pod.expr_node(init).map(|(v, _)| v) {
        Some(ExprView::Var(src_sym)) => {
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(src_sym)),
                BorrowQueryResult::Bool(true)
            ) {
                if ty != TypeId::UNKNOWN
                    && !is_borrowed_or_copy_special(ty)
                    && !is_type_copy(table, ty)
                {
                    return CallArgOwnership::BorrowToOwned(src_sym);
                }
                return CallArgOwnership::None;
            }
            if matches!(
                checker.query(table, BorrowQuery::VarIsNonCopy(src_sym)),
                BorrowQueryResult::Bool(true)
            ) {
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
                match checker.query(table, BorrowQuery::InferExprType(init)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
            };
            let non_copy =
                eff_ty.is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t));
            if !non_copy {
                return CallArgOwnership::None;
            }
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(base_sym)),
                BorrowQueryResult::Bool(true)
            ) || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields))
            {
                BorrowQueryResult::Borrow(b) => b,
                _ => None,
            }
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
            let non_copy_deref = match checker.query(table, BorrowQuery::InferExprType(init)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            }
            .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t.strip_ref()));
            if non_copy_deref {
                if let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(inner) {
                    if matches!(
                        checker.query(table, BorrowQuery::IsRefVar(src_sym)),
                        BorrowQueryResult::Bool(true)
                    ) {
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
                && !is_borrowed_or_copy_special(ty)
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

/// Evaluates whether a callee parameter explicitly takes ownership of a non-Copy value:
/// `Some(true)` = owned non-Copy, `Some(false)` = borrowed/Copy/no move, `None` = unknown fallback.
fn check_param_owned_non_copy(
    table: &AstTable,
    found_fn: Option<(usize, &FunctionDef)>,
    arg_idx: usize,
) -> Option<bool> {
    let (callee_idx, func) = found_fn?;
    if arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some() {
        return Some(false);
    }
    if table.param_borrow(callee_idx, arg_idx).is_some() {
        return Some(false);
    }
    let &(_, param_ty) = func.params.get(arg_idx)?;
    if is_borrowed_or_copy_special(param_ty) {
        return Some(false);
    }
    if param_ty != TypeId::UNKNOWN {
        let param_non_copy = match param_ty.classify() {
            TypeKind::Struct(sidx) => is_struct_non_copy(table, sidx),
            _ => !is_type_copy(table, param_ty),
        };
        return Some(param_non_copy);
    }
    None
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
        return match check_param_owned_non_copy(table, found_fn, arg_idx) {
            Some(true) => CallArgOwnership::MoveIndex(idx_root),
            Some(false) => CallArgOwnership::None,
            None => {
                if match checker.query(table, BorrowQuery::InferExprType(arg_expr)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t))
                {
                    CallArgOwnership::MoveIndex(idx_root)
                } else {
                    CallArgOwnership::None
                }
            }
        };
    }

    match view {
        ExprView::Var(arg_sym) => match check_param_owned_non_copy(table, found_fn, arg_idx) {
            Some(true) => {
                if matches!(
                    checker.query(table, BorrowQuery::IsRefVar(arg_sym)),
                    BorrowQueryResult::Bool(true)
                ) {
                    CallArgOwnership::BorrowToOwned(arg_sym)
                } else {
                    CallArgOwnership::Move(arg_sym)
                }
            }
            Some(false) => CallArgOwnership::None,
            None => {
                if matches!(
                    checker.query(table, BorrowQuery::VarIsNonCopy(arg_sym)),
                    BorrowQueryResult::Bool(true)
                ) {
                    CallArgOwnership::Move(arg_sym)
                } else {
                    CallArgOwnership::None
                }
            }
        },
        ExprView::FieldAccess { .. } => {
            let Some((base_sym, fields)) = extract_field_path(table, arg_expr) else {
                return CallArgOwnership::None;
            };
            let is_owned_non_copy = match check_param_owned_non_copy(table, found_fn, arg_idx) {
                Some(b) => b,
                None => match checker.query(table, BorrowQuery::InferExprType(arg_expr)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .is_some_and(|t| !is_type_copy(table, t)),
            };
            if !is_owned_non_copy {
                return CallArgOwnership::None;
            }
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(base_sym)),
                BorrowQueryResult::Bool(true)
            ) || match checker.query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields))
            {
                BorrowQueryResult::Borrow(b) => b,
                _ => None,
            }
            .is_some()
            {
                CallArgOwnership::BorrowToOwned(base_sym)
            } else {
                CallArgOwnership::MoveField(base_sym, fields)
            }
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
                            && !is_borrowed_or_copy_special(param_ty)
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

pub(in crate::sema) fn apply_call_arg_ownership(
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
            checker.check(
                table,
                BorrowCheckOp::MarkVarMoved {
                    source: arg_sym,
                    span: sp,
                },
                report,
            );
        }
        CallArgOwnership::MoveField(base_sym, fields) => {
            checker.check(
                table,
                BorrowCheckOp::MarkFieldPathMoved {
                    base: base_sym,
                    fields: &fields,
                    span: sp,
                },
                report,
            );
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

pub(in crate::sema) fn consume_collection_value_arg(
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
        && expected_ty.is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t));
    let fallback_unknown = expected_ty.is_none();
    if expected_ty.is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
        && match checker.query(table, BorrowQuery::ExprBorrowedKind(arg_expr, 0)) {
            BorrowQueryResult::Borrow(b) => b,
            _ => None,
        } == Some(BorrowKind::Shared)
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
                && match checker.query(table, BorrowQuery::InferExprType(arg_expr)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .is_some_and(|t| !is_type_copy(table, t)));
        if is_non_copy {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    match view {
        ExprView::Var(arg_sym) => {
            let is_non_copy = expected_non_copy
                || (fallback_unknown
                    && matches!(
                        checker.query(table, BorrowQuery::UnderlyingTypeIsNonCopy(arg_sym)),
                        BorrowQueryResult::Bool(true)
                    ));
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(arg_sym)),
                BorrowQueryResult::Bool(true)
            ) {
                if is_non_copy {
                    emit_borrow_move_error(table, arg_sym, Some(callee), sp, checker, report);
                } else if expected_ty
                    .is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
                    && match checker.query(table, BorrowQuery::RefKind(arg_sym)) {
                        BorrowQueryResult::Borrow(b) => b,
                        _ => None,
                    } == Some(BorrowKind::Mutable)
                {
                    checker.check(
                        table,
                        BorrowCheckOp::AcquireContainerMutHandleLoan {
                            container_sym,
                            arg_sym,
                            span: sp,
                        },
                        report,
                    );
                }
            } else if is_non_copy
                || matches!(
                    checker.query(table, BorrowQuery::VarIsNonCopy(arg_sym)),
                    BorrowQueryResult::Bool(true)
                )
            {
                checker.check(
                    table,
                    BorrowCheckOp::MarkVarMoved {
                        source: arg_sym,
                        span: sp,
                    },
                    report,
                );
            }
        }
        ExprView::FieldAccess { .. } => {
            let Some((base_sym, fields)) = extract_field_path(table, arg_expr) else {
                return;
            };
            let is_non_copy = expected_non_copy
                || (fallback_unknown
                    && match checker.query(table, BorrowQuery::InferExprType(arg_expr)) {
                        BorrowQueryResult::Type(t) => t,
                        _ => None,
                    }
                    .is_some_and(|t| !is_type_copy(table, t)));
            if is_non_copy {
                if matches!(
                    checker.query(table, BorrowQuery::IsRefVar(base_sym)),
                    BorrowQueryResult::Bool(true)
                ) || match checker
                    .query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields))
                {
                    BorrowQueryResult::Borrow(b) => b,
                    _ => None,
                }
                .is_some()
                {
                    emit_borrow_move_error(table, base_sym, Some(callee), sp, checker, report);
                } else {
                    checker.check(
                        table,
                        BorrowCheckOp::MarkFieldPathMoved {
                            base: base_sym,
                            fields: &fields,
                            span: sp,
                        },
                        report,
                    );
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

pub(in crate::sema) fn check_owned_rvalue_move(
    table: &AstTable,
    value: ExprId,
    target_sym: Option<SymbolId>,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    if let Some(idx_root) = extract_index_root(table, value) {
        if match checker.query(table, BorrowQuery::InferExprType(value)) {
            BorrowQueryResult::Type(t) => t,
            _ => None,
        }
        .is_some_and(|t| !is_borrowed_or_copy_special(t) && !is_type_copy(table, t))
        {
            emit_index_move_error(table, idx_root, sp, report);
        }
        return;
    }
    let target_non_copy = target_sym.is_some_and(|t| {
        matches!(
            checker.query(table, BorrowQuery::VarIsNonCopy(t)),
            BorrowQueryResult::Bool(true)
        )
    });
    match table.pod.expr_node(value).map(|(v, _)| v) {
        Some(ExprView::Var(src_sym)) => {
            if Some(src_sym) != target_sym {
                let is_ref = matches!(
                    checker.query(table, BorrowQuery::IsRefVar(src_sym)),
                    BorrowQueryResult::Bool(true)
                );
                if is_ref && target_non_copy {
                    emit_borrow_move_error(table, src_sym, None, sp, checker, report);
                } else if !is_ref
                    && matches!(
                        checker.query(table, BorrowQuery::VarIsNonCopy(src_sym)),
                        BorrowQueryResult::Bool(true)
                    )
                {
                    checker.check(
                        table,
                        BorrowCheckOp::MarkVarMoved {
                            source: src_sym,
                            span: sp,
                        },
                        report,
                    );
                }
            }
        }
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((base_sym, fields)) = extract_field_path(table, value) {
                let non_copy = match checker.query(table, BorrowQuery::InferExprType(value)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .is_some_and(|t| !is_type_copy(table, t));
                if non_copy {
                    let is_ref_path = matches!(
                        checker.query(table, BorrowQuery::IsRefVar(base_sym)),
                        BorrowQueryResult::Bool(true)
                    ) || match checker
                        .query(table, BorrowQuery::FieldRefKindAlongPath(base_sym, &fields))
                    {
                        BorrowQueryResult::Borrow(b) => b,
                        _ => None,
                    }
                    .is_some();
                    if is_ref_path && target_non_copy {
                        emit_borrow_move_error(table, base_sym, None, sp, checker, report);
                    } else if !is_ref_path {
                        checker.check(
                            table,
                            BorrowCheckOp::MarkFieldPathMoved {
                                base: base_sym,
                                fields: &fields,
                                span: sp,
                            },
                            report,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}
