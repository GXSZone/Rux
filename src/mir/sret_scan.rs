//! Dynamic string and aggregate `sret` scanning helpers for MIR lowering.

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, TypeId, TypeKind};
use super::agg_help::{
    agg_type_slots, build_import_aliases, is_str_like_ty, resolve_ast_callee, resolve_mir_type,
    ty_is_agg,
};
use std::collections::{HashMap, HashSet};

fn scan_expr_has_dyn_str_source(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    expr_id: ExprId,
    visited: &mut HashSet<usize>,
    depth: usize,
) -> bool {
    if expr_id == ExprId::NONE || depth >= 64 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return false;
    };
    match view {
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                stmt_start as usize,
                stmt_len as usize,
                visited,
                depth + 1,
            ) || scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                tail,
                visited,
                depth + 1,
            )
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, cond, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    then_expr,
                    visited,
                    depth + 1,
                )
                || (has_else
                    && scan_expr_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        else_expr,
                        visited,
                        depth + 1,
                    ))
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            if scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                scrutinee,
                visited,
                depth + 1,
            ) {
                return true;
            }
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            arms.into_iter().any(|arm| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    arm.body,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            if matches!(
                cname,
                "String::new"
                    | "String::from"
                    | "to_string"
                    | "__rux_fs_read_to_string"
                    | "__rux_cli_arg"
                    | "String::as_str"
                    | "String::as_bytes"
                    | "HashMap::index"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
            ) {
                return true;
            }
            let args = table.pod.expr_list(list_start, arg_count).to_vec();
            if args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            }) {
                return true;
            }
            if let Some((ctable, _, f)) =
                resolve_ast_callee(table, None, all_modules, import_aliases, callee)
            {
                let fret = resolve_mir_type(ctable, f.return_ty);
                return fret == TypeId::STRING
                    || fn_uses_str_sret_inner(ctable, all_modules, f, visited)
                    || ty_contains_str_like(ctable, fret, 0);
            }
            false
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let args = table.pod.expr_list(list_start, list_len).to_vec();
            args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            let args = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, lhs, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    rhs,
                    visited,
                    depth + 1,
                )
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, base, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    start,
                    visited,
                    depth + 1,
                )
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    end,
                    visited,
                    depth + 1,
                )
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, base, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    index,
                    visited,
                    depth + 1,
                )
        }
        ExprView::ArrayIndex { index, .. } => scan_expr_has_dyn_str_source(
            table,
            all_modules,
            import_aliases,
            index,
            visited,
            depth + 1,
        ),
        ExprView::FieldAccess { base, .. }
        | ExprView::Deref(base)
        | ExprView::SliceLen(base)
        | ExprView::Try(base) => scan_expr_has_dyn_str_source(
            table,
            all_modules,
            import_aliases,
            base,
            visited,
            depth + 1,
        ),
        _ => false,
    }
}

fn scan_stmts_has_dyn_str_source(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    start: usize,
    len: usize,
    visited: &mut HashSet<usize>,
    depth: usize,
) -> bool {
    if depth >= 64 {
        return false;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        let found = match stmt {
            StmtView::Let { ty, init, .. } => {
                let ty = resolve_mir_type(table, ty);
                (ty != TypeId::UNKNOWN && ty_is_agg(table, ty))
                    || matches!(
                        table.pod.expr_node(init).map(|(v, _)| v),
                        Some(
                            ExprView::StrLit(_)
                                | ExprView::ByteStrLit(_)
                                | ExprView::SubSlice { .. }
                        )
                    )
                    || scan_expr_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        init,
                        visited,
                        depth + 1,
                    )
            }
            StmtView::Assign { value, .. }
            | StmtView::FieldAssign { value, .. }
            | StmtView::PathFieldAssign { value, .. }
            | StmtView::DerefAssign { value, .. }
            | StmtView::Print { value, .. }
            | StmtView::Return(value)
            | StmtView::Expr(value) => scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                value,
                visited,
                depth + 1,
            ),
            StmtView::IndexAssign { index, value, .. }
            | StmtView::RawDerefAssign {
                ptr_expr: index,
                value,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    index,
                    visited,
                    depth + 1,
                ) || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    value,
                    visited,
                    depth + 1,
                )
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    cond,
                    visited,
                    depth + 1,
                ) || scan_stmts_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    then_start as usize,
                    then_len as usize,
                    visited,
                    depth + 1,
                ) || (else_len > 0
                    && scan_stmts_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        visited,
                        depth + 1,
                    ))
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    cond,
                    visited,
                    depth + 1,
                ) || scan_stmts_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    body_start as usize,
                    body_len as usize,
                    visited,
                    depth + 1,
                )
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue => false,
        };
        if found {
            return true;
        }
    }
    false
}

fn fn_uses_str_sret_inner(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
    visited: &mut HashSet<usize>,
) -> bool {
    let ret_ty = resolve_mir_type(table, func.return_ty);
    if !matches!(ret_ty, TypeId::STR | TypeId::BYTES) || func.params.len() >= 255 {
        return false;
    }
    let ptr = func as *const FunctionDef as usize;
    if !visited.insert(ptr) {
        return false;
    }
    if func.receiver_struct.is_some()
        || func.params.iter().any(|&(_, raw_pty)| {
            let pty = resolve_mir_type(table, raw_pty);
            is_str_like_ty(pty)
                || matches!(
                    pty.classify(),
                    TypeKind::Struct(_)
                        | TypeKind::Enum(_)
                        | TypeKind::Vec(_)
                        | TypeKind::Map(_, _)
                        | TypeKind::Array(_, _)
                )
        })
    {
        return true;
    }
    let import_aliases = build_import_aliases(table);
    scan_stmts_has_dyn_str_source(
        table,
        all_modules,
        &import_aliases,
        func.stmt_start as usize,
        func.stmt_len as usize,
        visited,
        0,
    )
}

pub(in crate::mir) fn ty_contains_str_like(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 16 {
        return false;
    }
    let ty = resolve_mir_type(table, ty);
    if is_str_like_ty(ty) {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(elem) | TypeKind::Array(elem, _) => {
            ty_contains_str_like(table, elem, depth + 1)
        }
        TypeKind::Map(k, v) => {
            ty_contains_str_like(table, k, depth + 1)
                || ty_contains_str_like(table, v, depth + 1)
        }
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .map(|s| {
                s.fields
                    .iter()
                    .any(|f| ty_contains_str_like(table, f.ty, depth + 1))
            })
            .unwrap_or(false),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| {
                e.variants.iter().any(|v| {
                    v.payload_types
                        .iter()
                        .any(|&pty| ty_contains_str_like(table, pty, depth + 1))
                })
            })
            .unwrap_or(false),
        _ => false,
    }
}

pub(in crate::mir) fn fn_uses_str_sret(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
) -> bool {
    let mut visited = HashSet::new();
    fn_uses_str_sret_inner(table, all_modules, func, &mut visited)
}

pub(in crate::mir) fn fn_effective_return_ty(table: &AstTable, func: &FunctionDef) -> TypeId {
    let ret_ty = resolve_mir_type(table, func.return_ty);
    if ret_ty.borrow_kind().is_some() {
        return ret_ty;
    }
    let fn_idx = table
        .functions
        .iter()
        .position(|f| std::ptr::eq(f, func))
        .or_else(|| {
            table
                .functions
                .iter()
                .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
        });
    if fn_idx.and_then(|idx| table.ret_borrow(idx)) == Some(BorrowKind::Mutable) {
        TypeId::ref_of_elem(ret_ty, BorrowKind::Mutable)
    } else {
        ret_ty
    }
}

pub(in crate::mir) fn fn_uses_agg_sret(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
) -> Option<(TypeId, u16)> {
    if func.params.len() >= 255 {
        return None;
    }
    let eff_ret = fn_effective_return_ty(table, func);
    if eff_ret.borrow_kind() == Some(BorrowKind::Mutable) {
        return Some((eff_ret, 2));
    }
    if matches!(eff_ret.strip_ref(), TypeId::STR | TypeId::BYTES) {
        return fn_uses_str_sret(table, all_modules, func).then_some((eff_ret, 4));
    }
    if ty_is_agg(table, eff_ret) {
        return Some((eff_ret, agg_type_slots(table, eff_ret).max(1)));
    }
    None
}
