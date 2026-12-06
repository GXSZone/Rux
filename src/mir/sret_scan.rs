//! Dynamic string and aggregate `sret` scanning helpers for MIR lowering.

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, TypeId, TypeKind};
use super::agg_help::{
    agg_type_slots, build_import_aliases, is_str_like_ty, resolve_ast_callee, resolve_mir_type,
    ty_is_agg,
};
use super::ir::CallArgEntry;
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
                    | "String::clone"
                    | "to_string"
                    | "str::to_string"
                    | "String::to_string"
                    | "str::to_owned"
                    | "to_owned"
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
        }
        | ExprView::TupleLit {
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
        ExprView::Closure { env_init, .. }
        | ExprView::DynCoerce { expr: env_init, .. }
        | ExprView::AsyncBlock { env_init, .. } => {
            scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                env_init,
                visited,
                depth + 1,
            )
        }
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        }
        | ExprView::DynCall {
            receiver: fn_expr,
            list_start,
            arg_count,
            ..
        } => {
            let args = table.pod.expr_list(list_start, arg_count).to_vec();
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, fn_expr, visited, depth + 1)
                || args.into_iter().any(|a| {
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
        | ExprView::Await { future_expr: base, .. }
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
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => false,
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
    if table
        .cold
        .query_crate_attr(crate::core::cold_meta::CrateAttrQuery::RlibCrate)
        || all_modules.iter().any(|(_, m)| {
            m.cold
                .query_crate_attr(crate::core::cold_meta::CrateAttrQuery::RlibCrate)
        })
        || func.stmt_len == 0
    {
        return true;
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
    if let Some(tidx) = ty.tuple_idx() {
        return table.cold.tuple_meta(tidx).is_some_and(|m| {
            m.elem_types
                .iter()
                .any(|&et| ty_contains_str_like(table, et, depth + 1))
        });
    }
    if let Some(cidx) = ty.closure_idx() {
        return table.cold.closure_meta(cidx).is_some_and(|m| {
            m.captures
                .iter()
                .any(|c| ty_contains_str_like(table, c.ty, depth + 1))
        });
    }
    if let Some(midx) = ty.future_sm_idx() {
        return super::b2_meta::resolve_async_state_struct(table, &[], midx).is_some_and(
            |(ct, _, sdef)| {
                sdef.fields
                    .iter()
                    .any(|f| ty_contains_str_like(ct, f.ty, depth + 1))
            },
        );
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
    match fn_idx.and_then(|idx| table.ret_borrow(idx)) {
        Some(BorrowKind::Mutable) => TypeId::ref_of_elem(ret_ty, BorrowKind::Mutable),
        Some(BorrowKind::Shared)
            if ret_ty.borrow_kind().is_none()
                && crate::mir::agg_help::ty_needs_ref_identity(table, ret_ty, 0) =>
        {
            TypeId::ref_of_elem(ret_ty, BorrowKind::Shared)
        }
        _ => ret_ty,
    }
}

pub(in crate::mir) fn ret_ty_uses_agg_sret(
    table: &AstTable,
    param_count: usize,
    eff_ret: TypeId,
) -> Option<(TypeId, u16)> {
    if param_count >= 255 {
        return None;
    }
    let eff_ret = resolve_mir_type(table, eff_ret);
    if eff_ret.is_dyn_fat_ptr() {
        return Some((eff_ret, 4));
    }
    if crate::mir::agg_help::ty_is_ref_ptr_slot(table, eff_ret) {
        return Some((eff_ret, 2));
    }
    if matches!(eff_ret.strip_ref(), TypeId::STR | TypeId::BYTES) {
        return Some((eff_ret, 4));
    }
    if ty_is_agg(table, eff_ret) {
        return Some((eff_ret, agg_type_slots(table, eff_ret).max(1)));
    }
    None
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
    if matches!(eff_ret.strip_ref(), TypeId::STR | TypeId::BYTES)
        && eff_ret.borrow_kind() != Some(BorrowKind::Mutable)
    {
        return fn_uses_str_sret(table, all_modules, func).then_some((eff_ret, 4));
    }
    ret_ty_uses_agg_sret(table, func.params.len(), eff_ret)
}

fn scan_expr_for_reassigned(
    table: &AstTable,
    expr_id: ExprId,
    out: &mut HashSet<crate::core::SymbolId>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 32 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        } => {
            out.insert(target);
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_for_reassigned(
                table,
                stmt_start as usize,
                stmt_len as usize,
                out,
                depth + 1,
            );
            scan_expr_for_reassigned(table, tail, out, depth + 1);
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_for_reassigned(table, cond, out, depth + 1);
            scan_expr_for_reassigned(table, then_expr, out, depth + 1);
            if has_else {
                scan_expr_for_reassigned(table, else_expr, out, depth + 1);
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_for_reassigned(table, scrutinee, out, depth + 1);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_for_reassigned(table, arm.body, out, depth + 1);
            }
        }
        ExprView::Call {
            list_start,
            arg_count,
            ..
        }
        | ExprView::StructInit {
            list_start,
            list_len: arg_count,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len: arg_count,
        }
        | ExprView::TupleLit {
            list_start,
            list_len: arg_count,
        } => {
            for &e in table.pod.expr_list(list_start, arg_count) {
                scan_expr_for_reassigned(table, e, out, depth + 1);
            }
        }
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        }
        | ExprView::DynCall {
            receiver: fn_expr,
            list_start,
            arg_count,
            ..
        } => {
            scan_expr_for_reassigned(table, fn_expr, out, depth + 1);
            for &e in table.pod.expr_list(list_start, arg_count) {
                scan_expr_for_reassigned(table, e, out, depth + 1);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_for_reassigned(table, e, out, depth + 1);
            }
        }
        ExprView::UnsafeBlock(value)
        | ExprView::UnionInit { value, .. }
        | ExprView::RawAddrOf { target: value, .. }
        | ExprView::Cast { expr: value, .. }
        | ExprView::Transmute { expr: value, .. }
        | ExprView::Closure { env_init: value, .. }
        | ExprView::DynCoerce { expr: value, .. }
        | ExprView::AsyncBlock { env_init: value, .. }
        | ExprView::Await { future_expr: value, .. }
        | ExprView::Deref(value) => {
            scan_expr_for_reassigned(table, value, out, depth + 1);
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx) {
                for op in &spec.operands {
                    if matches!(
                        op.dir,
                        crate::core::cold_meta::AsmDir::Out
                            | crate::core::cold_meta::AsmDir::InOut
                            | crate::core::cold_meta::AsmDir::LateOut
                    ) {
                        if let Some(sym) = op.out_target {
                            out.insert(sym);
                        } else if let Some((ExprView::Var(sym), _)) =
                            table.pod.expr_node(op.expr)
                        {
                            out.insert(sym);
                        }
                    }
                    if op.expr != ExprId::NONE {
                        scan_expr_for_reassigned(table, op.expr, out, depth + 1);
                    }
                }
            }
        }
        _ => {}
    }
}

fn scan_stmts_for_reassigned(
    table: &AstTable,
    start: usize,
    len: usize,
    out: &mut HashSet<crate::core::SymbolId>,
    depth: usize,
) {
    if depth >= 32 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Assign { target, value } => {
                out.insert(target);
                scan_expr_for_reassigned(table, value, out, depth + 1);
            }
            StmtView::Let { init, .. }
            | StmtView::FieldAssign { value: init, .. }
            | StmtView::PathFieldAssign { value: init, .. }
            | StmtView::DerefAssign { value: init, .. }
            | StmtView::IndexAssign { value: init, .. }
            | StmtView::Print { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Expr(init) => {
                scan_expr_for_reassigned(table, init, out, depth + 1);
            }
            StmtView::RawDerefAssign { ptr_expr, value } => {
                scan_expr_for_reassigned(table, ptr_expr, out, depth + 1);
                scan_expr_for_reassigned(table, value, out, depth + 1);
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_reassigned(table, cond, out, depth + 1);
                scan_stmts_for_reassigned(
                    table,
                    then_start as usize,
                    then_len as usize,
                    out,
                    depth + 1,
                );
                if else_len > 0 {
                    scan_stmts_for_reassigned(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        out,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_reassigned(table, cond, out, depth + 1);
                scan_stmts_for_reassigned(
                    table,
                    body_start as usize,
                    body_len as usize,
                    out,
                    depth + 1,
                );
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
        }
    }
}

pub(super) fn collect_reassigned_vars(
    table: &AstTable,
    stmt_start: usize,
    stmt_len: usize,
) -> HashSet<crate::core::SymbolId> {
    let mut out = HashSet::new();
    scan_stmts_for_reassigned(table, stmt_start, stmt_len, &mut out, 0);
    out
}

pub(in crate::mir) fn compute_scalar_ret_flags(rty: TypeId) -> u8 {
    if rty.is_dyn_fat_ptr() {
        return 0;
    }
    let rty = rty.strip_ref();
    if rty == TypeId::F64 {
        CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64
    } else if rty == TypeId::F32 {
        CallArgEntry::IS_FP
    } else if rty.is_64bit_int() {
        CallArgEntry::IS_WIDE64
    } else if rty.is_raw_ptr() || rty.is_fn_ptr() {
        CallArgEntry::IS_PTR
    } else {
        0
    }
}
