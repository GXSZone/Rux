//! Mutable borrow origin tracking and stack-escape (`E0515` / `E0597`)
//! verification for `rux::sema::ownership`.
//!
//! Boundary invariant: strictly downward-only on `super::super::{borrow, diagnostic}`
//! and `crate::core` (never imports `super` parent module).

use super::super::borrow::{BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp, MutBorrowOrigin};
use super::super::diagnostic::SemaReport;
use super::super::types::parse_tuple_field_index;
use crate::core::pod_ast::{AstTable, ExprView, MatchArm};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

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
    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        return tmeta
            .elem_types
            .iter()
            .any(|&e| ty_may_contain_mut_ref(table, e, depth + 1));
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

pub(in crate::sema) fn extract_store_root_sym(
    table: &AstTable,
    mut expr_id: ExprId,
) -> Option<SymbolId> {
    for _ in 0..32 {
        match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => return Some(sym),
            ExprView::BorrowField { base, .. } | ExprView::ArrayIndex { base, .. } => {
                return Some(base)
            }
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
    for &o in match checker.query(table, BorrowQuery::GetExprMutOrigins(expr_id)) {
        BorrowQueryResult::Origins(o) => o,
        _ => &[],
    } {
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
            for &o in match checker.query(table, BorrowQuery::MutOriginsOf(target)) {
                BorrowQueryResult::Origins(o) => o,
                _ => &[],
            } {
                push_unique_origin(out, o);
            }
            push_unique_origin(
                out,
                match checker.query(table, BorrowQuery::MakeMutOrigin(target)) {
                    BorrowQueryResult::Origin(o) => o,
                    _ => unreachable!(),
                },
            );
        }
        ExprView::Var(sym) => {
            for &o in match checker.query(table, BorrowQuery::MutOriginsOf(sym)) {
                BorrowQueryResult::Origins(o) => o,
                _ => &[],
            } {
                push_unique_origin(out, o);
            }
            if match checker.query(table, BorrowQuery::VarScopeDepth(sym)) {
                BorrowQueryResult::Usize(d) => d,
                _ => 0,
            } == 0
                && match checker.query(table, BorrowQuery::RefKind(sym)) {
                    BorrowQueryResult::Borrow(b) => b,
                    _ => None,
                } == Some(BorrowKind::Mutable)
            {
                push_unique_origin(
                    out,
                    match checker.query(table, BorrowQuery::MakeMutOrigin(sym)) {
                        BorrowQueryResult::Origin(o) => o,
                        _ => unreachable!(),
                    },
                );
            }
        }
        ExprView::Deref(base) | ExprView::Try(base) => {
            collect_expr_mut_origins(table, base, checker, out, depth + 1);
        }
        ExprView::FieldAccess { base, .. } | ExprView::SliceIndex { base, .. } => {
            let may_contain = match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            }
            .is_none_or(|t| {
                matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    || ty_may_contain_mut_ref(table, t, 0)
            });
            if may_contain {
                collect_expr_mut_origins(table, base, checker, out, depth + 1);
            }
        }
        ExprView::ArrayIndex { base, .. } => {
            let may_contain = match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            }
            .is_none_or(|t| {
                matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    || ty_may_contain_mut_ref(table, t, 0)
            });
            if may_contain {
                for &o in match checker.query(table, BorrowQuery::MutOriginsOf(base)) {
                    BorrowQueryResult::Origins(o) => o,
                    _ => &[],
                } {
                    push_unique_origin(out, o);
                }
            }
        }
        ExprView::ArrayLit {
            list_start,
            list_len,
        }
        | ExprView::TupleLit {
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

pub(in crate::sema) enum MutOriginOp<'a> {
    RecordLet {
        name: SymbolId,
        init: ExprId,
    },
    UpdateAssign {
        target: SymbolId,
        value: ExprId,
    },
    DirectAssign {
        base: SymbolId,
        value: ExprId,
        span: Span,
    },
    PathAssign {
        target_expr: ExprId,
        value: ExprId,
        span: Span,
    },
    DerefAssign {
        target: SymbolId,
        value: ExprId,
        span: Span,
    },
    RecordBlock {
        block_expr: ExprId,
        tail: ExprId,
    },
    BindMatchArm {
        scrutinee: ExprId,
        arm: &'a MatchArm,
        mut_mask: u8,
        ref_mask: u8,
    },
    RecordMatchArm {
        match_expr: ExprId,
        arm_body: ExprId,
    },
    CheckEscapeReturn {
        expr_id: ExprId,
        span: Span,
    },
}

pub(in crate::sema) fn check_mut_origins(
    table: &AstTable,
    op: MutOriginOp<'_>,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    match op {
        MutOriginOp::RecordLet { name, init } => record_let_mut_origins(table, name, init, checker),
        MutOriginOp::UpdateAssign { target, value } => {
            update_assign_mut_origins(table, target, value, checker);
        }
        MutOriginOp::DirectAssign { base, value, span } => {
            check_and_merge_direct_assign_origins(table, base, value, span, checker, report);
        }
        MutOriginOp::PathAssign {
            target_expr,
            value,
            span,
        } => {
            check_and_merge_path_assign_origins(table, target_expr, value, span, checker, report);
        }
        MutOriginOp::DerefAssign {
            target,
            value,
            span,
        } => {
            check_mut_escape_store(table, target, value, span, checker, report, true);
            merge_deref_mut_origins(table, target, value, checker);
        }
        MutOriginOp::RecordBlock { block_expr, tail } => {
            record_block_mut_origins(table, block_expr, tail, checker);
        }
        MutOriginOp::BindMatchArm {
            scrutinee,
            arm,
            mut_mask,
            ref_mask,
        } => {
            bind_match_arm_mut_origins(table, scrutinee, arm, mut_mask, ref_mask, checker);
        }
        MutOriginOp::RecordMatchArm {
            match_expr,
            arm_body,
        } => {
            record_match_arm_mut_origins(table, match_expr, arm_body, checker);
        }
        MutOriginOp::CheckEscapeReturn { expr_id, span } => {
            check_mut_escape_return(table, expr_id, span, checker, report);
        }
    }
}

fn record_let_mut_origins(
    table: &AstTable,
    name: SymbolId,
    init: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, init, checker, &mut origins, 0);
    checker.flow(FlowOp::SetMutOrigins(name, origins));
}

fn update_assign_mut_origins(
    table: &AstTable,
    target: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    checker.flow(FlowOp::SetMutOrigins(target, origins));
}

fn merge_store_mut_origins(
    table: &AstTable,
    target_sym: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    checker.flow(FlowOp::MergeMutOrigins(target_sym, &origins));
}

fn merge_deref_mut_origins(
    table: &AstTable,
    target: SymbolId,
    value: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, value, checker, &mut origins, 0);
    if !origins.is_empty() {
        let host_syms: Vec<SymbolId> = match checker.query(table, BorrowQuery::MutOriginsOf(target))
        {
            BorrowQueryResult::Origins(o) => o,
            _ => &[],
        }
        .iter()
        .map(|o| o.sym)
        .collect();
        for hsym in host_syms {
            checker.flow(FlowOp::MergeMutOrigins(hsym, &origins));
        }
        checker.flow(FlowOp::MergeMutOrigins(target, &origins));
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
            && match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            }
            .is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
        {
            return true;
        }
        match view {
            ExprView::Deref(_) => return true,
            ExprView::FieldAccess { base, field } => {
                if !is_leaf {
                    if let Some(bty) = match checker.query(table, BorrowQuery::InferExprType(base))
                    {
                        BorrowQueryResult::Type(t) => t,
                        _ => None,
                    } {
                        if let Some(tmeta) = bty.strip_ref().tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
                            if let Some(idx) = parse_tuple_field_index(table.symbols.resolve(field)) {
                                if tmeta.elem_types.get(idx).and_then(|t| t.borrow_kind()) == Some(BorrowKind::Mutable) {
                                    return true;
                                }
                            }
                        }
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
                return matches!(
                    checker.query(table, BorrowQuery::IsRefVar(base)),
                    BorrowQueryResult::Bool(true)
                );
            }
            ExprView::Var(sym) => {
                return matches!(
                    checker.query(table, BorrowQuery::IsRefVar(sym)),
                    BorrowQueryResult::Bool(true)
                );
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

fn check_and_merge_direct_assign_origins(
    table: &AstTable,
    base: SymbolId,
    value: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let deref_write = matches!(
        checker.query(table, BorrowQuery::IsRefVar(base)),
        BorrowQueryResult::Bool(true)
    );
    check_mut_escape_store(table, base, value, sp, checker, report, deref_write);
    if deref_write {
        merge_deref_mut_origins(table, base, value, checker);
    } else {
        merge_store_mut_origins(table, base, value, checker);
    }
}

fn check_and_merge_path_assign_origins(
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
    let deref_write = matches!(
        checker.query(table, BorrowQuery::IsRefVar(root_sym)),
        BorrowQueryResult::Bool(true)
    ) || path_has_deref_or_mut_ref_prefix(table, target_expr, checker);
    check_mut_escape_store(table, root_sym, value, sp, checker, report, deref_write);
    if deref_write {
        merge_deref_mut_origins(table, root_sym, value, checker);
    } else {
        merge_store_mut_origins(table, root_sym, value, checker);
    }
}

fn record_block_mut_origins(
    table: &AstTable,
    block_expr: ExprId,
    tail: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    if tail != ExprId::NONE {
        collect_expr_mut_origins(table, tail, checker, &mut origins, 0);
    }
    checker.flow(FlowOp::SetExprMutOrigins(block_expr, origins));
}

fn bind_match_arm_mut_origins(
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
        .filter(|&root| {
            matches!(
                checker.query(table, BorrowQuery::IsNonRefDeclaredLocal(root)),
                BorrowQueryResult::Bool(true)
            )
        })
        .map(|root| {
            match checker.query(table, BorrowQuery::MakeMutOrigin(root)) {
                BorrowQueryResult::Origin(o) => o,
                _ => unreachable!(),
            }
        });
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
            checker.flow(FlowOp::MergeMutOrigins(bsym, &origins));
        }
    }
}

fn record_match_arm_mut_origins(
    table: &AstTable,
    match_expr: ExprId,
    arm_body: ExprId,
    checker: &mut BorrowChecker,
) {
    let mut origins = Vec::new();
    collect_expr_mut_origins(table, arm_body, checker, &mut origins, 0);
    if !origins.is_empty() {
        checker.flow(FlowOp::ExtendExprMutOrigins(match_expr, &origins));
    }
}

fn check_mut_escape_return(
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

fn check_mut_escape_store(
    table: &AstTable,
    target_sym: SymbolId,
    value: ExprId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
    deref_write: bool,
) {
    if target_sym == SymbolId::NONE
        || !matches!(
            checker.query(table, BorrowQuery::IsDeclaredVar(target_sym)),
            BorrowQueryResult::Bool(true)
        )
    {
        return;
    }
    let dst_depth = match checker.query(
        table,
        BorrowQuery::MinEffectiveStoreDepth(target_sym, deref_write),
    ) {
        BorrowQueryResult::Usize(d) => d,
        _ => 0,
    };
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
