//! Expression and pattern-arm type/borrow checking for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on
//! `super::{borrow, call_check, diagnostic, ownership, types, view_mask}` and `crate::core`
//! (never imports `super::SemaAnalyzer`).

use super::async_check::{
    check_async_block, check_await_expr, pop_pending_tail, push_pending_tail,
};
use super::borrow::{
    BorrowCheckOp, BorrowCheckResult, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp,
    FlowResult,
};
pub(super) use super::call_check::{
    check_mut_receiver_path as call_check_mut_receiver_path, ExprCheckCallbacks, StmtCheckerFn,
};
use super::call_check::{check_call_expr, check_dyn_call_expr};
use super::diagnostic::SemaReport;
use super::ownership::{
    check_closure_captures, check_fn_ptr_call, check_mut_origins, check_rvalue_index_move,
    extract_field_path, MutOriginOp,
};
use super::types::{check_type_op, describe_type, is_type_copy, TypeCheckOp};
use super::view_mask::ViewMaskIndex;
use crate::core::cold_meta::AsmDir;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

#[derive(Clone, Copy)]
pub(super) struct ExprCheckCtx {
    assigned_to: Option<SymbolId>,
    allow_partial_base: bool,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
}

impl ExprCheckCtx {
    pub(super) fn new(
        assigned_to: Option<SymbolId>,
        in_loop: bool,
        check_stmts: StmtCheckerFn,
    ) -> Self {
        Self {
            assigned_to,
            allow_partial_base: false,
            in_loop,
            check_stmts,
        }
    }

    fn with_partial(self, allow_partial_base: bool) -> Self {
        Self {
            allow_partial_base,
            ..self
        }
    }
}

pub(super) fn check_mut_receiver_path(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    cname: &str,
    sp: Span,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
    depth: usize,
) {
    let cb = ExprCheckCallbacks {
        check_expr,
        check_expr_in,
        check_stmts,
    };
    call_check_mut_receiver_path(
        table, view_masks, expr_id, cname, sp, in_loop, cb, checker, report, depth,
    );
}

fn is_placeholder_enum_name(name: &str) -> bool {
    matches!(name, "Option" | "Result")
}

fn enum_family_name(name: &str) -> Option<&'static str> {
    if name == "Option" || name.starts_with("__Option_") {
        Some("Option")
    } else if name == "Result" || name.starts_with("__Result_") {
        Some("Result")
    } else {
        None
    }
}

fn placeholder_enum_payload_compatible(
    table: &AstTable,
    checker: &BorrowChecker,
    ph_eid: ExprId,
    concrete_eidx: usize,
) -> bool {
    if ph_eid == ExprId::NONE {
        return true;
    }
    let Some((
        ExprView::EnumInit {
            variant,
            list_start,
            payload_len,
            ..
        },
        _,
    )) = table.pod.expr_node(ph_eid)
    else {
        return true;
    };
    if payload_len != 1 {
        return true;
    }
    let arg0 = table.pod.expr_list(list_start, 1)[0];
    let Some(arg_ty) = (match checker.query(table, BorrowQuery::InferExprType(arg0)) {
        BorrowQueryResult::Type(t) => t,
        _ => None,
    }) else {
        return true;
    };
    if matches!(arg_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
        return true;
    }
    let Some(edef) = table.enums.get(concrete_eidx) else {
        return true;
    };
    let vname = table.symbols.resolve(variant);
    if let Some(vdef) = edef
        .variants
        .iter()
        .find(|v| v.name == variant || table.symbols.resolve(v.name) == vname)
    {
        if let Some(&exp_pty) = vdef.payload_types.first() {
            if !matches!(exp_pty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                return exp_pty == arg_ty;
            }
        }
    }
    true
}

pub(super) fn array_elem_types_compatible(
    table: &AstTable,
    checker: &BorrowChecker,
    expected: TypeId,
    actual: TypeId,
    exp_eid: ExprId,
    act_eid: ExprId,
) -> bool {
    if expected == actual
        || matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
    {
        return true;
    }
    if let (TypeKind::Array(ee, en), TypeKind::Array(ae, an)) =
        (expected.classify(), actual.classify())
    {
        if en != an {
            return false;
        }
        if let Some((ExprView::ArrayLit { list_start, list_len }, _)) = table.pod.expr_node(act_eid)
        {
            return table.pod.expr_list(list_start, list_len).iter().all(|&sub_eid| {
                let sub_ty = match checker.query(table, BorrowQuery::InferExprType(sub_eid)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .unwrap_or(ae);
                array_elem_types_compatible(table, checker, ee, sub_ty, ExprId::NONE, sub_eid)
            });
        }
        return array_elem_types_compatible(table, checker, ee, ae, ExprId::NONE, ExprId::NONE);
    }
    if expected.is_explicit_ref() {
        let exp_stripped = match expected {
            TypeId::REF_I32 | TypeId::MUT_REF_I32 => TypeId::I32,
            _ => expected.strip_ref(),
        };
        let act_stripped = match actual {
            TypeId::REF_I32 | TypeId::MUT_REF_I32 => TypeId::I32,
            _ => actual.strip_ref(),
        };
        if act_stripped == exp_stripped
            || ((exp_stripped != expected || act_stripped != actual)
                && array_elem_types_compatible(
                    table,
                    checker,
                    exp_stripped,
                    act_stripped,
                    exp_eid,
                    act_eid,
                ))
        {
            if expected.borrow_kind() == Some(BorrowKind::Mutable)
                && match checker.query(table, BorrowQuery::ExprBorrowedKind(act_eid, 0)) {
                    BorrowQueryResult::Borrow(b) => b,
                    _ => None,
                } == Some(BorrowKind::Shared)
            {
                return false;
            }
            return expected.borrow_kind().is_some()
                && (actual.is_explicit_ref()
                    || match checker.query(table, BorrowQuery::ExprBorrowedKind(act_eid, 0)) {
                        BorrowQueryResult::Borrow(b) => b,
                        _ => None,
                    }
                    .is_some());
        }
    }
    let view = table.pod.expr_node(act_eid).map(|(v, _)| v);
    if expected.is_integer()
        && actual.is_integer()
        && (matches!(view, Some(ExprView::IntLit(_)))
            || (expected.is_64bit_int() && matches!(view, Some(ExprView::Int64Lit { .. }))))
    {
        return true;
    }
    if let (TypeKind::Enum(e1), TypeKind::Enum(e2)) = (expected.classify(), actual.classify()) {
        if let (Some(ed1), Some(ed2)) = (table.enums.get(e1), table.enums.get(e2)) {
            let n1 = table.symbols.resolve(ed1.name);
            let n2 = table.symbols.resolve(ed2.name);
            if let (Some(f1), Some(f2)) = (enum_family_name(n1), enum_family_name(n2)) {
                let p1 = is_placeholder_enum_name(n1);
                let p2 = is_placeholder_enum_name(n2);
                if f1 == f2 && (p1 || p2) {
                    if p1 && !p2 {
                        return placeholder_enum_payload_compatible(table, checker, exp_eid, e2);
                    }
                    if p2 && !p1 {
                        return placeholder_enum_payload_compatible(table, checker, act_eid, e1);
                    }
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
pub(super) fn check_expr_in(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    check_expr_ctx(
        table,
        view_masks,
        expr_id,
        ExprCheckCtx::new(None, in_loop, check_stmts),
        checker,
        report,
    );
}

fn check_expr(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    assigned_to: Option<SymbolId>,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    check_expr_ctx(
        table,
        view_masks,
        expr_id,
        ExprCheckCtx::new(assigned_to, false, check_stmts),
        checker,
        report,
    );
}

pub(super) fn check_expr_ctx(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    ctx: ExprCheckCtx,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, sp)) = table.pod.expr_node(expr_id) else {
        return;
    };
    let ExprCheckCtx {
        assigned_to,
        allow_partial_base,
        in_loop,
        check_stmts,
    } = ctx;
    match expr {
        ExprView::Var(sym) => {
            super::extern_check::check_extern_static_read(table, sym, sp, checker, report);
            checker.check(
                table,
                BorrowCheckOp::CheckVarRead { sym, span: sp },
                report,
            );
        }
        ExprView::FieldAccess { base, field } => {
            if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                checker.check(
                    table,
                    BorrowCheckOp::CheckFieldRead {
                        base: bsym,
                        field,
                        allow_partial_base,
                        span: sp,
                    },
                    report,
                );
            } else {
                check_expr_ctx(
                    table,
                    view_masks,
                    base,
                    ctx.with_partial(true),
                    checker,
                    report,
                );
                if let Some(base_ty) = match checker.query(table, BorrowQuery::InferExprType(base)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                } {
                    checker.check(
                        table,
                        BorrowCheckOp::VerifyTypeHasField {
                            ty: base_ty,
                            base_sym: None,
                            field,
                            span: sp,
                        },
                        report,
                    );
                }
                if let Some((root_sym, fields)) = extract_field_path(table, expr_id) {
                    let _ = checker.check(
                        table,
                        BorrowCheckOp::CheckNestedFieldPathRead {
                            base: root_sym,
                            fields: &fields,
                            allow_partial_base,
                            span: sp,
                        },
                        report,
                    );
                }
            }
            check_type_op(table, checker, TypeCheckOp::UnionFieldRead { base, field, span: sp }, report);
        }
        ExprView::ArrayIndex { base, index } => {
            checker.check(table, BorrowCheckOp::CheckIndexRead { base, span: sp }, report);
            check_expr(table, view_masks, index, None, check_stmts, checker, report);
        }
        ExprView::SliceLen(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
        }
        ExprView::Cast { expr: inner, ty } => {
            let inner_assigned = if ty.is_raw_ptr() { None } else { assigned_to };
            check_expr(table, view_masks, inner, inner_assigned, check_stmts, checker, report);
            check_type_op(table, checker, TypeCheckOp::Cast { inner, target_ty: ty, span: sp }, report);
        }
        ExprView::Transmute { expr: inner, target_ty } => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            check_type_op(table, checker, TypeCheckOp::Transmute { expr: inner, target_ty, span: sp }, report);
        }
        ExprView::FloatLit { .. } => {}
        ExprView::UnaryNeg(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            check_type_op(table, checker, TypeCheckOp::UnaryNeg { inner, span: sp }, report);
        }
        ExprView::Try(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            checker.check(
                table,
                BorrowCheckOp::CheckTryBorrowedNonCopy { inner, span: sp },
                report,
            );
        }
        ExprView::SubSlice { base, start, end } => {
            check_expr(table, view_masks, base, None, check_stmts, checker, report);
            check_expr(table, view_masks, start, None, check_stmts, checker, report);
            check_expr(table, view_masks, end, None, check_stmts, checker, report);
        }
        ExprView::SliceIndex { base, index } => {
            check_expr_ctx(table, view_masks, base, ctx, checker, report);
            check_expr_in(
                table,
                view_masks,
                index,
                in_loop,
                check_stmts,
                checker,
                report,
            );
        }
        ExprView::Borrow { kind, target } => {
            checker.check(
                table,
                BorrowCheckOp::AcquireVarLoan {
                    kind,
                    target,
                    holder: assigned_to,
                    span: sp,
                },
                report,
            );
        }
        ExprView::BorrowField { kind, base, field } => {
            check_type_op(table, checker, TypeCheckOp::UnionBorrowField { base, field, span: sp }, report);
            checker.check(
                table,
                BorrowCheckOp::AcquireFieldLoan { kind, base, field, holder: assigned_to, span: sp },
                report,
            );
        }
        ExprView::Deref(t) => {
            check_expr_ctx(table, view_masks, t, ctx, checker, report);
            check_type_op(table, checker, TypeCheckOp::UnsafeDeref { inner: t, span: sp }, report);
        }
        ExprView::UnsafeBlock(inner) => {
            checker.flow(FlowOp::EnterUnsafe);
            check_expr_ctx(table, view_masks, inner, ctx, checker, report);
            checker.flow(FlowOp::ExitUnsafe);
        }
        ExprView::RawAddrOf { is_mut, target } => {
            super::extern_check::check_extern_static_raw_addr(table, is_mut, target, sp, checker, report);
            check_type_op(table, checker, TypeCheckOp::RawAddrOf { is_mut, target, span: sp }, report);
        }
        ExprView::UnionInit { union_name, field, value } => {
            check_expr(table, view_masks, value, None, check_stmts, checker, report);
            check_type_op(table, checker, TypeCheckOp::UnionInit { union_name, field, value, span: sp }, report);
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => {}
        ExprView::Binary { op, lhs, rhs } => {
            check_expr(table, view_masks, lhs, None, check_stmts, checker, report);
            check_expr(table, view_masks, rhs, None, check_stmts, checker, report);
            check_type_op(table, checker, TypeCheckOp::Binary { op, lhs, rhs, span: sp }, report);
        }
        ExprView::StructInit { struct_name, list_start, list_len } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                check_rvalue_index_move(table, item, sp, checker, report);
            }
            check_type_op(
                table,
                checker,
                TypeCheckOp::FloatStructInit { struct_name, list_start, list_len, span: sp },
                report,
            );
            if let Some(sdef) = table.structs.iter().find(|s| s.name == struct_name) {
                let sname = table.symbols.resolve(struct_name);
                for (fdef, &item) in sdef.fields.iter().zip(table.pod.expr_list(list_start, list_len).iter()) {
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::RawPtrExprPair { expected: fdef.ty, actual_expr: item, span: sp, context: sname },
                        report,
                    );
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FnPtrOrTupleAssign { expected: fdef.ty, value: item, span: sp, context: sname },
                        report,
                    );
                }
            }
        }
        ExprView::Closure {
            closure_idx,
            env_init,
            ..
        } => {
            if !check_closure_captures(table, closure_idx, assigned_to, sp, checker, report)
                && env_init != ExprId::NONE
            {
                check_expr(table, view_masks, env_init, assigned_to, check_stmts, checker, report);
            }
        }
        ExprView::AsyncBlock {
            machine_idx,
            env_init,
            is_move,
        } => {
            let cb = ExprCheckCallbacks { check_expr, check_expr_in, check_stmts };
            check_async_block(table, view_masks, machine_idx, env_init, is_move, assigned_to, in_loop, sp, cb, checker, report);
        }
        ExprView::Await {
            future_expr,
            suspend_id,
        } => {
            let cb = ExprCheckCallbacks { check_expr, check_expr_in, check_stmts };
            check_await_expr(table, view_masks, expr_id, future_expr, suspend_id, in_loop, sp, cb, checker, report);
        }
        ExprView::TupleLit {
            list_start,
            list_len,
        } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                let item_view = table.pod.expr_node(item).map(|(v, _)| v);
                if let Some(item_ty) =
                    match checker.query(table, BorrowQuery::InferExprType(item)) {
                        BorrowQueryResult::Type(t) => t,
                        _ => None,
                    }
                {
                    if !matches!(
                        item_ty,
                        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                    ) && !item_ty.is_explicit_ref()
                        && !is_type_copy(table, item_ty)
                    {
                        check_rvalue_index_move(table, item, sp, checker, report);
                        if let Some(ExprView::Var(sym)) = item_view {
                            if !matches!(
                                checker.query(table, BorrowQuery::IsRefVar(sym)),
                                BorrowQueryResult::Bool(true)
                            ) {
                                checker.check(
                                    table,
                                    BorrowCheckOp::CheckMoveSource {
                                        source: sym,
                                        span: sp,
                                    },
                                    report,
                                );
                            }
                        } else if let Some(ExprView::FieldAccess { .. }) = item_view {
                            if let Some((base_sym, fields)) = extract_field_path(table, item) {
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
                } else {
                    check_rvalue_index_move(table, item, sp, checker, report);
                }
            }
        }
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        } => {
            check_expr(table, view_masks, fn_expr, None, check_stmts, checker, report);
            let args = table.pod.expr_list(list_start, arg_count);
            for &arg in args {
                check_expr(table, view_masks, arg, None, check_stmts, checker, report);
            }
            check_fn_ptr_call(table, fn_expr, args, sp, checker, report);
        }
        ExprView::DynCoerce {
            expr,
            vtable_spec_idx,
            is_mut,
        } => {
            check_expr_ctx(table, view_masks, expr, ctx, checker, report);
            check_type_op(
                table,
                checker,
                TypeCheckOp::DynCoerce {
                    expr,
                    vtable_spec_idx,
                    is_mut,
                    span: sp,
                },
                report,
            );
        }
        ExprView::DynCall {
            dyn_call_idx,
            receiver,
            list_start,
            arg_count,
        } => {
            let cb = ExprCheckCallbacks {
                check_expr,
                check_expr_in,
                check_stmts,
            };
            check_dyn_call_expr(
                table,
                view_masks,
                dyn_call_idx,
                receiver,
                list_start,
                arg_count,
                in_loop,
                sp,
                cb,
                checker,
                report,
            );
        }
        ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let mut expected_elem: Option<(TypeId, ExprId)> = None;
            for &item in table.pod.expr_list(list_start, list_len) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                let item_view = table.pod.expr_node(item).map(|(v, _)| v);
                if let Some(item_ty) =
                    match checker.query(table, BorrowQuery::InferExprType(item)) {
                        BorrowQueryResult::Type(t) => t,
                        _ => None,
                    }
                {
                    if !matches!(item_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                        if let Some((exp, exp_eid)) = expected_elem {
                            if !array_elem_types_compatible(
                                table, checker, exp, item_ty, exp_eid, item,
                            ) && !array_elem_types_compatible(
                                table, checker, item_ty, exp, item, exp_eid,
                            ) {
                                report.push_simple(
                                    "E0308",
                                    format!(
                                        "Mismatched array element types: expected `{}`, found `{}`",
                                        describe_type(table, exp),
                                        describe_type(table, item_ty)
                                    ),
                                    sp,
                                );
                            } else if let (TypeKind::Enum(e_exp), TypeKind::Enum(e_act)) =
                                (exp.classify(), item_ty.classify())
                            {
                                let exp_is_ph = table.enums.get(e_exp).is_some_and(|e| {
                                    is_placeholder_enum_name(table.symbols.resolve(e.name))
                                });
                                let act_is_ph = table.enums.get(e_act).is_some_and(|e| {
                                    is_placeholder_enum_name(table.symbols.resolve(e.name))
                                });
                                if exp_is_ph && !act_is_ph {
                                    expected_elem = Some((item_ty, item));
                                }
                            }
                        } else if !matches!(item_view, Some(ExprView::IntLit(_))) {
                            expected_elem = Some((item_ty, item));
                        }
                    }
                    if !matches!(
                        item_ty,
                        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                    ) && !is_type_copy(table, item_ty)
                    {
                        check_rvalue_index_move(table, item, sp, checker, report);
                        if let Some(ExprView::Var(sym)) = item_view {
                            if !matches!(
                                checker.query(table, BorrowQuery::IsRefVar(sym)),
                                BorrowQueryResult::Bool(true)
                            ) {
                                checker.check(
                                    table,
                                    BorrowCheckOp::CheckMoveSource {
                                        source: sym,
                                        span: sp,
                                    },
                                    report,
                                );
                            }
                        } else if let Some(ExprView::FieldAccess { .. }) = item_view {
                            if let Some((base_sym, fields)) = extract_field_path(table, item) {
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
                } else {
                    check_rvalue_index_move(table, item, sp, checker, report);
                }
            }
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cb = ExprCheckCallbacks {
                check_expr,
                check_expr_in,
                check_stmts,
            };
            check_call_expr(
                table,
                view_masks,
                callee,
                list_start,
                arg_count,
                assigned_to,
                in_loop,
                sp,
                cb,
                checker,
                report,
            );
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                check_rvalue_index_move(table, item, sp, checker, report);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            checker.flow(FlowOp::EnterScope);
            push_pending_tail(tail);
            (check_stmts)(
                table,
                view_masks,
                stmt_start as usize,
                stmt_len as usize,
                in_loop,
                checker,
                report,
            );
            pop_pending_tail(tail);
            if tail != ExprId::NONE {
                check_expr_ctx(table, view_masks, tail, ctx, checker, report);
            }
            check_mut_origins(
                table,
                MutOriginOp::RecordBlock {
                    block_expr: expr_id,
                    tail,
                },
                checker,
                report,
            );
            checker.flow(FlowOp::ExitScope);
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            check_expr_in(
                table,
                view_masks,
                scrutinee,
                in_loop,
                check_stmts,
                checker,
                report,
            );
            let arms = table.pod.match_arms(arm_start, arm_count);
            let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
            let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
            let scrut_ty = match checker.query(table, BorrowQuery::InferExprType(scrutinee)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            };
            checker.check(
                table,
                BorrowCheckOp::CheckMatch {
                    scrutinee,
                    scrut_ty,
                    arms,
                    span: sp,
                },
                report,
            );
            let payload_info = match checker.query(table, BorrowQuery::InferMatchPayload(scrutinee))
            {
                BorrowQueryResult::Payload(p) => p,
                _ => None,
            };
            let scrut_is_ref = matches!(
                checker.query(table, BorrowQuery::ExprIsBorrowedPlace(scrutinee)),
                BorrowQueryResult::Bool(true)
            );
            let scrut_is_deref = matches!(
                table.pod.expr_node(scrutinee).map(|(v, _)| v),
                Some(ExprView::Deref(_))
            );
            let scrut_borrowed = scrut_is_ref || matches!(payload_info, Some((_, true)));
            let scrut_owned_var = match table.pod.expr_node(scrutinee).map(|(v, _)| v) {
                Some(ExprView::Var(s))
                    if !matches!(
                        checker.query(table, BorrowQuery::IsRefVar(s)),
                        BorrowQueryResult::Bool(true)
                    ) && !scrut_borrowed =>
                {
                    Some(s)
                }
                _ => None,
            };
            let scrut_owned_field = if scrut_owned_var.is_none() && !scrut_borrowed {
                extract_field_path(table, scrutinee).filter(|(root, _)| {
                    !matches!(
                        checker.query(table, BorrowQuery::IsRefVar(*root)),
                        BorrowQueryResult::Bool(true)
                    )
                })
            } else {
                None
            };
            let is_tag_probe_match = arms.iter().all(|a| {
                matches!(
                    table.pod.expr_node(a.body).map(|(v, _)| v),
                    Some(ExprView::IntLit(_) | ExprView::BoolLit(_))
                )
            });
            checker.flow(FlowOp::ClearExprMutOrigins(expr_id));
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            let mut arm_snaps = Vec::with_capacity(arms.len());
            for (arm_idx, arm) in arms.iter().enumerate() {
                let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                checker.flow(FlowOp::RestoreBranch(&snap_before));
                let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                let arm_has_ref_mut = (0..bind_cnt).any(|bi| {
                    arm.bindings[bi] != SymbolId::NONE
                        && (ref_mask & (1u8 << bi)) != 0
                        && (mut_mask & (1u8 << bi)) != 0
                });
                if arm_has_ref_mut {
                    checker.check(
                        table,
                        BorrowCheckOp::CheckPatternRefMutScrutinee {
                            scrutinee,
                            payload_info,
                            span: arm.span,
                        },
                        report,
                    );
                }
                checker.flow(FlowOp::EnterScope);
                let non_copy_flags = match checker.check(
                    table,
                    BorrowCheckOp::BindPatternArm {
                        arm,
                        mut_mask,
                        ref_mask,
                        scrut_ty,
                        payload_info,
                        is_borrowed_scrut: scrut_is_ref,
                    },
                    report,
                ) {
                    BorrowCheckResult::MatchBindings(b) => b,
                    _ => [false; crate::core::pod_ast::MAX_MATCH_BINDINGS],
                };
                check_mut_origins(
                    table,
                    MutOriginOp::BindMatchArm {
                        scrutinee,
                        arm,
                        mut_mask,
                        ref_mask,
                    },
                    checker,
                    report,
                );
                if scrut_is_deref && scrut_is_ref && !is_tag_probe_match {
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        if bsym != SymbolId::NONE
                            && (ref_mask & (1u8 << bi)) == 0
                            && (mut_mask & (1u8 << bi)) == 0
                            && match checker.query(table, BorrowQuery::LookupVarType(bsym)) {
                                BorrowQueryResult::Type(t) => t,
                                _ => None,
                            }
                            .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t))
                        {
                            report.push_rich(
                                "E0507",
                                "Cannot move out of borrowed value in `match`".to_string(),
                                arm.span,
                                Vec::new(),
                                Some("borrowed pattern contains non-Copy payload; use `ref` or avoid dereferencing".to_string()),
                                None,
                            );
                        }
                    }
                }
                check_expr_in(
                    table,
                    view_masks,
                    arm.body,
                    in_loop,
                    check_stmts,
                    checker,
                    report,
                );
                let arm_moved_payload = !is_tag_probe_match
                    && (scrut_owned_var.is_some() || scrut_owned_field.is_some())
                    && (0..(arm.binding_count as usize).min(arm.bindings.len())).any(|bi| {
                        let bsym = arm.bindings[bi];
                        let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                        bsym != SymbolId::NONE
                            && !is_ref_bind
                            && !matches!(
                                checker.query(table, BorrowQuery::IsRefVar(bsym)),
                                BorrowQueryResult::Bool(true)
                            )
                            && (non_copy_flags[bi]
                                || matches!(
                                    checker.query(table, BorrowQuery::VarWasMovedInScope(bsym)),
                                    BorrowQueryResult::Bool(true)
                                ))
                    });
                check_mut_origins(
                    table,
                    MutOriginOp::RecordMatchArm {
                        match_expr: expr_id,
                        arm_body: arm.body,
                    },
                    checker,
                    report,
                );
                checker.flow(FlowOp::ExitScope);
                if arm_moved_payload {
                    if let Some(ssym) = scrut_owned_var {
                        checker.check(
                            table,
                            BorrowCheckOp::MarkVarMoved {
                                source: ssym,
                                span: sp,
                            },
                            report,
                        );
                    } else if let Some((root_sym, ref fields)) = scrut_owned_field {
                        checker.check(
                            table,
                            BorrowCheckOp::MarkFieldPathMoved {
                                base: root_sym,
                                fields,
                                span: sp,
                            },
                            report,
                        );
                    }
                }
                arm_snaps.push(match checker.flow(FlowOp::SnapshotBranch) {
                    FlowResult::Snapshot(s) => s,
                    _ => unreachable!(),
                });
            }
            if !arm_snaps.is_empty() {
                checker.flow(FlowOp::MergeBranches(&arm_snaps));
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            check_expr_in(
                table,
                view_masks,
                cond,
                in_loop,
                check_stmts,
                checker,
                report,
            );
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            check_expr_in(
                table,
                view_masks,
                then_expr,
                in_loop,
                check_stmts,
                checker,
                report,
            );
            let snap_then = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            checker.flow(FlowOp::RestoreBranch(&snap_before));
            let snap_else = if has_else {
                check_expr_in(
                    table,
                    view_masks,
                    else_expr,
                    in_loop,
                    check_stmts,
                    checker,
                    report,
                );
                match checker.flow(FlowOp::SnapshotBranch) {
                    FlowResult::Snapshot(s) => s,
                    _ => unreachable!(),
                }
            } else {
                snap_before
            };
            checker.flow(FlowOp::MergeBranches(&[snap_then, snap_else]));
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx).cloned() {
                for op in &spec.operands {
                    if matches!(op.dir, AsmDir::In | AsmDir::InOut) && op.expr != ExprId::NONE {
                        check_expr(
                            table,
                            view_masks,
                            op.expr,
                            None,
                            check_stmts,
                            checker,
                            report,
                        );
                    }
                }
            }
            check_type_op(
                table,
                checker,
                TypeCheckOp::InlineAsm { asm_idx, span: sp },
                report,
            );
        }
        _ => {}
    }
}
