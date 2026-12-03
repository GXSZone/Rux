//! Call-target, method-argument, and mutable-receiver path validation
//! for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on
//! `super::{borrow, diagnostic, ownership, types, view_mask}` and `crate::core`
//! (never imports `super::expr_check` or `super::SemaAnalyzer`).

use super::borrow::{
    BorrowCheckOp, BorrowCheckResult, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp,
    FlowResult,
};
use super::diagnostic::SemaReport;
use super::ownership::{
    apply_call_arg_ownership, apply_callable_arg_move, check_callable_local_var_call,
    check_closure_trait_method_call, check_mut_origins, consume_collection_value_arg,
    extract_store_root_sym, is_builtin_callee, verify_call_target, MutOriginOp,
};
use super::trait_sys::verify_call_trait_bounds_with_mono_suffix;
use super::types::{
    check_type_op, is_atomic_builtin_callee, is_pin_loan_wrapper_callee, CallTypeCheckKind,
    SemaBorrowEnv, TypeCheckOp,
};
use super::view_mask::ViewMaskIndex;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

pub(super) type StmtCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    usize,
    usize,
    bool,
    &mut BorrowChecker,
    &mut SemaReport,
);

pub(super) type ExprCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    ExprId,
    Option<SymbolId>,
    StmtCheckerFn,
    &mut BorrowChecker,
    &mut SemaReport,
);

pub(super) type ExprInLoopCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    ExprId,
    bool,
    StmtCheckerFn,
    &mut BorrowChecker,
    &mut SemaReport,
);

#[derive(Clone, Copy)]
pub(super) struct ExprCheckCallbacks {
    pub(super) check_expr: ExprCheckerFn,
    pub(super) check_expr_in: ExprInLoopCheckerFn,
    pub(super) check_stmts: StmtCheckerFn,
}

fn check_elem_borrow_path_indices_and_fields(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    loan_arg: ExprId,
    path_expr: ExprId,
    in_loop: bool,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let mut cur = path_expr;
    let mut outer_fields: Vec<(ExprId, SymbolId, Span)> = Vec::new();
    for _ in 0..32 {
        let Some((view, sp)) = table.pod.expr_node(cur) else {
            break;
        };
        match view {
            ExprView::FieldAccess { base, field } => {
                let covered_by_loan = matches!(
                    (
                        table.pod.expr_node(loan_arg).map(|(v, _)| v),
                        table.pod.expr_node(base).map(|(v, _)| v),
                    ),
                    (
                        Some(ExprView::BorrowField {
                            base: b0,
                            field: f0,
                            ..
                        }),
                        Some(ExprView::Var(b1)),
                    ) if b0 == b1 && f0 == field
                );
                if !covered_by_loan {
                    outer_fields.push((base, field, sp));
                }
                cur = base;
            }
            ExprView::SliceIndex { base, index } => {
                (cb.check_expr_in)(
                    table,
                    view_masks,
                    index,
                    in_loop,
                    cb.check_stmts,
                    checker,
                    report,
                );
                cur = base;
            }
            ExprView::ArrayIndex { index, .. } => {
                (cb.check_expr_in)(
                    table,
                    view_masks,
                    index,
                    in_loop,
                    cb.check_stmts,
                    checker,
                    report,
                );
                break;
            }
            ExprView::Deref(inner) => {
                cur = inner;
            }
            _ => break,
        }
    }
    for (base_eid, field, sp) in outer_fields.into_iter().rev() {
        if let Some(base_ty) = match checker.query(table, BorrowQuery::InferExprType(base_eid)) {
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
    }
}

pub(super) fn check_call_expr(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    callee: SymbolId,
    list_start: u32,
    arg_count: u16,
    assigned_to: Option<SymbolId>,
    in_loop: bool,
    sp: Span,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let call_args = table.pod.expr_list(list_start, arg_count);
    let cname = table.symbols.resolve(callee);
    let builtin = is_builtin_callee(cname);
    if !builtin && !table.functions.iter().any(|f| f.name == callee) {
        let is_local_callable = matches!(
            checker.query(table, BorrowQuery::IsDeclaredVar(callee)),
            BorrowQueryResult::Bool(true)
        ) && matches!(
            checker.query(table, BorrowQuery::LookupVarType(callee)),
            BorrowQueryResult::Type(Some(ty)) if ty.is_closure_ty() || ty.is_fn_ptr()
        );
        if is_local_callable {
            for &item in call_args {
                (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
            }
            if check_callable_local_var_call(table, callee, call_args, sp, checker, report) {
                return;
            }
        }
    }
    if !view_masks.has_external_sig(table, callee) {
        verify_call_target(table, callee, sp, report);
    }
    if !builtin {
        if let Some(f) = table.functions.iter().find(|f| f.name == callee) {
            if !f.is_generic && call_args.len() != f.params.len() {
                report.push_simple(
                    "E0401",
                    format!(
                        "Function `{}` expects {} argument(s), but {} were supplied",
                        cname,
                        f.params.len(),
                        call_args.len()
                    ),
                    sp,
                );
            }
        }
    }
    if cname == "__elem_borrow" {
        if call_args.len() == 2 {
            check_elem_borrow_path_indices_and_fields(
                table,
                view_masks,
                call_args[0],
                call_args[1],
                in_loop,
                cb,
                checker,
                report,
            );
            (cb.check_expr)(
                table,
                view_masks,
                call_args[0],
                assigned_to,
                cb.check_stmts,
                checker,
                report,
            );
            return;
        }
        if call_args.len() == 1 {
            (cb.check_expr)(
                table,
                view_masks,
                call_args[0],
                None,
                cb.check_stmts,
                checker,
                report,
            );
            return;
        }
    }
    if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val") && call_args.len() >= 2
    {
        (cb.check_expr)(
            table,
            view_masks,
            call_args[0],
            assigned_to,
            cb.check_stmts,
            checker,
            report,
        );
        (cb.check_expr)(
            table,
            view_masks,
            call_args[1],
            None,
            cb.check_stmts,
            checker,
            report,
        );
        return;
    }
    if cname == "HashMap::get" {
        if let Some(&first_arg) = call_args.first() {
            if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                for &item in &call_args[1..] {
                    (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
                }
                checker.check(
                    table,
                    BorrowCheckOp::AcquireVarLoan {
                        kind: BorrowKind::Shared,
                        target: base_sym,
                        holder: assigned_to,
                        span: sp,
                    },
                    report,
                );
                return;
            }
        }
    }
    if matches!(cname, "Option::copied" | "Option::cloned") {
        for &item in call_args {
            (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
        }
        return;
    }
    if is_atomic_builtin_callee(cname) && !table.functions.iter().any(|f| f.name == callee) {
        for &item in call_args {
            (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
        }
        let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::Atomic };
        check_type_op(table, checker, op, report);
        return;
    }
    if cname.starts_with("intrinsic::") && !table.functions.iter().any(|f| f.name == callee) {
        if cname != "intrinsic::needs_drop" {
            for &item in call_args {
                (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
            }
        }
        let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::Intrinsic };
        check_type_op(table, checker, op, report);
        return;
    }
    if matches!(
        cname,
        "Vec::push"
            | "Vec::pop"
            | "Vec::clear"
            | "HashMap::insert"
            | "HashMap::remove"
            | "HashMap::clear"
            | "String::push_str"
            | "String::push_byte"
            | "String::push"
            | "String::clear"
    ) || (matches!(
        cname,
        "Self::push_str"
            | "Self::push"
            | "Self::pop"
            | "Self::clear"
            | "Self::insert"
            | "Self::remove"
    ) && !table.functions.iter().any(|f| f.name == callee))
    {
        if let Some(&first_arg) = call_args.first() {
            for &item in &call_args[1..] {
                (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
            }
            let recv_ty = match checker.query(table, BorrowQuery::InferExprType(first_arg)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            };
            let store_root = extract_store_root_sym(table, first_arg);
            if cname == "Vec::push" && call_args.len() >= 2 {
                let elem_ty = recv_ty.and_then(|t| match t.classify() { TypeKind::Vec(e) => Some(e), _ => None });
                check_mut_origins(table, MutOriginOp::PathAssign { target_expr: first_arg, value: call_args[1], span: sp }, checker, report);
                consume_collection_value_arg(table, callee, store_root, elem_ty, call_args[1], sp, checker, report);
            } else if cname == "HashMap::insert" && call_args.len() >= 3 {
                let (k_ty, v_ty) = match recv_ty.map(|t| t.classify()) {
                    Some(TypeKind::Map(k, v)) => (Some(k), Some(v)),
                    _ => (None, None),
                };
                for (arg_i, exp_ty) in [(1, k_ty), (2, v_ty)] {
                    check_mut_origins(table, MutOriginOp::PathAssign { target_expr: first_arg, value: call_args[arg_i], span: sp }, checker, report);
                    consume_collection_value_arg(table, callee, store_root, exp_ty, call_args[arg_i], sp, checker, report);
                }
            }
            check_mut_receiver_path(table, view_masks, first_arg, cname, sp, in_loop, cb, checker, report, 0);
            let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::FloatOnly };
            check_type_op(table, checker, op, report);
            return;
        }
    }
    if let Some(&first_arg) = call_args.first() {
        let recv_extract = match table.pod.expr_node(first_arg).map(|(v, _)| v) {
            Some(ExprView::Var(base_sym)) => Some((base_sym, None)),
            Some(ExprView::Borrow { kind, target }) => Some((target, Some(kind))),
            _ => None,
        };
        let base_sidx = recv_extract.and_then(|(base_sym, _)| {
            match checker.query(table, BorrowQuery::LookupVarType(base_sym)) {
                BorrowQueryResult::Type(Some(ty)) => match ty.strip_ref().classify() {
                    TypeKind::Struct(idx) => Some(idx),
                    _ => None,
                },
                _ => None,
            }
        });
        if let Some(summary) = view_masks.resolve_call_summary(
            table,
            callee,
            base_sidx,
            recv_extract.and_then(|(_, bk)| bk),
        ) {
            if let Some((base_sym, call_borrow)) = recv_extract {
                for (off, &item) in call_args[1..].iter().enumerate() {
                    (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
                    apply_call_arg_ownership(
                        table,
                        callee,
                        off + 1,
                        item,
                        sp,
                        checker,
                        report,
                    );
                }
                if summary.receiver_borrow.is_some() {
                    checker.check(
                        table,
                        BorrowCheckOp::CheckMethodViewCall {
                            callee,
                            base: base_sym,
                            summary: summary.as_ref(),
                            call_borrow,
                            span: sp,
                        },
                        report,
                    );
                } else {
                    (cb.check_expr)(
                        table,
                        view_masks,
                        first_arg,
                        None,
                        cb.check_stmts,
                        checker,
                        report,
                    );
                    apply_call_arg_ownership(table, callee, 0, first_arg, sp, checker, report);
                }
                let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::FloatAndUnsafe };
                check_type_op(table, checker, op, report);
                verify_callee_trait_bounds(table, callee, call_args, sp, checker, report);
                return;
            } else if summary.receiver_borrow == Some(BorrowKind::Mutable) {
                for (off, &item) in call_args[1..].iter().enumerate() {
                    (cb.check_expr)(table, view_masks, item, None, cb.check_stmts, checker, report);
                    apply_call_arg_ownership(table, callee, off + 1, item, sp, checker, report);
                }
                check_mut_receiver_path(table, view_masks, first_arg, cname, sp, in_loop, cb, checker, report, 0);
                let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::FloatAndUnsafe };
                check_type_op(table, checker, op, report);
                verify_callee_trait_bounds(table, callee, call_args, sp, checker, report);
                return;
            }
        }
    }
    for (arg_idx, &item) in call_args.iter().enumerate() {
        let holder = if arg_idx == 0 && is_pin_loan_wrapper_callee(cname) { assigned_to } else { None };
        (cb.check_expr)(table, view_masks, item, holder, cb.check_stmts, checker, report);
        if !builtin {
            apply_call_arg_ownership(table, callee, arg_idx, item, sp, checker, report);
        }
    }
    if !builtin {
        check_closure_trait_method_call(table, callee, call_args, sp, checker, report);
        if super::extern_check::check_extern_fn_call(table, callee, call_args, sp, checker, report) {
            return;
        }
    }
    let op = TypeCheckOp::Call { callee, cname, args: call_args, span: sp, kind: CallTypeCheckKind::FloatAndUnsafe };
    check_type_op(table, checker, op, report);
    let std_arg_tys: Vec<_> = call_args.iter().map(|&a| effective_call_arg_ty(table, checker, a)).collect();
    super::trait_sys::verify_std_closure_call_bounds(table, cname, &std_arg_tys, sp, &mut report.diagnostics);
    if !builtin {
        verify_callee_trait_bounds(table, callee, call_args, sp, checker, report);
    }
}

pub(super) fn check_dyn_call_expr(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    dyn_call_idx: u32,
    receiver: ExprId,
    list_start: u32,
    arg_count: u16,
    in_loop: bool,
    sp: Span,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    (cb.check_expr_in)(table, view_masks, receiver, in_loop, cb.check_stmts, checker, report);
    let call_args = table.pod.expr_list(list_start, arg_count);
    for &arg in call_args {
        (cb.check_expr_in)(table, view_masks, arg, in_loop, cb.check_stmts, checker, report);
    }
    check_type_op(
        table,
        checker,
        TypeCheckOp::DynCall { dyn_call_idx, receiver, args: call_args, span: sp },
        report,
    );
    if let Some(dc) = table.cold.pools().dyn_calls.get(dyn_call_idx as usize).cloned() {
        for (&exp_ty, &arg_eid) in dc.param_types.iter().zip(call_args.iter()) {
            apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
        }
    }
}

fn report_immutable_e0596(
    table: &AstTable,
    sym: SymbolId,
    msg: String,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let name = table.symbols.resolve(sym);
    checker.check(
        table,
        BorrowCheckOp::ReportImmutableError {
            code: "E0596",
            sym,
            name,
            span: sp,
            message: msg,
            label_msg: "cannot mutate behind shared reference",
        },
        report,
    );
}

fn verify_callee_trait_bounds(
    table: &AstTable,
    callee: SymbolId,
    call_args: &[ExprId],
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(fn_idx) = table.functions.iter().position(|f| f.name == callee) else {
        return;
    };
    let arg_tys: Vec<Option<TypeId>> = call_args
        .iter()
        .map(|&arg| effective_call_arg_ty(table, checker, arg))
        .collect();
    if table.cold.fn_trait_bounds(fn_idx).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()) {
        verify_call_trait_bounds_with_mono_suffix(table, fn_idx, &arg_tys, None, sp, report);
    }
    let cname = table.symbols.resolve(callee);
    if let Some((orig_name, mono_suffix)) = cname.split_once("__mono__") {
        if let Some(orig_idx) = table
            .functions
            .iter()
            .enumerate()
            .position(|(i, f)| {
                table.symbols.resolve(f.name) == orig_name && table.cold.fn_trait_bounds(i).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty())
            })
        {
            if orig_idx != fn_idx && !table.cold.fn_trait_bounds(fn_idx).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()) {
                verify_call_trait_bounds_with_mono_suffix(
                    table,
                    orig_idx,
                    &arg_tys,
                    Some(mono_suffix),
                    sp,
                    report,
                );
            }
        }
    }
}

fn effective_call_arg_ty(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr_id: ExprId,
) -> Option<TypeId> {
    let base_ty = env.infer_expr_ty(table, expr_id)?;
    if base_ty.is_raw_ptr() || base_ty.is_explicit_ref() {
        return Some(base_ty);
    }
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, .. }) | Some(ExprView::BorrowField { kind, .. }) => {
            Some(TypeId::ref_of_elem(base_ty, kind))
        }
        Some(ExprView::Var(sym)) => {
            if env.is_ref_var(sym) {
                if let Some(rk) = env.ref_kind(sym) {
                    return Some(TypeId::ref_of_elem(base_ty, rk));
                }
            }
            Some(base_ty)
        }
        _ => Some(base_ty),
    }
}

pub(super) fn check_mut_receiver_path(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    cname: &str,
    sp: Span,
    in_loop: bool,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 16 {
        return;
    }
    if let Some((base_sym, fields)) = super::ownership::extract_field_path(table, expr_id) {
        checker.check(
            table,
            BorrowCheckOp::CheckVecMutateField {
                method: cname,
                base: base_sym,
                fields: &fields,
                span: sp,
            },
            report,
        );
        return;
    }
    if matches!(
        table.pod.expr_node(expr_id).map(|(v, _)| v),
        Some(ExprView::FieldAccess { .. })
    ) {
        match match checker.query(table, BorrowQuery::ExprFieldChainBorrowKind(expr_id)) {
            BorrowQueryResult::Borrow(b) => b,
            _ => None,
        } {
            Some(BorrowKind::Shared) => {
                report.push_simple(
                    "E0596",
                    format!(
                        "Cannot borrow field path as mutable for `{}` behind `&` shared reference",
                        cname
                    ),
                    sp,
                );
                return;
            }
            Some(BorrowKind::Mutable) => {
                let mut root = expr_id;
                for _ in 0..32 {
                    match table.pod.expr_node(root).map(|(v, _)| v) {
                        Some(ExprView::FieldAccess { base, .. } | ExprView::Deref(base)) => {
                            root = base;
                        }
                        _ => break,
                    }
                }
                if let Some((ExprView::ArrayIndex { base, index }, _)) = table.pod.expr_node(root)
                {
                    (cb.check_expr_in)(
                        table,
                        view_masks,
                        index,
                        in_loop,
                        cb.check_stmts,
                        checker,
                        report,
                    );
                    let _ = checker.check(
                        table,
                        BorrowCheckOp::CheckNotMovedWhole {
                            sym: base,
                            span: sp,
                            action_desc: "cannot mutate through moved container",
                        },
                        report,
                    );
                }
                return;
            }
            None => {}
        }
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Var(base_sym) => {
            checker.check(
                table,
                BorrowCheckOp::CheckVecMutate {
                    method: cname,
                    base: base_sym,
                    span: sp,
                },
                report,
            );
        }
        ExprView::Deref(inner) | ExprView::FieldAccess { base: inner, .. } => {
            check_mut_receiver_path(
                table,
                view_masks,
                inner,
                cname,
                sp,
                in_loop,
                cb,
                checker,
                report,
                depth + 1,
            );
        }
        ExprView::ArrayIndex { base, index } => {
            (cb.check_expr_in)(
                table,
                view_masks,
                index,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
            if match checker.query(table, BorrowQuery::ArrayElemRefKind(base)) {
                BorrowQueryResult::Borrow(b) => b,
                _ => None,
            } == Some(BorrowKind::Shared)
            {
                let bname = table.symbols.resolve(base);
                let msg = format!(
                    "Cannot borrow indexed element of `{}` as mutable for `{}` behind `&` shared reference",
                    bname, cname
                );
                report_immutable_e0596(table, base, msg, sp, checker, report);
            } else {
                checker.check(
                    table,
                    BorrowCheckOp::CheckVecMutate {
                        method: cname,
                        base,
                        span: sp,
                    },
                    report,
                );
            }
        }
        ExprView::SliceIndex { base, index } => {
            (cb.check_expr_in)(
                table,
                view_masks,
                index,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
            let base_is_branch = matches!(
                table.pod.expr_node(base).map(|(v, _)| v),
                Some(ExprView::If { .. } | ExprView::Match { .. })
            );
            if !base_is_branch
                && (match checker.query(table, BorrowQuery::InferExprType(base)) {
                    BorrowQueryResult::Type(t) => t,
                    _ => None,
                }
                .is_some_and(|t| {
                    t.borrow_kind() == Some(BorrowKind::Shared)
                        || matches!(
                            t.classify(),
                            TypeKind::Vec(e) | TypeKind::Array(e, _)
                                if e.borrow_kind() == Some(BorrowKind::Shared)
                        )
                })
                    || match checker.query(table, BorrowQuery::ExprBorrowedKind(expr_id, 0)) {
                        BorrowQueryResult::Borrow(b) => b,
                        _ => None,
                    } == Some(BorrowKind::Shared))
            {
                report.push_simple(
                    "E0596",
                    format!(
                        "Cannot borrow indexed element as mutable for `{}` behind `&` shared reference",
                        cname
                    ),
                    sp,
                );
                return;
            }
            check_mut_receiver_path(
                table,
                view_masks,
                base,
                cname,
                sp,
                in_loop,
                cb,
                checker,
                report,
                depth + 1,
            );
        }
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target,
        } => {
            let tname = table.symbols.resolve(target);
            let msg = format!(
                "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                tname, cname
            );
            report_immutable_e0596(table, target, msg, sp, checker, report);
        }
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        } => {
            checker.check(
                table,
                BorrowCheckOp::CheckVecMutate {
                    method: cname,
                    base: target,
                    span: sp,
                },
                report,
            );
        }
        ExprView::BorrowField {
            kind: BorrowKind::Shared,
            base,
            ..
        } => {
            let bname = table.symbols.resolve(base);
            let msg = format!(
                "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                bname, cname
            );
            report_immutable_e0596(table, base, msg, sp, checker, report);
        }
        ExprView::BorrowField {
            kind: BorrowKind::Mutable,
            base,
            field,
        } => {
            checker.check(
                table,
                BorrowCheckOp::CheckVecMutateField {
                    method: cname,
                    base,
                    fields: &[field],
                    span: sp,
                },
                report,
            );
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let sub_name = table.symbols.resolve(callee);
            if sub_name == "__elem_borrow" {
                let args = table.pod.expr_list(list_start, arg_count);
                if let Some(&arg0) = args.first() {
                    match table.pod.expr_node(arg0).map(|(v, _)| v) {
                        Some(ExprView::Borrow {
                            kind: BorrowKind::Shared,
                            target,
                        })
                        | Some(ExprView::BorrowField {
                            kind: BorrowKind::Shared,
                            base: target,
                            ..
                        }) => {
                            let tname = table.symbols.resolve(target);
                            let msg = format!(
                                "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                                tname, cname
                            );
                            report_immutable_e0596(table, target, msg, sp, checker, report);
                        }
                        _ => {}
                    }
                }
                if let Some(&last_arg) = args.last() {
                    check_mut_receiver_path(
                        table,
                        view_masks,
                        last_arg,
                        cname,
                        sp,
                        in_loop,
                        cb,
                        checker,
                        report,
                        depth + 1,
                    );
                }
                return;
            }
            if sub_name == "HashMap::index" {
                report.push_simple(
                    "E0596",
                    format!("Cannot borrow indexed `HashMap` entry as mutable for `{}`", cname),
                    sp,
                );
            } else if matches!(
                sub_name,
                "HashMap::get"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
                    | "String::as_str"
                    | "String::as_bytes"
            ) || table
                .functions
                .iter()
                .position(|f| f.name == callee)
                .and_then(|idx| table.ret_borrow(idx))
                == Some(BorrowKind::Shared)
            {
                report.push_simple(
                    "E0596",
                    format!(
                        "Cannot borrow return value of `{}` as mutable for `{}` behind `&` shared reference",
                        sub_name, cname
                    ),
                    sp,
                );
            }
            (cb.check_expr_in)(
                table,
                view_masks,
                expr_id,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            (cb.check_expr_in)(
                table,
                view_masks,
                cond,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            check_mut_receiver_path(
                table,
                view_masks,
                then_expr,
                cname,
                sp,
                in_loop,
                cb,
                checker,
                report,
                depth + 1,
            );
            let snap_then = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            checker.flow(FlowOp::RestoreBranch(&snap_before));
            let snap_else = if has_else && else_expr != ExprId::NONE {
                check_mut_receiver_path(
                    table,
                    view_masks,
                    else_expr,
                    cname,
                    sp,
                    in_loop,
                    cb,
                    checker,
                    report,
                    depth + 1,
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
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            (cb.check_expr_in)(
                table,
                view_masks,
                scrutinee,
                in_loop,
                cb.check_stmts,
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
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) {
                FlowResult::Snapshot(s) => s,
                _ => unreachable!(),
            };
            let mut arm_snaps = Vec::with_capacity(arms.len());
            for (arm_idx, arm) in arms.iter().enumerate() {
                let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                checker.flow(FlowOp::RestoreBranch(&snap_before));
                checker.flow(FlowOp::EnterScope);
                let _ = match checker.check(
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
                check_mut_receiver_path(
                    table,
                    view_masks,
                    arm.body,
                    cname,
                    sp,
                    in_loop,
                    cb,
                    checker,
                    report,
                    depth + 1,
                );
                checker.flow(FlowOp::ExitScope);
                arm_snaps.push(match checker.flow(FlowOp::SnapshotBranch) {
                    FlowResult::Snapshot(s) => s,
                    _ => unreachable!(),
                });
            }
            if !arm_snaps.is_empty() {
                checker.flow(FlowOp::MergeBranches(&arm_snaps));
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            checker.flow(FlowOp::EnterScope);
            (cb.check_stmts)(
                table,
                view_masks,
                stmt_start as usize,
                stmt_len as usize,
                in_loop,
                checker,
                report,
            );
            if tail != ExprId::NONE {
                check_mut_receiver_path(
                    table,
                    view_masks,
                    tail,
                    cname,
                    sp,
                    in_loop,
                    cb,
                    checker,
                    report,
                    depth + 1,
                );
            }
            checker.flow(FlowOp::ExitScope);
        }
        _ => {
            (cb.check_expr_in)(
                table,
                view_masks,
                expr_id,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
        }
    }
}
