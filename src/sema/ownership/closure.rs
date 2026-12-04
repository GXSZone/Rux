//! Closure capture loan/move enforcement, `Fn`/`FnMut`/`FnOnce` invocation &
//! call-once move semantics, and `FnPtrCall` verification for `rux::sema::ownership`.

use super::super::borrow::{
    BorrowCheckOp, BorrowChecker, BorrowQuery, BorrowQueryResult,
};
use super::super::diagnostic::SemaReport;
use super::super::types::{
    check_closure_call_sig, check_fn_ptr_call_sig, check_value_against_expected, describe_type,
    is_type_copy, SemaBorrowEnv,
};
use super::{check_rvalue_index_move, extract_field_path};
use crate::core::cold_meta::{CaptureMode, ClosureFnKind};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};

/// Enforces `ByRef`, `ByMutRef`, and `ByMove` borrow/move semantics for `ExprView::Closure`.
///
/// Returns `true` when `ClosureMeta::captures` handled the captured environment directly,
/// so the caller does not double-acquire loans from a synthetic `env_init` struct literal.
pub(in crate::sema) fn check_closure_captures(
    table: &AstTable,
    closure_idx: u32,
    assigned_to: Option<SymbolId>,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) -> bool {
    let Some(meta) = table.cold.closure_meta(closure_idx).cloned() else {
        return false;
    };
    if meta.captures.is_empty() {
        return false;
    }

    for cap in &meta.captures {
        let cap_sp = if cap.span.start < cap.span.end {
            cap.span
        } else {
            sp
        };
        match cap.mode {
            CaptureMode::ByRef => {
                checker.check(
                    table,
                    BorrowCheckOp::AcquireVarLoan {
                        kind: BorrowKind::Shared,
                        target: cap.name,
                        holder: assigned_to,
                        span: cap_sp,
                    },
                    report,
                );
            }
            CaptureMode::ByMutRef => {
                checker.check(
                    table,
                    BorrowCheckOp::AcquireVarLoan {
                        kind: BorrowKind::Mutable,
                        target: cap.name,
                        holder: assigned_to,
                        span: cap_sp,
                    },
                    report,
                );
            }
            CaptureMode::ByMove => {
                let is_mut_ref_var = matches!(
                    checker.query(table, BorrowQuery::IsRefVar(cap.name)),
                    BorrowQueryResult::Bool(true)
                ) && matches!(
                    checker.query(table, BorrowQuery::RefKind(cap.name)),
                    BorrowQueryResult::Borrow(Some(BorrowKind::Mutable))
                );
                let is_non_copy = (cap.ty != TypeId::UNKNOWN && !is_type_copy(table, cap.ty))
                    || matches!(
                        checker.query(table, BorrowQuery::VarIsNonCopy(cap.name)),
                        BorrowQueryResult::Bool(true)
                    );
                if is_non_copy || is_mut_ref_var {
                    checker.check(
                        table,
                        BorrowCheckOp::CheckMoveSource {
                            source: cap.name,
                            span: cap_sp,
                        },
                        report,
                    );
                } else {
                    checker.check(
                        table,
                        BorrowCheckOp::CheckVarRead {
                            sym: cap.name,
                            span: cap_sp,
                        },
                        report,
                    );
                }
            }
        }
    }
    true
}

/// Validates an `ExprView::FnPtrCall` invocation (supporting both `FnPtr` and `ClosureTy`).
pub(in crate::sema) fn check_fn_ptr_call(
    table: &AstTable,
    fn_expr: ExprId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let callee_ty = match checker.query(table, BorrowQuery::InferExprType(fn_expr)) {
        BorrowQueryResult::Type(t) => t,
        _ => None,
    };

    if let Some(fty) = callee_ty {
        if let Some(sig_idx) = fty.fn_ptr_idx() {
            check_fn_ptr_call_sig(table, checker, sig_idx, args, sp, report);
            if let Some(sig) = table.cold.fn_ptr_sig(sig_idx).cloned() {
                for (&exp_ty, &arg_eid) in sig.param_types.iter().zip(args.iter()) {
                    apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
                }
            }
            return;
        }
        if let Some(cidx) = fty.closure_idx() {
            check_closure_var_invocation(table, cidx, fn_expr, args, sp, checker, report);
            return;
        }
        if !matches!(fty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
            report.push_simple(
                "E0618",
                format!(
                    "Expected function or closure, found `{}`",
                    describe_type(table, fty)
                ),
                sp,
            );
            return;
        }
    }

    if let Some((ExprView::Var(sym), _)) = table.pod.expr_node(fn_expr) {
        if let Some((fn_idx, func)) = table.functions.iter().enumerate().find(|(_, f)| f.name == sym)
        {
            if table.cold.fn_attrs(fn_idx).is_unsafe && !checker.is_in_unsafe() {
                report.push_simple(
                    "E0133",
                    format!(
                        "Call to unsafe function `{}` requires an `unsafe` function or block",
                        table.symbols.resolve(sym)
                    ),
                    sp,
                );
            }
            let is_catch_unwind = matches!(
                table.symbols.resolve(sym),
                "std::panic::catch_unwind" | "panic::catch_unwind" | "catch_unwind"
            );
            let arity_ok = args.len() == func.params.len() || (is_catch_unwind && args.len() == 1);
            if !func.is_generic && !arity_ok {
                report.push_simple(
                    "E0401",
                    format!(
                        "Function `{}` expects {} argument(s), but {} were supplied",
                        table.symbols.resolve(sym),
                        func.params.len(),
                        args.len()
                    ),
                    sp,
                );
            }
            if is_catch_unwind && args.len() == 1 {
                for &arg_eid in args {
                    let _ = checker.query(table, crate::sema::borrow::BorrowQuery::InferExprType(arg_eid));
                }
                return;
            }
            let param_tys: Vec<TypeId> = func.params.iter().map(|&(_, ty)| ty).collect();
            for (&exp_ty, &arg_eid) in param_tys.iter().zip(args.iter()) {
                check_value_against_expected(
                    table,
                    checker,
                    exp_ty,
                    arg_eid,
                    sp,
                    "function call",
                    report,
                );
                apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
            }
        }
    }
}

/// Checks an `ExprView::Call` whose `callee` symbol is a local closure or fn-ptr variable.
///
/// Returns `true` if `callee` resolved to a local callable variable and was fully handled.
pub(in crate::sema) fn check_callable_local_var_call(
    table: &AstTable,
    callee: SymbolId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) -> bool {
    if !matches!(
        checker.query(table, BorrowQuery::IsDeclaredVar(callee)),
        BorrowQueryResult::Bool(true)
    ) {
        return false;
    }
    let Some(vty) = (match checker.query(table, BorrowQuery::LookupVarType(callee)) {
        BorrowQueryResult::Type(t) => t,
        _ => None,
    }) else {
        return false;
    };

    if let Some(sig_idx) = vty.fn_ptr_idx() {
        checker.check(
            table,
            BorrowCheckOp::CheckVarRead {
                sym: callee,
                span: sp,
            },
            report,
        );
        check_fn_ptr_call_sig(table, checker, sig_idx, args, sp, report);
        if let Some(sig) = table.cold.fn_ptr_sig(sig_idx).cloned() {
            for (&exp_ty, &arg_eid) in sig.param_types.iter().zip(args.iter()) {
                apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
            }
        }
        return true;
    }

    if let Some(cidx) = vty.closure_idx() {
        check_closure_sym_invocation(table, cidx, callee, args, sp, checker, report);
        return true;
    }

    false
}

/// Checks explicit `__ClosureEnv_N::{call, call_mut, call_once}` method calls when present.
pub(in crate::sema) fn check_closure_trait_method_call(
    table: &AstTable,
    callee: SymbolId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(&recv_expr) = args.first() else {
        return;
    };
    let Some(cmeta) = (0u32..)
        .map_while(|i| table.cold.closure_meta(i))
        .find(|c| {
            c.call_fn_name == callee
                || c.call_mut_fn_name == callee
                || c.call_once_fn_name == callee
        })
    else {
        return;
    };

    let recv_sym = match table.pod.expr_node(recv_expr).map(|(v, _)| v) {
        Some(ExprView::Var(s)) | Some(ExprView::Borrow { target: s, .. }) => Some(s),
        _ => None,
    };
    let Some(sym) = recv_sym else {
        return;
    };

    if callee == cmeta.call_once_fn_name {
        if !cmeta.is_copy {
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(sym)),
                BorrowQueryResult::Bool(true)
            ) {
                super::emit_borrow_move_error(table, sym, Some(callee), sp, checker, report);
            } else {
                checker.check(
                    table,
                    BorrowCheckOp::CheckMoveSource {
                        source: sym,
                        span: sp,
                    },
                    report,
                );
            }
        }
    } else if callee == cmeta.call_mut_fn_name {
        checker.check(
            table,
            BorrowCheckOp::CheckClosureCallAccess {
                sym,
                requires_mut: true,
                span: sp,
            },
            report,
        );
    } else if callee == cmeta.call_fn_name {
        checker.check(
            table,
            BorrowCheckOp::CheckClosureCallAccess {
                sym,
                requires_mut: false,
                span: sp,
            },
            report,
        );
    }
}

fn check_closure_var_invocation(
    table: &AstTable,
    cidx: u32,
    fn_expr: ExprId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(cmeta) = table.cold.closure_meta(cidx).cloned() else {
        return;
    };
    check_closure_call_sig(table, checker, cidx, args, sp, report);
    for (&exp_ty, &arg_eid) in cmeta.param_types.iter().zip(args.iter()) {
        apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
    }

    match table.pod.expr_node(fn_expr).map(|(v, _)| v) {
        Some(ExprView::Var(csym)) => {
            enforce_closure_kind_on_sym(table, &cmeta, csym, sp, checker, report);
        }
        Some(ExprView::FieldAccess { .. }) => {
            if cmeta.fn_kind == ClosureFnKind::FnOnce && !cmeta.is_copy {
                if let Some((base_sym, fields)) = extract_field_path(table, fn_expr) {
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
        _ => {}
    }
}

fn check_closure_sym_invocation(
    table: &AstTable,
    cidx: u32,
    csym: SymbolId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(cmeta) = table.cold.closure_meta(cidx).cloned() else {
        return;
    };
    check_closure_call_sig(table, checker, cidx, args, sp, report);
    for (&exp_ty, &arg_eid) in cmeta.param_types.iter().zip(args.iter()) {
        apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
    }
    enforce_closure_kind_on_sym(table, &cmeta, csym, sp, checker, report);
}

fn enforce_closure_kind_on_sym(
    table: &AstTable,
    cmeta: &crate::core::cold_meta::ClosureMeta,
    csym: SymbolId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    match cmeta.fn_kind {
        ClosureFnKind::FnOnce => {
            if !cmeta.is_copy {
                if matches!(
                    checker.query(table, BorrowQuery::IsRefVar(csym)),
                    BorrowQueryResult::Bool(true)
                ) {
                    super::emit_borrow_move_error(table, csym, None, sp, checker, report);
                } else {
                    checker.check(
                        table,
                        BorrowCheckOp::CheckMoveSource {
                            source: csym,
                            span: sp,
                        },
                        report,
                    );
                }
            } else {
                checker.check(
                    table,
                    BorrowCheckOp::CheckVarRead {
                        sym: csym,
                        span: sp,
                    },
                    report,
                );
            }
        }
        ClosureFnKind::FnMut => {
            checker.check(
                table,
                BorrowCheckOp::CheckClosureCallAccess {
                    sym: csym,
                    requires_mut: true,
                    span: sp,
                },
                report,
            );
        }
        ClosureFnKind::Fn => {
            checker.check(
                table,
                BorrowCheckOp::CheckClosureCallAccess {
                    sym: csym,
                    requires_mut: false,
                    span: sp,
                },
                report,
            );
        }
    }
}

pub(in crate::sema) fn apply_callable_arg_move(
    table: &AstTable,
    expected_ty: TypeId,
    arg_expr: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    if expected_ty.is_explicit_ref() || super::is_borrowed_or_copy_special(expected_ty) {
        return;
    }
    let param_non_copy = expected_ty != TypeId::UNKNOWN
        && expected_ty != TypeId::GENERIC_T
        && !is_type_copy(table, expected_ty);
    let fallback_non_copy = expected_ty == TypeId::UNKNOWN
        && match checker.query(table, BorrowQuery::InferExprType(arg_expr)) {
            BorrowQueryResult::Type(t) => t,
            _ => None,
        }
        .is_some_and(|t| !super::is_borrowed_or_copy_special(t) && !is_type_copy(table, t));
    if !param_non_copy && !fallback_non_copy {
        return;
    }

    check_rvalue_index_move(table, arg_expr, sp, checker, report);
    match table.pod.expr_node(arg_expr).map(|(v, _)| v) {
        Some(ExprView::Var(sym)) => {
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(sym)),
                BorrowQueryResult::Bool(true)
            ) {
                super::emit_borrow_move_error(table, sym, None, sp, checker, report);
            } else {
                checker.check(
                    table,
                    BorrowCheckOp::MarkVarMoved {
                        source: sym,
                        span: sp,
                    },
                    report,
                );
            }
        }
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((base_sym, fields)) = extract_field_path(table, arg_expr) {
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
        _ => {}
    }
}
