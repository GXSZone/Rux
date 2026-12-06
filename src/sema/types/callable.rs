//! Type-compatibility validation for tuples (`TupleLit`), bare function pointers
//! (`FnPtr`, `FnPtrCall`), and capturing-closure-to-`fn(...)` coercion rejection (`E0308`).

use super::super::diagnostic::SemaReport;
use super::compat::{describe_type, infer_concrete_ty, SemaBorrowEnv};
use crate::core::cold_meta::{ClosureMeta, FnPtrSig};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, TypeId, TypeKind};

/// Validates expected `FnPtr` or `Tuple` assignment/call-argument/return compatibility (`E0308`).
pub(in crate::sema) fn check_fn_ptr_or_tuple_assign(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if expected == TypeId::UNKNOWN || value == ExprId::NONE {
        return;
    }
    if let Some(sig_idx) = expected.fn_ptr_idx() {
        check_fn_ptr_coercion(table, env, expected, sig_idx, value, span, context, report);
        return;
    }
    if let Some(tidx) = expected.tuple_idx() {
        check_tuple_assign_compat(table, env, expected, tidx, value, span, context, report);
        return;
    }
    // Also reject passing a `TupleLit` when a non-tuple concrete expected type is given.
    if let Some((ExprView::TupleLit { .. }, _)) = table.pod.expr_node(value) {
        if !matches!(expected, TypeId::GENERIC_T | TypeId::NEVER) && !expected.is_self_type() {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in {}: expected `{}`, found tuple",
                    context,
                    describe_type(table, expected)
                ),
                span,
            );
        }
    }
}

fn check_fn_ptr_coercion(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    exp_sig_idx: u32,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    let Some(exp_sig) = table.cold.fn_ptr_sig(exp_sig_idx) else {
        return;
    };

    if let Some((ExprView::Closure { closure_idx, .. }, _)) = table.pod.expr_node(value) {
        if let Some(cmeta) = table.cold.closure_meta(closure_idx) {
            check_closure_to_fn_ptr(table, expected, exp_sig, cmeta, span, context, report);
        }
        return;
    }

    if let Some(act_ty) = env.infer_expr_ty(table, value) {
        if let Some(cidx) = act_ty.closure_idx() {
            if let Some(cmeta) = table.cold.closure_meta(cidx) {
                check_closure_to_fn_ptr(table, expected, exp_sig, cmeta, span, context, report);
            }
            return;
        }
        if let Some(act_sig_idx) = act_ty.fn_ptr_idx() {
            if act_sig_idx == exp_sig_idx {
                return;
            }
            if let Some(act_sig) = table.cold.fn_ptr_sig(act_sig_idx) {
                let (exp_abi, exp_var) = table.cold.fn_ptr_abi(exp_sig_idx);
                let (act_abi, act_var) = table.cold.fn_ptr_abi(act_sig_idx);
                if exp_abi != act_abi
                    || exp_var != act_var
                    || !fn_sigs_compatible(table, exp_sig, act_sig)
                {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched function pointer types in {}: expected `{}`, found `{}`",
                            context,
                            describe_type(table, expected),
                            describe_type(table, act_ty)
                        ),
                        span,
                    );
                }
            }
            return;
        }
        if !matches!(act_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in {}: expected `{}`, found `{}`",
                    context,
                    describe_type(table, expected),
                    describe_type(table, act_ty)
                ),
                span,
            );
            return;
        }
    }

    if let Some((ExprView::Var(sym), _)) = table.pod.expr_node(value) {
        if !env.is_declared_var(sym) {
            let (exp_abi, exp_var) = table.cold.fn_ptr_abi(exp_sig_idx);
            if let Some((fn_idx, func)) = table
                .functions
                .iter()
                .enumerate()
                .find(|(_, f)| f.name == sym)
            {
                let fn_is_unsafe = table.cold.fn_attrs(fn_idx).is_unsafe;
                let fn_abi = table
                    .cold
                    .pools()
                    .ext
                    .view()
                    .fn_exports
                    .iter()
                    .find(|e| e.fn_idx == fn_idx as u32)
                    .map(|e| e.abi)
                    .unwrap_or_default();
                let params_match = func.params.len() == exp_sig.param_types.len()
                    && func
                        .params
                        .iter()
                        .zip(exp_sig.param_types.iter())
                        .all(|(&(_, actual_p), &exp_p)| callable_elem_types_compat(table, exp_p, actual_p, false));
                let ret_match = callable_elem_types_compat(table, exp_sig.return_ty, func.return_ty, false);
                let safety_ok = !fn_is_unsafe || exp_sig.is_unsafe;
                if !params_match || !ret_match || !safety_ok || fn_abi != exp_abi || exp_var {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched function signature in {}: function `{}` cannot coerce to `{}`",
                            context,
                            table.symbols.resolve(sym),
                            describe_type(table, expected)
                        ),
                        span,
                    );
                }
            } else if let Some(ef) = table
                .cold
                .pools()
                .ext
                .view()
                .extern_fns
                .iter()
                .find(|ef| ef.local_name == sym)
            {
                let params_match = ef.params.len() == exp_sig.param_types.len()
                    && ef
                        .params
                        .iter()
                        .zip(exp_sig.param_types.iter())
                        .all(|(&actual_p, &exp_p)| callable_elem_types_compat(table, exp_p, actual_p, false));
                let ret_match = callable_elem_types_compat(table, exp_sig.return_ty, ef.return_ty, false);
                let safety_ok = !ef.is_unsafe || exp_sig.is_unsafe;
                if !params_match
                    || !ret_match
                    || !safety_ok
                    || ef.abi != exp_abi
                    || ef.is_variadic != exp_var
                {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched extern function signature in {}: `{}` cannot coerce to `{}`",
                            context,
                            table.symbols.resolve(sym),
                            describe_type(table, expected)
                        ),
                        span,
                    );
                }
            }
        }
    }
}

fn check_closure_to_fn_ptr(
    table: &AstTable,
    expected: TypeId,
    exp_sig: &FnPtrSig,
    cmeta: &ClosureMeta,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if !cmeta.captures.is_empty() {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in {}: closures can only be coerced to `{}` if they do not capture any variables",
                context,
                describe_type(table, expected)
            ),
            span,
        );
        return;
    }
    let params_match = cmeta.param_types.len() == exp_sig.param_types.len()
        && cmeta
            .param_types
            .iter()
            .zip(exp_sig.param_types.iter())
            .all(|(&actual_p, &exp_p)| callable_elem_types_compat(table, exp_p, actual_p, false));
    let ret_match = callable_elem_types_compat(table, exp_sig.return_ty, cmeta.return_ty, false);
    if !params_match || !ret_match {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched closure signature in {}: expected `{}`, found closure with {} parameter(s) returning `{}`",
                context,
                describe_type(table, expected),
                cmeta.param_types.len(),
                describe_type(table, cmeta.return_ty)
            ),
            span,
        );
    }
}

fn fn_sigs_compatible(table: &AstTable, expected: &FnPtrSig, actual: &FnPtrSig) -> bool {
    if actual.is_unsafe && !expected.is_unsafe {
        return false;
    }
    if expected.param_types.len() != actual.param_types.len() {
        return false;
    }
    expected
        .param_types
        .iter()
        .zip(actual.param_types.iter())
        .all(|(&e, &a)| callable_elem_types_compat(table, e, a, false))
        && callable_elem_types_compat(table, expected.return_ty, actual.return_ty, false)
}

fn check_tuple_assign_compat(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    exp_tidx: u32,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    let Some(exp_meta) = table.cold.tuple_meta(exp_tidx) else {
        return;
    };

    if let Some((ExprView::TupleLit { list_start, list_len }, _)) = table.pod.expr_node(value) {
        if list_len as usize != exp_meta.elem_types.len() {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched tuple arity in {}: expected `{}` ({} element(s)), found tuple with {} element(s)",
                    context,
                    describe_type(table, expected),
                    exp_meta.elem_types.len(),
                    list_len
                ),
                span,
            );
            return;
        }
        let items = table.pod.expr_list(list_start, list_len);
        for (&exp_elem, &item_eid) in exp_meta.elem_types.iter().zip(items.iter()) {
            check_value_against_expected(table, env, exp_elem, item_eid, span, context, report);
        }
        return;
    }

    if let Some(act_ty) = infer_concrete_ty(table, env, value) {
        if act_ty == expected {
            return;
        }
        if let Some(act_tidx) = act_ty.tuple_idx() {
            let allow_ref_downgrade = context == "assignment";
            if let Some(act_meta) = table.cold.tuple_meta(act_tidx) {
                let compat = exp_meta.elem_types.len() == act_meta.elem_types.len()
                    && exp_meta
                        .elem_types
                        .iter()
                        .zip(act_meta.elem_types.iter())
                        .all(|(&e, &a)| {
                            callable_elem_types_compat(table, e, a, allow_ref_downgrade)
                        });
                if !compat {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched tuple types in {}: expected `{}`, found `{}`",
                            context,
                            describe_type(table, expected),
                            describe_type(table, act_ty)
                        ),
                        span,
                    );
                }
            }
            return;
        }
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in {}: expected `{}`, found `{}`",
                context,
                describe_type(table, expected),
                describe_type(table, act_ty)
            ),
            span,
        );
    }
}

/// Validates a single value expression against an expected type (handling fn-ptrs, tuples, and scalars).
pub(in crate::sema) fn check_value_against_expected(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    actual_expr: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if expected == TypeId::UNKNOWN || actual_expr == ExprId::NONE {
        return;
    }
    if expected.is_fn_ptr() || expected.is_tuple() {
        check_fn_ptr_or_tuple_assign(table, env, expected, actual_expr, span, context, report);
        return;
    }
    if let Some((ExprView::TupleLit { .. }, _)) = table.pod.expr_node(actual_expr) {
        if !matches!(expected, TypeId::GENERIC_T | TypeId::NEVER) && !expected.is_self_type() {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in {}: expected `{}`, found tuple",
                    context,
                    describe_type(table, expected)
                ),
                span,
            );
            return;
        }
    }
    let Some(act_ty) = infer_concrete_ty(table, env, actual_expr) else {
        return;
    };
    let effective_act = match table.pod.expr_node(actual_expr).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, target }) => {
            let target_ty = if !act_ty.is_explicit_ref() && env.is_ref_var(target) {
                env.ref_kind(target)
                    .map(|rk| TypeId::ref_of_elem(act_ty, rk))
                    .unwrap_or(act_ty)
            } else {
                act_ty
            };
            TypeId::ref_of_elem(target_ty, kind)
        }
        Some(ExprView::BorrowField { kind, .. }) => TypeId::ref_of_elem(act_ty, kind),
        Some(ExprView::Var(sym)) if env.is_ref_var(sym) && !act_ty.is_explicit_ref() => {
            env.ref_kind(sym)
                .map(|rk| TypeId::ref_of_elem(act_ty, rk))
                .unwrap_or(act_ty)
        }
        Some(ExprView::Call { callee, .. })
            if table.symbols.resolve(callee) == "__elem_borrow" && !act_ty.is_explicit_ref() =>
        {
            TypeId::ref_of_elem(act_ty, BorrowKind::Shared)
        }
        _ => act_ty,
    };
    let allow_ref_downgrade = context == "assignment";
    if !expr_matches_expected_type(table, expected, effective_act, actual_expr, allow_ref_downgrade) {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in {}: expected `{}`, found `{}`",
                context,
                describe_type(table, expected),
                describe_type(table, effective_act)
            ),
            span,
        );
    }
}

/// Validates arity, unsafe boundary, and parameter types for a `FnPtr` signature call (`E0133` / `E0401` / `E0308`).
pub(in crate::sema) fn check_fn_ptr_call_sig(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    sig_idx: u32,
    args: &[ExprId],
    span: Span,
    report: &mut SemaReport,
) {
    let Some(sig) = table.cold.fn_ptr_sig(sig_idx) else {
        return;
    };
    if sig.is_unsafe && !env.is_in_unsafe() {
        report.push_simple(
            "E0133",
            "Call to `unsafe fn` function pointer is unsafe and requires an `unsafe` function or block"
                .to_string(),
            span,
        );
    }
    let (_, is_variadic) = table.cold.fn_ptr_abi(sig_idx);
    if is_variadic {
        if args.len() < sig.param_types.len() {
            report.push_simple(
                "E0401",
                format!(
                    "Variadic function pointer expects at least {} argument(s), but {} were supplied",
                    sig.param_types.len(),
                    args.len()
                ),
                span,
            );
        }
    } else if args.len() != sig.param_types.len() {
        report.push_simple(
            "E0401",
            format!(
                "Function pointer expects {} argument(s), but {} were supplied",
                sig.param_types.len(),
                args.len()
            ),
            span,
        );
    }
    for (&exp_ty, &arg_eid) in sig.param_types.iter().zip(args.iter()) {
        check_value_against_expected(
            table,
            env,
            exp_ty,
            arg_eid,
            span,
            "function pointer call",
            report,
        );
    }
}

/// Validates arity and parameter types for a direct closure invocation (`E0401` / `E0308`).
pub(in crate::sema) fn check_closure_call_sig(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    closure_idx: u32,
    args: &[ExprId],
    span: Span,
    report: &mut SemaReport,
) {
    let Some(cmeta) = table.cold.closure_meta(closure_idx) else {
        return;
    };
    if args.len() != cmeta.param_types.len() {
        report.push_simple(
            "E0401",
            format!(
                "Closure expects {} argument(s), but {} were supplied",
                cmeta.param_types.len(),
                args.len()
            ),
            span,
        );
    }
    for (&exp_ty, &arg_eid) in cmeta.param_types.iter().zip(args.iter()) {
        check_value_against_expected(table, env, exp_ty, arg_eid, span, "closure call", report);
    }
}

fn callable_elem_types_compat(
    table: &AstTable,
    expected: TypeId,
    actual: TypeId,
    allow_ref_downgrade: bool,
) -> bool {
    if expected == actual
        || matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
    {
        return true;
    }
    if let (Some(ep), Some(ap)) = (expected.pin_inner_ty(), actual.pin_inner_ty()) {
        return callable_elem_types_compat(table, ep, ap, allow_ref_downgrade);
    }
    if let Some(ep) = expected.pin_inner_ty() {
        if let Some(ap) = unwrap_pin_struct_inner(table, actual) {
            return callable_elem_types_compat(table, ep, ap, allow_ref_downgrade);
        }
    }
    if let Some(ap) = actual.pin_inner_ty() {
        if let Some(ep) = unwrap_pin_struct_inner(table, expected) {
            return callable_elem_types_compat(table, ep, ap, allow_ref_downgrade);
        }
    }
    if let (Some(ebk), Some(abk)) = (expected.borrow_kind(), actual.borrow_kind()) {
        let exp_inner = expected.strip_one_ref();
        let act_inner = actual.strip_one_ref();
        if ebk == BorrowKind::Mutable
            && abk == BorrowKind::Shared
            && (!allow_ref_downgrade || exp_inner.is_dyn_trait())
        {
            return false;
        }
        return callable_elem_types_compat(table, exp_inner, act_inner, allow_ref_downgrade);
    }
    if let (Some(ei), Some(ai)) = (expected.dyn_trait_idx(), actual.dyn_trait_idx()) {
        let pools = table.cold.pools();
        if let (Some(es), Some(as_)) = (pools.dyn_traits.get(ei as usize), pools.dyn_traits.get(ai as usize)) {
            let e_tr = super::super::trait_sys::strip_trait_path(table.symbols.resolve(es.trait_name));
            let a_tr = super::super::trait_sys::strip_trait_path(table.symbols.resolve(as_.trait_name));
            let same_tr = es.trait_name == as_.trait_name || e_tr == a_tr;
            let assoc_ok = es.assoc_bindings.iter().all(|eb| {
                as_.assoc_bindings.iter().any(|ab| ab.name == eb.name && ab.ty == eb.ty)
            });
            let auto_ok = es.auto_bounds.iter().all(|&eab| {
                let ec = super::super::trait_sys::strip_trait_path(table.symbols.resolve(eab));
                as_.auto_bounds.iter().any(|&aab| {
                    aab == eab
                        || super::super::trait_sys::strip_trait_path(table.symbols.resolve(aab)) == ec
                })
            });
            return same_tr && es.trait_args == as_.trait_args && assoc_ok && auto_ok;
        }
        return false;
    }
    if let (Some(et), Some(at)) = (
        expected.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
        actual.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
    ) {
        return et.elem_types.len() == at.elem_types.len()
            && et
                .elem_types
                .iter()
                .zip(at.elem_types.iter())
                .all(|(&e, &a)| callable_elem_types_compat(table, e, a, allow_ref_downgrade));
    }
    if let (Some(ei), Some(ai)) = (expected.fn_ptr_idx(), actual.fn_ptr_idx()) {
        if let (Some(ef), Some(af)) = (table.cold.fn_ptr_sig(ei), table.cold.fn_ptr_sig(ai)) {
            return table.cold.fn_ptr_abi(ei) == table.cold.fn_ptr_abi(ai)
                && fn_sigs_compatible(table, ef, af);
        }
    }
    false
}

fn expr_matches_expected_type(
    table: &AstTable,
    expected: TypeId,
    actual: TypeId,
    actual_expr: ExprId,
    allow_ref_downgrade: bool,
) -> bool {
    if callable_elem_types_compat(table, expected, actual, allow_ref_downgrade) {
        return true;
    }
    let view = table.pod.expr_node(actual_expr).map(|(v, _)| v);
    if expected == TypeId::USIZE
        && actual == TypeId::I32
        && match view {
            Some(ExprView::SliceLen(_)) => true,
            Some(ExprView::Call { callee, .. }) => matches!(
                table.symbols.resolve(callee),
                "Vec::len" | "String::len" | "HashMap::len"
            ),
            _ => false,
        }
    {
        return true;
    }
    if expected.is_integer()
        && actual.is_integer()
        && (matches!(view, Some(ExprView::IntLit(_)))
            || (expected.is_64bit_int() && matches!(view, Some(ExprView::Int64Lit { .. }))))
    {
        return true;
    }
    if let (
        TypeKind::RawPtr {
            inner: ei,
            mutable: em,
        },
        TypeKind::RawPtr {
            inner: ai,
            mutable: am,
        },
    ) = (expected.classify(), actual.classify())
    {
        return (!em || am)
            && (ei == ai || ei == TypeId::UNKNOWN || ai == TypeId::UNKNOWN);
    }
    false
}

fn unwrap_pin_struct_inner(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    if let TypeKind::Struct(sidx) = ty.classify() {
        let sdef = table.structs.get(sidx)?;
        let sname = table.symbols.resolve(sdef.name);
        if (sname == "Pin" || sname.starts_with("__Pin_")) && sdef.fields.len() == 1 {
            return Some(sdef.fields[0].ty);
        }
    }
    None
}

/// Validates transparent `Pin<P>` assignment, parameter passing, and return compatibility (`E0308`).
pub(in crate::sema) fn check_pin_assign_compat(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if !expected.is_pin() && !matches!(env.infer_expr_ty(table, value), Some(t) if t.is_pin()) {
        return;
    }
    if expected == TypeId::UNKNOWN
        || matches!(expected, TypeId::GENERIC_T | TypeId::NEVER)
        || expected.is_self_type()
        || value == ExprId::NONE
    {
        return;
    }
    check_value_against_expected(table, env, expected, value, span, context, report);
}
