//! `FnMut` mutable capture tracking, Polonius NLL closure-loan verification,
//! and `dyn Fn` / `dyn FnMut` / `dyn FnOnce` / `impl FnMut` call checking.
//!
//! Boundary invariant: strictly downward-only on `super::{scope, views, place}`,
//! `super::super::{diag, types}`, and `crate::core`.

use super::scope::BorrowChecker;
use super::super::diag::SemaReport;
use super::super::types::{
    check_value_against_expected, describe_type, is_type_copy, SemaBorrowEnv,
};
use crate::core::cold_meta::{CaptureMode, ClosureFnKind, DynTraitSpec, TraitBoundSpec};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

/// Resolved callable trait target for `Fn` / `FnMut` / `FnOnce` trait objects and `impl Trait`.
#[derive(Debug, Clone)]
pub(in crate::sema) struct TraitCallableInfo {
    pub fn_kind: ClosureFnKind,
    pub param_types: Vec<TypeId>,
    pub recv_is_shared_ref: bool,
    pub is_boxed: bool,
    pub is_impl_trait: bool,
}

#[inline]
fn strip_callable_trait_name(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

fn callable_kind_from_name(canon: &str) -> Option<ClosureFnKind> {
    match canon {
        "Fn" => Some(ClosureFnKind::Fn),
        "FnMut" => Some(ClosureFnKind::FnMut),
        "FnOnce" => Some(ClosureFnKind::FnOnce),
        _ => None,
    }
}

/// Extracts `(fn_kind, param_types, return_ty)` from a `DynTraitSpec` if it is `Fn` / `FnMut` / `FnOnce`.
fn extract_from_dyn_spec(
    table: &AstTable,
    spec: &DynTraitSpec,
    recv_is_shared_ref: bool,
    is_boxed: bool,
) -> Option<TraitCallableInfo> {
    let canon = strip_callable_trait_name(table.symbols.resolve(spec.trait_name));
    let fn_kind = callable_kind_from_name(canon)?;
    let param_types = extract_callable_params(table, &spec.trait_args);
    Some(TraitCallableInfo {
        fn_kind,
        param_types,
        recv_is_shared_ref,
        is_boxed,
        is_impl_trait: false,
    })
}

fn extract_from_bound(
    table: &AstTable,
    bound: &TraitBoundSpec,
) -> Option<TraitCallableInfo> {
    let canon = strip_callable_trait_name(table.symbols.resolve(bound.trait_name));
    let fn_kind = callable_kind_from_name(canon)?;
    let param_types = extract_callable_params(table, &bound.type_args);
    Some(TraitCallableInfo {
        fn_kind,
        param_types,
        recv_is_shared_ref: false,
        is_boxed: false,
        is_impl_trait: true,
    })
}

fn extract_callable_params(table: &AstTable, trait_args: &[TypeId]) -> Vec<TypeId> {
    if let Some(&arg0) = trait_args.first() {
        if arg0 == TypeId::UNIT {
            return Vec::new();
        }
        if let Some(tmeta) = arg0.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
            return tmeta.elem_types.clone();
        }
    }
    trait_args.to_vec()
}

/// Checks whether `ty` is a `Box<T>` struct and returns its inner `T` type.
pub(in crate::sema) fn unwrap_box_struct_inner(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    let TypeKind::Struct(sidx) = ty.strip_ref().classify() else {
        return None;
    };
    let sdef = table.structs.get(sidx)?;
    let sname = table.symbols.resolve(sdef.name);
    let short = sname.rsplit("::").next().unwrap_or(sname);
    let is_box_name = short == "Box"
        || short.starts_with("Box__")
        || short.starts_with("Box<")
        || short.starts_with("__Box_");
    if !is_box_name {
        return None;
    }
    for f in &sdef.fields {
        if let Some((pointee, _)) = f.ty.strip_one_raw_ptr() {
            return Some(pointee);
        }
    }
    None
}

/// Resolves `dyn Fn*`, `&dyn Fn*`, `&mut dyn Fn*`, `Box<dyn Fn*>`, or `impl Fn*` metadata for `ty`.
pub(in crate::sema) fn resolve_trait_callable(
    table: &AstTable,
    ty: TypeId,
) -> Option<TraitCallableInfo> {
    if matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return None;
    }
    let recv_is_shared_ref = ty.borrow_kind() == Some(BorrowKind::Shared);
    let stripped = ty.strip_one_ref();

    if let Some(box_inner) = unwrap_box_struct_inner(table, stripped) {
        if let Some(didx) = box_inner.dyn_trait_idx() {
            let spec = table.cold.pools().dyn_traits.get(didx as usize)?;
            return extract_from_dyn_spec(table, spec, recv_is_shared_ref, true);
        }
    }

    if let Some(didx) = stripped.dyn_trait_idx() {
        let spec = table.cold.pools().dyn_traits.get(didx as usize)?;
        return extract_from_dyn_spec(table, spec, recv_is_shared_ref, false);
    }

    if let Some(it_meta) = table.cold.find_impl_trait_by_type(stripped) {
        if let Some(resolved) = it_meta.resolved_ty {
            if let Some(cidx) = resolved.closure_idx() {
                if let Some(cmeta) = table.cold.closure_meta(cidx) {
                    return Some(TraitCallableInfo {
                        fn_kind: cmeta.fn_kind,
                        param_types: cmeta.param_types.clone(),
                        recv_is_shared_ref,
                        is_boxed: false,
                        is_impl_trait: true,
                    });
                }
            }
        }
        for b in &it_meta.bounds {
            if !b.is_negative && !b.is_maybe {
                if let Some(info) = extract_from_bound(table, b) {
                    return Some(TraitCallableInfo {
                        recv_is_shared_ref,
                        ..info
                    });
                }
            }
        }
    }

    None
}

/// Returns `true` when `ty` is any callable type (fn ptr, closure, `dyn Fn*`, `Box<dyn Fn*>`, or `impl Fn*`).
#[inline]
pub(in crate::sema) fn is_any_callable_type(table: &AstTable, ty: TypeId) -> bool {
    ty.is_fn_ptr() || ty.is_closure_ty() || resolve_trait_callable(table, ty).is_some()
}

/// Enforces `Fn` / `FnMut` / `FnOnce` call-site mutability, move semantics, and Polonius NLL loan checks
/// for `dyn Fn*`, `Box<dyn Fn*>`, and `impl Fn*` callees.
pub(in crate::sema) fn check_trait_callable_invocation(
    table: &AstTable,
    checker: &mut BorrowChecker,
    fn_expr: ExprId,
    info: &TraitCallableInfo,
    args: &[ExprId],
    sp: Span,
    report: &mut SemaReport,
) {
    if args.len() != info.param_types.len() {
        report.push_simple(
            "E0401",
            format!(
                "Callable expects {} argument(s), but {} were supplied",
                info.param_types.len(),
                args.len()
            ),
            sp,
        );
    }
    for (&exp_ty, &arg_eid) in info.param_types.iter().zip(args.iter()) {
        check_value_against_expected(
            table,
            checker,
            exp_ty,
            arg_eid,
            sp,
            "callable invocation",
            report,
        );
    }

    let fn_sym = match table.pod.expr_node(fn_expr).map(|(v, _)| v) {
        Some(ExprView::Var(sym)) => Some(sym),
        _ => None,
    };

    match info.fn_kind {
        ClosureFnKind::Fn => {
            if let Some(sym) = fn_sym {
                checker.check_closure_call_access(table, sym, false, sp, report);
            }
        }
        ClosureFnKind::FnMut => {
            if info.recv_is_shared_ref {
                let kind_lbl = if info.is_boxed { "Box<dyn FnMut>" } else { "dyn FnMut" };
                report.push_simple(
                    "E0596",
                    format!(
                        "Cannot call `FnMut` callable behind `&` shared reference (`{}`)",
                        kind_lbl
                    ),
                    sp,
                );
                return;
            }
            if let Some(sym) = fn_sym {
                checker.check_closure_call_access(table, sym, true, sp, report);
            }
        }
        ClosureFnKind::FnOnce => {
            if let Some(sym) = fn_sym {
                let is_ref_binding = checker.is_ref_var(sym) && !info.is_boxed;
                if is_ref_binding {
                    report.push_simple(
                        "E0507",
                        format!(
                            "Cannot invoke `FnOnce` callable `{}` out of borrowed reference",
                            table.symbols.resolve(sym)
                        ),
                        sp,
                    );
                } else {
                    checker.check_move_source(table, sym, sp, report);
                }
            } else if info.recv_is_shared_ref {
                report.push_simple(
                    "E0507",
                    "Cannot invoke `FnOnce` callable out of borrowed reference".to_string(),
                    sp,
                );
            }
        }
    }
}

/// Validates closure capture mode invariants (`Fn` vs `FnMut` vs `FnOnce`), mutable access
/// for `ByMutRef` captures, and Polonius NLL loan acquisition for closures.
pub(in crate::sema) fn check_fn_mut_capture_consistency(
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
                checker.acquire_var_loan(
                    table,
                    BorrowKind::Shared,
                    cap.name,
                    assigned_to,
                    cap_sp,
                    report,
                );
            }
            CaptureMode::ByMutRef => {
                if meta.fn_kind == ClosureFnKind::Fn {
                    report.push_simple(
                        "E0596",
                        format!(
                            "Cannot mutably capture `{}` inside an `Fn` closure (requires `FnMut`)",
                            table.symbols.resolve(cap.name)
                        ),
                        cap_sp,
                    );
                }
                checker.acquire_var_loan(
                    table,
                    BorrowKind::Mutable,
                    cap.name,
                    assigned_to,
                    cap_sp,
                    report,
                );
            }
            CaptureMode::ByMove => {
                let is_mut_ref_var = checker.is_ref_var(cap.name)
                    && checker.ref_kind(cap.name) == Some(BorrowKind::Mutable);
                let is_non_copy = (cap.ty != TypeId::UNKNOWN && !is_type_copy(table, cap.ty))
                    || checker.var_is_non_copy(table, cap.name);
                if is_non_copy || is_mut_ref_var {
                    checker.check_move_source(table, cap.name, cap_sp, report);
                } else {
                    checker.check_var_read(table, cap.name, cap_sp, report);
                }
            }
        }
    }
    true
}

/// Checks assigning or passing a closure/callable expression into an expected `dyn Fn*` / `Box<dyn Fn*>` / `impl Fn*` slot.
pub(in crate::sema) fn check_callable_trait_assign_compat(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    let Some(exp_info) = resolve_trait_callable(table, expected) else {
        return;
    };
    if exp_info.is_impl_trait && expected.is_impl_trait() {
        // Opaque `impl Fn*` return/param checks are handled by `check_value_against_expected` / `call_bounds`.
        return;
    }
    let Some(act_ty) = env.infer_expr_ty(table, value) else {
        return;
    };
    if matches!(act_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return;
    }
    let act_inner = unwrap_box_struct_inner(table, act_ty.strip_one_ref())
        .unwrap_or_else(|| act_ty.strip_one_ref());
    if let Some(cidx) = act_inner.closure_idx() {
        if let Some(cmeta) = table.cold.closure_meta(cidx) {
            let kind_ok = match exp_info.fn_kind {
                ClosureFnKind::Fn => cmeta.fn_kind == ClosureFnKind::Fn,
                ClosureFnKind::FnMut => {
                    matches!(cmeta.fn_kind, ClosureFnKind::Fn | ClosureFnKind::FnMut)
                }
                ClosureFnKind::FnOnce => true,
            };
            if !kind_ok {
                report.push_simple(
                    "E0277",
                    format!(
                        "Expected a closure implementing `{}`, found `{}` in {}",
                        match exp_info.fn_kind {
                            ClosureFnKind::Fn => "Fn",
                            ClosureFnKind::FnMut => "FnMut",
                            ClosureFnKind::FnOnce => "FnOnce",
                        },
                        describe_type(table, act_ty),
                        context
                    ),
                    span,
                );
            }
        }
    }
}
