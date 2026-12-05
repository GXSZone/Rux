//! Dynamic trait object (`dyn Trait`) coercion (`DynCoerce`), virtual method
//! dispatch (`DynCall`), and fat-pointer compatibility checks for `rux::sema::types`.
//!
//! Boundary invariant: depends solely on `super::{callable, compat}`,
//! `super::super::{diagnostic, trait_sys}`, and `crate::core`.

use super::super::diagnostic::SemaReport;
use super::super::trait_sys::object_safety::{
    check_dyn_method_dispatchable, check_trait_object_safe_by_name, method_has_self_sized_bound,
};
use super::super::trait_sys::{strip_trait_path, verify_dyn_coerce_bounds};
use super::callable::check_value_against_expected;
use super::compat::{describe_type, infer_concrete_ty, SemaBorrowEnv};
use crate::core::cold_meta::{AssocBindingSpec, DynTraitSpec, TraitBoundSpec, TraitExtKey};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, TypeId, TypeKind};

#[derive(Clone, Copy)]
enum FatPtrSource {
    Ref { inner: TypeId, is_mut: bool },
    Raw { inner: TypeId, is_mut: bool },
    Boxed { inner: TypeId },
}

impl FatPtrSource {
    fn inner(self) -> TypeId {
        match self {
            Self::Ref { inner, .. } | Self::Raw { inner, .. } | Self::Boxed { inner } => inner,
        }
    }

    fn is_mut(self) -> bool {
        match self {
            Self::Ref { is_mut, .. } | Self::Raw { is_mut, .. } => is_mut,
            Self::Boxed { .. } => true,
        }
    }

    fn is_raw(self) -> bool {
        matches!(self, Self::Raw { .. })
    }

    fn is_boxed(self) -> bool {
        matches!(self, Self::Boxed { .. })
    }
}

/// Extracts the underlying `TypeId::dyn_trait` from a `dyn` or `&dyn`/`*dyn` type.
#[inline]
pub(in crate::sema) fn unwrap_dyn_base(ty: TypeId) -> TypeId {
    if let Some((inner, _)) = ty.strip_one_raw_ptr() {
        inner.strip_ref()
    } else {
        ty.strip_ref()
    }
}

/// Resolves an expression's effective type preserving `&T`/`&mut T` and `*const T`/`*mut T` wrappers.
pub(in crate::sema) fn effective_dyn_expr_ty(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr_id: ExprId,
) -> Option<TypeId> {
    let base_ty = infer_concrete_ty(table, env, expr_id)?;
    if base_ty.is_raw_ptr() || base_ty.is_explicit_ref() {
        return Some(base_ty);
    }
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, target }) => {
            let target_ty = if !base_ty.is_explicit_ref() && env.is_ref_var(target) {
                env.ref_kind(target)
                    .map(|rk| TypeId::ref_of_elem(base_ty, rk))
                    .unwrap_or(base_ty)
            } else {
                base_ty
            };
            Some(TypeId::ref_of_elem(target_ty, kind))
        }
        Some(ExprView::BorrowField { kind, .. }) => Some(TypeId::ref_of_elem(base_ty, kind)),
        Some(ExprView::Var(sym)) if env.is_ref_var(sym) => {
            Some(env.ref_kind(sym).map(|rk| TypeId::ref_of_elem(base_ty, rk)).unwrap_or(base_ty))
        }
        _ => Some(base_ty),
    }
}

fn classify_fat_ptr_source(table: &AstTable, ty: TypeId) -> Option<FatPtrSource> {
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return classify_fat_ptr_source(table, pin_inner);
    }
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if let Some(box_inner) = super::super::trait_sys::unwrap_box_inner_ty(table, inner) {
            if box_inner.is_dyn_trait() {
                return Some(FatPtrSource::Boxed { inner: box_inner });
            }
        }
        return Some(FatPtrSource::Ref {
            inner,
            is_mut: bk == BorrowKind::Mutable,
        });
    }
    if let Some((inner, is_mut)) = ty.strip_one_raw_ptr() {
        return Some(FatPtrSource::Raw { inner, is_mut });
    }
    if let Some(box_inner) = super::super::trait_sys::unwrap_box_inner_ty(table, ty) {
        return Some(FatPtrSource::Boxed { inner: box_inner });
    }
    None
}

/// Returns true if `a` and `b` represent the same type, treating a closure `TypeId`
/// and its synthesized `__ClosureEnv_N` struct as equivalent.
fn closure_types_equivalent(table: &AstTable, a: TypeId, b: TypeId) -> bool {
    if a == b {
        return true;
    }
    let matches_env = |c_ty: TypeId, s_ty: TypeId| {
        if let (Some(cidx), TypeKind::Struct(sidx)) = (c_ty.closure_idx(), s_ty.classify()) {
            return table
                .cold
                .closure_meta(cidx)
                .is_some_and(|m| m.env_struct_idx == Some(sidx));
        }
        false
    };
    matches_env(a, b) || matches_env(b, a)
}

/// Validates `ExprView::DynCoerce { expr, vtable_spec_idx, is_mut }`:
/// - target trait object safety (`E0038`)
/// - mutability compatibility (`&T` -> `&mut dyn Trait` emits `E0596`; `*const T` -> `*mut dyn` emits `E0308`)
/// - concrete type matches `VTableMeta` (`E0308`)
/// - concrete type implements the trait + all `auto_bounds` (`E0277`)
pub(in crate::sema) fn check_dyn_coerce(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr: ExprId,
    vtable_spec_idx: u32,
    is_mut: bool,
    span: Span,
    report: &mut SemaReport,
) {
    let Some(vt) = table.cold.pools().vtable_specs.get(vtable_spec_idx as usize).cloned() else {
        report.push_simple(
            "E0308",
            format!("Missing vtable specification #{} for trait object coercion", vtable_spec_idx),
            span,
        );
        return;
    };

    let dyn_base = unwrap_dyn_base(vt.dyn_ty);
    let dyn_spec: Option<DynTraitSpec> = dyn_base
        .dyn_trait_idx()
        .and_then(|idx| table.cold.pools().dyn_traits.get(idx as usize))
        .cloned();
    let target_trait_name = dyn_spec
        .as_ref()
        .map(|s| s.trait_name)
        .unwrap_or(vt.trait_name);
    let target_desc = if dyn_base != TypeId::UNKNOWN {
        describe_type(table, dyn_base)
    } else {
        format!("dyn {}", table.symbols.resolve(target_trait_name))
    };

    let src_ty_opt = effective_dyn_expr_ty(table, env, expr);
    let mut src_concrete_from_expr: Option<TypeId> = None;

    if let Some(src_ty) = src_ty_opt {
        if src_ty != TypeId::NEVER {
            let Some(src_ptr) = classify_fat_ptr_source(table, src_ty) else {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched types in trait object coercion: expected reference, Box, or pointer to `{}`, found `{}`",
                        target_desc,
                        describe_type(table, src_ty)
                    ),
                    span,
                );
                return;
            };

            if is_mut && !src_ptr.is_mut() && !src_ptr.is_boxed() {
                if src_ptr.is_raw() {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched types: cannot coerce `*const` pointer `{}` to `*mut {}`",
                            describe_type(table, src_ty),
                            target_desc
                        ),
                        span,
                    );
                } else {
                    report.push_simple(
                        "E0596",
                        format!(
                            "Cannot borrow `{}` as mutable to coerce into `&mut {}`",
                            describe_type(table, src_ty),
                            target_desc
                        ),
                        span,
                    );
                }
            }

            if vt.dyn_ty.is_raw_ptr() && !src_ptr.is_raw() {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched types: expected raw pointer `*{} {}`, found reference `{}`",
                        if is_mut { "mut" } else { "const" },
                        target_desc,
                        describe_type(table, src_ty)
                    ),
                    span,
                );
            }

            let inner = src_ptr.inner();
            if !matches!(inner, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                src_concrete_from_expr = Some(inner);
                if !matches!(vt.concrete_ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    && !closure_types_equivalent(table, inner, vt.concrete_ty)
                {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched concrete type in trait object coercion: expected `{}`, found `{}`",
                            describe_type(table, vt.concrete_ty),
                            describe_type(table, inner)
                        ),
                        span,
                    );
                }
            }
        }
    }

    // Object safety: `verify_trait_impls` checks all interned `DynTraitSpec`s; check directly only
    // if `vt.dyn_ty` has no entry in `AstColdMeta::dyn_traits`.
    if dyn_spec.is_none() {
        if let Some(diag) = check_trait_object_safe_by_name(table, target_trait_name, &[], span) {
            report.diagnostics.push(diag);
        }
    }

    let concrete_ty = src_concrete_from_expr.unwrap_or(vt.concrete_ty);
    if matches!(concrete_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || concrete_ty.is_self_type()
    {
        return;
    }

    if concrete_ty.is_dyn_trait() {
        let same_dyn = dyn_base == concrete_ty
            || concrete_ty
                .dyn_trait_idx()
                .and_then(|i| table.cold.pools().dyn_traits.get(i as usize))
                .is_some_and(|src_spec| {
                    src_spec.trait_name == target_trait_name
                        && dyn_spec.as_ref().is_none_or(|dst| {
                            dst.auto_bounds
                                .iter()
                                .all(|ab| src_spec.auto_bounds.contains(ab))
                        })
                });
        if !same_dyn {
            report.push_simple(
                "E0308",
                format!(
                    "Cannot coerce trait object `{}` to `{}`",
                    describe_type(table, concrete_ty),
                    target_desc
                ),
                span,
            );
        }
        return;
    }

    let (trait_args, assoc_bindings, auto_bounds) = match &dyn_spec {
        Some(spec) => (
            spec.trait_args.clone(),
            spec.assoc_bindings.clone(),
            spec.auto_bounds.as_slice(),
        ),
        None => (Vec::new(), Vec::new(), &[][..]),
    };

    let primary_bound = TraitBoundSpec {
        trait_name: target_trait_name,
        type_args: trait_args,
        assoc_bindings,
        higher_ranked_lifetimes: Vec::new(),
        is_negative: false,
        is_maybe: false,
        span,
    };

    verify_dyn_coerce_bounds(table, concrete_ty, &primary_bound, auto_bounds, span, report);
}

/// Validates `ExprView::DynCall { dyn_call_idx, receiver, list_start, arg_count }`:
/// - receiver is a `dyn Trait` fat pointer matching `DynCallMeta::dyn_ty` (`E0308` / `E0599`)
/// - method exists on the trait (`E0599`) and is object-safe / dispatchable (`E0038`)
/// - mutability matches (`&dyn Trait` calling `&mut self` emits `E0596`)
/// - argument count (`E0401`) and argument types (`E0308`) match
pub(in crate::sema) fn check_dyn_call(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    dyn_call_idx: u32,
    receiver: ExprId,
    args: &[ExprId],
    span: Span,
    report: &mut SemaReport,
) {
    let Some(dc) = table.cold.pools().dyn_calls.get(dyn_call_idx as usize).cloned() else {
        return;
    };

    let meta_dyn_base = unwrap_dyn_base(dc.dyn_ty);
    let mut recv_is_mut = true;
    let mut recv_dyn_base = meta_dyn_base;

    if let Some(recv_ty) = effective_dyn_expr_ty(table, env, receiver) {
        if recv_ty != TypeId::NEVER {
            let Some(src_ptr) = classify_fat_ptr_source(table, recv_ty) else {
                report.push_simple(
                    "E0308",
                    format!(
                        "Cannot invoke trait object method `{}` on non-pointer type `{}`",
                        table.symbols.resolve(dc.method_name),
                        describe_type(table, recv_ty)
                    ),
                    span,
                );
                return;
            };
            if src_ptr.is_raw() && !env.is_in_unsafe() {
                report.push_simple(
                    "E0133",
                    format!(
                        "E0133: dereference of raw pointer `{}` in dynamic dispatch is unsafe and requires unsafe function or block",
                        describe_type(table, recv_ty)
                    ),
                    span,
                );
            }
            recv_is_mut = if src_ptr.is_boxed() {
                match table.pod.expr_node(receiver).map(|(v, _)| v) {
                    Some(ExprView::Var(sym)) => env.is_var_mutable(sym),
                    _ => true,
                }
            } else {
                src_ptr.is_mut()
            };
            let inner = src_ptr.inner();
            if !matches!(inner, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                if !inner.is_dyn_trait() {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Expected trait object `dyn {}`, found `{}`",
                            table.symbols.resolve(dc.trait_name),
                            describe_type(table, inner)
                        ),
                        span,
                    );
                    return;
                }
                recv_dyn_base = inner;
                if meta_dyn_base.is_dyn_trait() {
                    let meta_tr = meta_dyn_base
                        .dyn_trait_idx()
                        .and_then(|i| table.cold.pools().dyn_traits.get(i as usize))
                        .map(|s| s.trait_name)
                        .unwrap_or(dc.trait_name);
                    let recv_tr = inner
                        .dyn_trait_idx()
                        .and_then(|i| table.cold.pools().dyn_traits.get(i as usize))
                        .map(|s| s.trait_name);
                    if let Some(rtr) = recv_tr {
                        if rtr != meta_tr
                            && strip_trait_path(table.symbols.resolve(rtr))
                                != strip_trait_path(table.symbols.resolve(meta_tr))
                        {
                            report.push_simple(
                                "E0308",
                                format!(
                                    "Mismatched trait object receiver: expected `dyn {}`, found `{}`",
                                    table.symbols.resolve(meta_tr),
                                    describe_type(table, inner)
                                ),
                                span,
                            );
                        }
                    }
                }
            }
        }
    }

    let dyn_spec = recv_dyn_base
        .dyn_trait_idx()
        .or_else(|| meta_dyn_base.dyn_trait_idx())
        .and_then(|i| table.cold.pools().dyn_traits.get(i as usize))
        .cloned();
    let assoc_bindings: &[AssocBindingSpec] = dyn_spec
        .as_ref()
        .map(|s| s.assoc_bindings.as_slice())
        .unwrap_or(&[]);

    let trait_name = dyn_spec.as_ref().map(|s| s.trait_name).unwrap_or(dc.trait_name);
    let tname_str = table.symbols.resolve(trait_name);
    let mname_str = table.symbols.resolve(dc.method_name);
    let m_short = strip_trait_path(mname_str);

    let mut req_borrow = dc.receiver_borrow;
    let mut expected_params: Vec<TypeId> = dc.param_types.clone();

    if let Some(tdef) = table.cold.find_trait_ext(TraitExtKey::Name(trait_name)) {
        let Some(sig) = tdef.methods.iter().find(|m| {
            m.name == dc.method_name
                || strip_trait_path(table.symbols.resolve(m.name)) == m_short
        }) else {
            report.push_simple(
                "E0599",
                format!(
                    "No method named `{}` found for trait object `dyn {}` in the current scope",
                    m_short, tname_str
                ),
                span,
            );
            return;
        };

        if method_has_self_sized_bound(table, sig) || dyn_spec.is_none() {
            if let Some(diag) = check_dyn_method_dispatchable(
                table,
                trait_name,
                dc.method_name,
                assoc_bindings,
                span,
            ) {
                report.diagnostics.push(diag);
            }
        }

        if sig.is_unsafe && !env.is_in_unsafe() {
            report.push_simple(
                "E0133",
                format!(
                    "E0133: call to unsafe trait method `{}::{}` is unsafe and requires unsafe function or block",
                    tname_str, m_short
                ),
                span,
            );
        }

        if let Some(rb) = sig.receiver_borrow {
            req_borrow = rb;
        }

        let skip = usize::from(
            sig.param_names
                .first()
                .is_some_and(|&s| table.symbols.resolve(s) == "self"),
        );
        let sig_explicit: Vec<TypeId> = sig
            .param_types
            .iter()
            .skip(skip)
            .map(|&ty| resolve_dyn_assoc_ty(table, ty, assoc_bindings))
            .collect();
        if expected_params.is_empty() && !sig_explicit.is_empty() {
            expected_params = sig_explicit;
        }
    } else if let Some(tdef) = table.traits.iter().find(|t| t.name == trait_name) {
        if !tdef.required_methods.is_empty()
            && !tdef.required_methods.iter().any(|&m| {
                m == dc.method_name
                    || strip_trait_path(table.symbols.resolve(m)) == m_short
            })
        {
            report.push_simple(
                "E0599",
                format!(
                    "No method named `{}` found for trait object `dyn {}` in the current scope",
                    m_short, tname_str
                ),
                span,
            );
            return;
        }
    }

    if req_borrow == BorrowKind::Mutable && !recv_is_mut {
        report.push_simple(
            "E0596",
            format!(
                "Cannot borrow data in a `&` reference as mutable: cannot call `&mut self` method `{}` on `&dyn {}`",
                m_short, tname_str
            ),
            span,
        );
    }

    if args.len() != expected_params.len() {
        report.push_simple(
            "E0401",
            format!(
                "Method `{}::{}` expects {} argument(s), but {} were supplied",
                tname_str,
                m_short,
                expected_params.len(),
                args.len()
            ),
            span,
        );
    }

    for (&exp_ty, &arg_eid) in expected_params.iter().zip(args.iter()) {
        let resolved_exp = resolve_dyn_assoc_ty(table, exp_ty, assoc_bindings);
        check_value_against_expected(
            table,
            env,
            resolved_exp,
            arg_eid,
            span,
            "trait object method call",
            report,
        );
    }
}

/// Validates assigning or passing a value to an expected `dyn Trait` fat pointer type.
pub(in crate::sema) fn check_dyn_fat_ptr_assign(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expected: TypeId,
    value: ExprId,
    span: Span,
    context: &str,
    report: &mut SemaReport,
) {
    let exp_box_dyn = super::super::trait_sys::unwrap_box_dyn_trait(table, expected);
    if (!expected.is_dyn_fat_ptr() && exp_box_dyn.is_none()) || value == ExprId::NONE {
        return;
    }
    // `DynCoerce` runs its own full validation, but we also verify its output fat pointer matches `expected`.
    let eff_val_expr = if exp_box_dyn.is_some() {
        match table.pod.expr_node(value).map(|(v, _)| v) {
            Some(ExprView::DynCoerce { expr: inner, .. }) => inner,
            _ => value,
        }
    } else {
        value
    };
    let Some(act_ty) = effective_dyn_expr_ty(table, env, eff_val_expr) else {
        return;
    };
    if matches!(act_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return;
    }
    let Some(exp_ptr) = classify_fat_ptr_source(table, expected) else {
        return;
    };
    let Some(act_ptr) = classify_fat_ptr_source(table, act_ty) else {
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
    };

    if exp_ptr.is_boxed() != act_ptr.is_boxed() {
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

    if exp_ptr.is_raw() != act_ptr.is_raw() {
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

    if exp_ptr.is_mut() && !act_ptr.is_mut() {
        if exp_ptr.is_raw() {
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
        } else {
            report.push_simple(
                "E0596",
                format!(
                    "Cannot assign shared `{}` where mutable `{}` is expected in {}",
                    describe_type(table, act_ty),
                    describe_type(table, expected),
                    context
                ),
                span,
            );
        }
        return;
    }

    let exp_inner = exp_ptr.inner();
    let act_inner = act_ptr.inner();
    if exp_inner == act_inner
        || matches!(exp_inner, TypeId::UNKNOWN | TypeId::GENERIC_T)
        || matches!(act_inner, TypeId::UNKNOWN | TypeId::GENERIC_T)
    {
        return;
    }

    if exp_ptr.is_boxed() && !act_inner.is_dyn_trait() {
        let Some(dyn_spec) = exp_inner
            .dyn_trait_idx()
            .and_then(|i| table.cold.pools().dyn_traits.get(i as usize))
        else {
            return;
        };
        let primary_bound = TraitBoundSpec {
            trait_name: dyn_spec.trait_name,
            type_args: dyn_spec.trait_args.clone(),
            assoc_bindings: dyn_spec.assoc_bindings.clone(),
            higher_ranked_lifetimes: Vec::new(),
            is_negative: false,
            is_maybe: false,
            span,
        };
        if let Some(diag) = check_trait_object_safe_by_name(
            table,
            dyn_spec.trait_name,
            &dyn_spec.assoc_bindings,
            span,
        ) {
            report.diagnostics.push(diag);
        }
        verify_dyn_coerce_bounds(
            table,
            act_inner,
            &primary_bound,
            &dyn_spec.auto_bounds,
            span,
            report,
        );
        return;
    }

    if !dyn_trait_subtypes_compatible(table, exp_inner, act_inner) {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched trait object types in {}: expected `{}`, found `{}`",
                context,
                describe_type(table, expected),
                describe_type(table, act_ty)
            ),
            span,
        );
    }
}

/// Checks whether `actual` `DynTrait` satisfies all trait/assoc/auto-bound requirements of `expected`.
pub(in crate::sema) fn dyn_trait_subtypes_compatible(
    table: &AstTable,
    expected: TypeId,
    actual: TypeId,
) -> bool {
    if expected == actual {
        return true;
    }
    let (Some(ei), Some(ai)) = (expected.dyn_trait_idx(), actual.dyn_trait_idx()) else {
        return false;
    };
    let Some(exp_spec) = table.cold.pools().dyn_traits.get(ei as usize) else {
        return false;
    };
    let Some(act_spec) = table.cold.pools().dyn_traits.get(ai as usize) else {
        return false;
    };
    let same_trait = exp_spec.trait_name == act_spec.trait_name
        || strip_trait_path(table.symbols.resolve(exp_spec.trait_name))
            == strip_trait_path(table.symbols.resolve(act_spec.trait_name));
    if !same_trait || exp_spec.trait_args != act_spec.trait_args {
        return false;
    }
    let assoc_ok = exp_spec.assoc_bindings.iter().all(|eb| {
        act_spec
            .assoc_bindings
            .iter()
            .any(|ab| ab.name == eb.name && ab.ty == eb.ty)
    });
    if !assoc_ok {
        return false;
    }
    exp_spec.auto_bounds.iter().all(|&eab| {
        let e_canon = strip_trait_path(table.symbols.resolve(eab));
        act_spec.auto_bounds.iter().any(|&aab| {
            aab == eab || strip_trait_path(table.symbols.resolve(aab)) == e_canon
        })
    })
}

fn resolve_dyn_assoc_ty(
    table: &AstTable,
    ty: TypeId,
    assoc_bindings: &[AssocBindingSpec],
) -> TypeId {
    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        if ap.self_ty.is_self_type() {
            let aname = table.symbols.resolve(ap.assoc_name);
            if let Some(ab) = assoc_bindings.iter().find(|b| {
                b.name == ap.assoc_name || table.symbols.resolve(b.name) == aname
            }) {
                return ab.ty;
            }
        }
        if let Some(resolved) = ap.resolved_ty {
            return resolved;
        }
    }
    ty
}

/// Resolves the `Box<dyn Trait>` struct `TypeId` matching `dyn_base`, if registered.
pub(super) fn find_box_dyn_struct_ty(table: &AstTable, dyn_base: TypeId) -> Option<TypeId> {
    table
        .structs
        .iter()
        .position(|sd| {
            let sn = table.symbols.resolve(sd.name);
            let short = sn.rsplit("::").next().unwrap_or(sn);
            (short == "Box" || short.starts_with("Box__") || short.starts_with("Box<"))
                && sd
                    .fields
                    .iter()
                    .any(|f| f.ty.strip_one_raw_ptr().is_some_and(|(p, _)| p == dyn_base))
        })
        .map(|i| TypeId::struct_type(i as u32))
}

/// Resolves the `Output` return type of a `Fn` / `FnMut` / `FnOnce` trait object or `impl Trait`.
pub(super) fn infer_dyn_or_impl_callable_ret(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    let stripped = ty.strip_one_ref();
    let eff = super::super::trait_sys::unwrap_box_dyn_trait(table, stripped).unwrap_or(stripped);
    if let Some(didx) = eff.dyn_trait_idx() {
        let spec = table.cold.pools().dyn_traits.get(didx as usize)?;
        let canon = strip_trait_path(table.symbols.resolve(spec.trait_name));
        if matches!(canon, "Fn" | "FnMut" | "FnOnce") {
            return Some(
                spec.assoc_bindings
                    .iter()
                    .find(|ab| table.symbols.resolve(ab.name) == "Output")
                    .map(|ab| ab.ty)
                    .unwrap_or(TypeId::UNIT),
            );
        }
    }
    if let Some(it) = table.cold.find_impl_trait_by_type(eff) {
        if let Some(resolved) = it.resolved_ty {
            if let Some(cidx) = resolved.closure_idx() {
                return table.cold.closure_meta(cidx).map(|m| m.return_ty);
            }
        }
        for b in &it.bounds {
            let canon = strip_trait_path(table.symbols.resolve(b.trait_name));
            if matches!(canon, "Fn" | "FnMut" | "FnOnce") {
                return Some(
                    b.assoc_bindings
                        .iter()
                        .find(|ab| table.symbols.resolve(ab.name) == "Output")
                        .map(|ab| ab.ty)
                        .unwrap_or(TypeId::UNIT),
                );
            }
        }
    }
    None
}
