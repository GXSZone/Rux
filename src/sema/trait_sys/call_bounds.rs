//! Call-site trait-bound, projection normalization, and `dyn` coercion bound checks.

use super::super::diag::{SemaDiagnostic, SemaReport};
use super::{
    collect_normalized_impls, hrtb, projection, resolve_type_by_name_str, solver,
    substitute_bound, substitute_ty, ParamEnv,
};
use crate::core::cold_meta::{ColdEntryUpdate, GenericParamKind, TraitBoundSpec, TraitExtKey};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

/// Checks explicit generic bounds and `__mono__` monomorphized suffix bounds at a call site.
pub(in crate::sema) fn verify_callee_trait_bounds_with_tys(
    table: &AstTable,
    callee: SymbolId,
    arg_tys: &[Option<TypeId>],
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(fn_idx) = table.functions.iter().position(|f| f.name == callee) else {
        return;
    };
    if table.cold.fn_trait_bounds(fn_idx).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()) {
        verify_call_trait_bounds_with_mono_suffix(table, fn_idx, arg_tys, None, sp, report);
    }
    let cname = table.symbols.resolve(callee);
    if let Some((orig_name, mono_suffix)) = cname.split_once("__mono__") {
        if let Some(orig_idx) = table
            .functions
            .iter()
            .enumerate()
            .position(|(i, f)| {
                table.symbols.resolve(f.name) == orig_name
                    && table
                        .cold
                        .fn_trait_bounds(i)
                        .is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty())
            })
        {
            if orig_idx != fn_idx
                && !table
                    .cold
                    .fn_trait_bounds(fn_idx)
                    .is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty())
            {
                verify_call_trait_bounds_with_mono_suffix(
                    table,
                    orig_idx,
                    arg_tys,
                    Some(mono_suffix),
                    sp,
                    report,
                );
            }
        }
    }
}

/// Validates trait bounds at a function call site (`E0277` / `E0275`).
pub fn verify_call_trait_bounds(
    table: &AstTable,
    fn_idx: usize,
    arg_tys: &[Option<TypeId>],
    call_span: Span,
    report: &mut SemaReport,
) {
    verify_call_trait_bounds_with_mono_suffix(table, fn_idx, arg_tys, None, call_span, report);
}

/// Validates trait bounds at a function call site (`E0277` / `E0275`),
/// optionally falling back to `mono_suffix` (e.g. `MyStruct` from `foo__mono__MyStruct`)
/// when a generic parameter does not appear in the function's parameter types.
pub fn verify_call_trait_bounds_with_mono_suffix(
    table: &AstTable,
    fn_idx: usize,
    arg_tys: &[Option<TypeId>],
    mono_suffix: Option<&str>,
    call_span: Span,
    report: &mut SemaReport,
) {
    let Some(meta) = table.cold.fn_trait_bounds(fn_idx) else {
        return;
    };
    let Some(func) = table.functions.get(fn_idx) else {
        return;
    };
    if meta.generic_params.is_empty() && meta.where_clauses.is_empty() {
        return;
    }

    let mut type_map: HashMap<TypeId, TypeId> = HashMap::new();
    for (idx, &(_, param_ty)) in func.params.iter().enumerate() {
        if let Some(Some(actual_ty)) = arg_tys.get(idx) {
            if !matches!(*actual_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                match_generic_pattern(param_ty, *actual_ty, &mut type_map);
            }
        }
    }
    if !type_map.contains_key(&TypeId::GENERIC_T) {
        if let Some(suffix) = mono_suffix {
            let hint_ty = resolve_type_by_name_str(table, suffix);
            if !matches!(hint_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                type_map.insert(TypeId::GENERIC_T, hint_ty);
            }
        }
    }

    // Also inspect `where` clauses directly when `target_ty` is already concrete or bound to `GENERIC_T`.
    let impls = collect_normalized_impls(table);
    let mut solver = solver::TraitSolver::new(table, &impls);
    let env = ParamEnv::empty();

    hrtb::verify_call_hrtb_bounds(
        table,
        &impls,
        &mut solver,
        meta,
        &type_map,
        call_span,
        &mut report.diagnostics,
    );

    for (gp_idx, gp) in meta.generic_params.iter().enumerate() {
        if gp.kind != GenericParamKind::Type {
            continue;
        }
        let concrete_opt = if gp_idx == 0 {
            type_map.get(&TypeId::GENERIC_T).copied()
        } else {
            None
        };
        if let Some(concrete) = concrete_opt {
            for bound in &gp.bounds {
                let sb = substitute_bound(table, bound, &type_map, None);
                let norm = projection::normalize_type_with_solver(&mut solver, &env, concrete);
                if let Some(diag) = solver.require_bound(&env, norm, &sb, call_span) {
                    report.diagnostics.push(diag);
                }
            }
        }
    }

    for wp in &meta.where_clauses {
        let subst_target = substitute_ty(table, wp.target_ty, &type_map, None);
        if matches!(subst_target, TypeId::UNKNOWN | TypeId::GENERIC_T) || subst_target.is_self_type() {
            continue;
        }
        let norm = projection::normalize_type_with_solver(&mut solver, &env, subst_target);
        for bound in &wp.bounds {
            let sb = substitute_bound(table, bound, &type_map, None);
            if let Some(diag) = solver.require_bound(&env, norm, &sb, call_span) {
                report.diagnostics.push(diag);
            }
        }
    }
}

fn match_generic_pattern(
    pattern: TypeId,
    actual: TypeId,
    map: &mut HashMap<TypeId, TypeId>,
) {
    if pattern == TypeId::GENERIC_T {
        map.entry(TypeId::GENERIC_T).or_insert(actual);
        return;
    }
    if pattern.is_explicit_ref() && actual.is_explicit_ref() {
        match_generic_pattern(pattern.strip_one_ref(), actual.strip_one_ref(), map);
        return;
    }
    if let (Some(pi), Some(ai)) = (pattern.pin_inner_ty(), actual.pin_inner_ty()) {
        match_generic_pattern(pi, ai, map);
        return;
    }
    match (pattern.classify(), actual.classify()) {
        (TypeKind::Vec(pe), TypeKind::Vec(ae)) => match_generic_pattern(pe, ae, map),
        (TypeKind::Array(pe, _), TypeKind::Array(ae, _)) => match_generic_pattern(pe, ae, map),
        (TypeKind::Map(pk, pv), TypeKind::Map(ak, av)) => {
            match_generic_pattern(pk, ak, map);
            match_generic_pattern(pv, av, map);
        }
        (TypeKind::RawPtr { inner: pi, .. }, TypeKind::RawPtr { inner: ai, .. }) => {
            match_generic_pattern(pi, ai, map);
        }
        _ => {}
    }
}

/// Normalizes all interned associated type projections in `table.cold` and records resolved types
/// via `AstColdMeta::set_assoc_proj_resolved`.
pub fn normalize_and_record_projections(table: &mut AstTable) -> Vec<SemaDiagnostic> {
    let mut diags = Vec::new();
    if table.cold.find_assoc_proj_by_type(TypeId::assoc_proj(0)).is_none() {
        return diags;
    }
    let resolved_pairs: Vec<(u32, Result<TypeId, SemaDiagnostic>)> = {
        let impls = collect_normalized_impls(table);
        let mut solver = solver::TraitSolver::new(table, &impls);
        let env = ParamEnv::empty();
        let mut pairs = Vec::new();
        let mut idx = 0u32;
        while let Some(ap) = table.cold.find_assoc_proj_by_type(TypeId::assoc_proj(idx)) {
            let cur_idx = idx;
            idx += 1;
            if ap.resolved_ty.is_some()
                || ap.self_ty == TypeId::UNKNOWN
                || ap.self_ty == TypeId::GENERIC_T
                || ap.self_ty.is_self_type()
            {
                continue;
            }
            let res = projection::resolve_assoc_proj_meta(&mut solver, &env, ap);
            pairs.push((cur_idx, res));
        }
        pairs
    };

    for (idx, res) in resolved_pairs {
        match res {
            Ok(resolved_ty) => {
                let _ = table.cold.update_entry(ColdEntryUpdate::AssocProjResolved { proj_idx: idx, resolved_ty: resolved_ty });
            }
            Err(diag) => {
                diags.push(diag);
            }
        }
    }
    diags
}

/// Verifies that `concrete_ty` satisfies `primary_bound`, its supertraits, and all `auto_bounds` (`E0277`/`E0275`).
pub(in crate::sema) fn verify_dyn_coerce_bounds(
    table: &AstTable,
    concrete_ty: TypeId,
    primary_bound: &TraitBoundSpec,
    auto_bounds: &[SymbolId],
    span: Span,
    report: &mut SemaReport,
) {
    let impls = collect_normalized_impls(table);
    let mut solver = solver::TraitSolver::new(table, &impls);
    let env = ParamEnv::empty();
    let norm = projection::normalize_type_with_solver(&mut solver, &env, concrete_ty);
    if let Some(diag) = solver.require_bound(&env, norm, primary_bound, span) {
        report.diagnostics.push(diag);
    }
    if let Some(tdef) = table.cold.find_trait_ext(TraitExtKey::Name(primary_bound.trait_name)) {
        for sup in &tdef.super_traits {
            if sup.is_negative || sup.is_maybe {
                continue;
            }
            if let Some(diag) = solver.require_bound(&env, norm, sup, span) {
                report.diagnostics.push(diag);
            }
        }
    }
    for &ab_sym in auto_bounds {
        let ab_bound = TraitBoundSpec {
            trait_name: ab_sym,
            type_args: Vec::new(),
            assoc_bindings: Vec::new(),
            higher_ranked_lifetimes: Vec::new(),
            is_negative: false,
            is_maybe: false,
            span,
        };
        if let Some(diag) = solver.require_bound(&env, norm, &ab_bound, span) {
            report.diagnostics.push(diag);
        }
    }
}
