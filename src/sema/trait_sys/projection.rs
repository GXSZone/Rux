//! Associated type projection normalization (`<ConcreteTy as Trait>::Item` / `Self::Item`).
//!
//! Resolves associated type projections via `AstColdMeta` (`TraitImplExt::assoc_types`,
//! `TraitDefExt::assoc_types` default types, and `TraitBoundSpec::assoc_bindings`), verifies
//! candidate impl predicates, and prevents cyclic projection loops (`E0275`).

use super::super::diagnostic::SemaDiagnostic;
use super::coherence::TypeUnifier;
use super::gat::{
    build_gat_type_subst, validate_gat_arity, validate_gat_projection_bounds,
};
pub(super) use super::gat::{ProjSolveOutcome, ProjectionSolverEnv};
use super::{
    collect_normalized_impls, format_ty, substitute_bound, substitute_ty, NormalizedImpl, ParamEnv,
    MAX_RECURSION_DEPTH,
};
use crate::core::cold_meta::{AssocBindingSpec, AssocProjMeta, GenericParamKind, TraitBoundSpec};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

/// Normalizes `ty` under `env` against all trait impls in `table`.
pub fn normalize_type(table: &AstTable, env: &ParamEnv, ty: TypeId) -> TypeId {
    struct NoBoundEnv<'a> {
        table: &'a AstTable,
        impls: Vec<NormalizedImpl<'a>>,
    }
    impl<'a> ProjectionSolverEnv<'a> for NoBoundEnv<'a> {
        fn ast_table(&self) -> &'a AstTable {
            self.table
        }
        fn normalized_impls(&self) -> &[NormalizedImpl<'a>] {
            &self.impls
        }
        fn solve_proj_bound(
            &mut self,
            _env: &ParamEnv,
            _target_ty: TypeId,
            _bound: &TraitBoundSpec,
            _depth: usize,
        ) -> ProjSolveOutcome {
            ProjSolveOutcome::Proven
        }
        fn solve_proj_trait(
            &mut self,
            _env: &ParamEnv,
            target_ty: TypeId,
            trait_name: SymbolId,
            _trait_args: &[TypeId],
            _assoc_bindings: &[AssocBindingSpec],
            _depth: usize,
        ) -> ProjSolveOutcome {
            if self
                .impls
                .iter()
                .any(|i| !i.is_negative && i.trait_name == trait_name && i.target_ty == target_ty)
            {
                ProjSolveOutcome::Proven
            } else {
                ProjSolveOutcome::Failed(String::new())
            }
        }
    }
    let impls = collect_normalized_impls(table);
    let mut proxy = NoBoundEnv { table, impls };
    normalize_type_with_solver(&mut proxy, env, ty)
}

/// Normalizes `ty` through associated type projections, falling back to `ty` if irreducible.
pub(super) fn normalize_type_with_solver<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    ty: TypeId,
) -> TypeId {
    normalize_ty_depth(solver, env, ty, 0).unwrap_or(ty)
}

/// Normalizes `ty` and returns an error diagnostic if a concrete projection fails or overflows.
pub(super) fn try_normalize_type<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    ty: TypeId,
) -> Result<TypeId, SemaDiagnostic> {
    normalize_ty_depth(solver, env, ty, 0)
}

/// Resolves an `AssocProjMeta` descriptor to its normalized concrete or constrained type.
pub(super) fn resolve_assoc_proj_meta<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    ap: &AssocProjMeta,
) -> Result<TypeId, SemaDiagnostic> {
    if let Some(resolved) = ap.resolved_ty {
        return normalize_ty_depth(solver, env, resolved, 1);
    }
    normalize_assoc_proj_parts(
        solver,
        env,
        ap.self_ty,
        ap.trait_name,
        &ap.trait_args,
        ap.assoc_name,
        &ap.gat_args,
        ap.span,
        0,
    )
}

pub(super) fn normalize_ty_depth<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    ty: TypeId,
    depth: usize,
) -> Result<TypeId, SemaDiagnostic> {
    if depth >= MAX_RECURSION_DEPTH {
        return Err(projection_overflow_diag(solver.ast_table(), ty, Span::default()));
    }

    if let Some(ap) = solver.ast_table().cold.find_assoc_proj_by_type(ty).cloned() {
        if let Some(resolved) = ap.resolved_ty {
            return normalize_ty_depth(solver, env, resolved, depth + 1);
        }
        return normalize_assoc_proj_parts(
            solver,
            env,
            ap.self_ty,
            ap.trait_name,
            &ap.trait_args,
            ap.assoc_name,
            &ap.gat_args,
            ap.span,
            depth + 1,
        );
    }

    if let Some(pin_inner) = ty.pin_inner_ty() {
        let ni = normalize_ty_depth(solver, env, pin_inner, depth + 1)?;
        return Ok(if ni != pin_inner {
            TypeId::pin_ty(ni)
        } else {
            ty
        });
    }

    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            let norm_inner = normalize_ty_depth(solver, env, inner, depth + 1)?;
            if norm_inner != inner {
                return Ok(TypeId::ref_of_elem(norm_inner, bk));
            }
        }
        return Ok(ty);
    }

    match ty.classify() {
        TypeKind::RawPtr { inner, mutable } => {
            let ni = normalize_ty_depth(solver, env, inner, depth + 1)?;
            Ok(if ni != inner {
                TypeId::raw_ptr_of(ni, mutable)
            } else {
                ty
            })
        }
        TypeKind::Vec(elem) => {
            let ne = normalize_ty_depth(solver, env, elem, depth + 1)?;
            Ok(if ne != elem { TypeId::vec_of(ne) } else { ty })
        }
        TypeKind::Map(k, v) => {
            let nk = normalize_ty_depth(solver, env, k, depth + 1)?;
            let nv = normalize_ty_depth(solver, env, v, depth + 1)?;
            Ok(if nk != k || nv != v {
                TypeId::map_of(nk, nv)
            } else {
                ty
            })
        }
        TypeKind::Array(elem, len) => {
            let ne = normalize_ty_depth(solver, env, elem, depth + 1)?;
            Ok(if ne != elem {
                TypeId::array_of(ne, len as u32)
            } else {
                ty
            })
        }
        _ => Ok(ty),
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize_assoc_proj_parts<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    self_ty: TypeId,
    trait_name: Option<SymbolId>,
    trait_args: &[TypeId],
    assoc_name: SymbolId,
    gat_args: &[TypeId],
    span: Span,
    depth: usize,
) -> Result<TypeId, SemaDiagnostic> {
    if depth >= MAX_RECURSION_DEPTH {
        let label = format_proj(solver.ast_table(), self_ty, trait_name, assoc_name);
        return Err(SemaDiagnostic {
            code: "E0275",
            message: format!(
                "Overflow evaluating associated type projection `{}` (recursion limit {})",
                label, MAX_RECURSION_DEPTH
            ),
            span,
            labels: Vec::new(),
            help: Some("break the cyclic associated type projection or bound".to_string()),
            fix: None,
        });
    }

    let norm_self = normalize_ty_depth(solver, env, self_ty, depth + 1)?;
    let mut norm_args = Vec::with_capacity(trait_args.len());
    for &a in trait_args {
        norm_args.push(normalize_ty_depth(solver, env, a, depth + 1)?);
    }

    // 0b. Built-in `<FutureStateMachine as Future>::Output` and `<impl Future as Future>::Output`.
    if solver.ast_table().symbols.resolve(assoc_name) == "Output"
        && trait_name.is_none_or(|tn| {
            super::strip_trait_path(solver.ast_table().symbols.resolve(tn)) == "Future"
        })
    {
        if let Some(out_ty) = resolve_builtin_future_output_ty(solver.ast_table(), norm_self) {
            return normalize_ty_depth(solver, env, out_ty, depth + 1);
        }
    }

    // 1. Check ambient `ParamEnv` associated type equality bindings (`T: Trait<Item = U>`).
    for bound in env.assumed_bounds_for(solver.ast_table(), norm_self) {
        if let Some(tn) = trait_name {
            if bound.trait_name != tn {
                continue;
            }
        }
        if let Some(ab) = bound
            .assoc_bindings
            .iter()
            .find(|ab| ab.name == assoc_name)
        {
            return normalize_ty_depth(solver, env, ab.ty, depth + 1);
        }
    }

    // Generic / Self parameters without concrete impl stay symbolic if no binding was given.
    if env.is_generic_param(solver.ast_table(), norm_self)
        || norm_self == TypeId::UNKNOWN
        || norm_self.is_self_type()
    {
        return Ok(keep_original_proj_or_unknown(
            solver, norm_self, trait_name, assoc_name, gat_args,
        ));
    }

    let mut norm_gat_args = Vec::with_capacity(gat_args.len());
    for &ga in gat_args {
        norm_gat_args.push(normalize_ty_depth(solver, env, ga, depth + 1)?);
    }

    // 2. Search matching concrete or generic trait impls in `AstColdMeta`.
    let impl_count = solver.normalized_impls().len();
    for idx in 0..impl_count {
        let imp = solver.normalized_impls()[idx].clone();
        if imp.is_negative {
            continue;
        }
        if let Some(tn) = trait_name {
            if imp.trait_name != tn {
                continue;
            }
        } else if !impl_declares_assoc(solver, &imp, assoc_name) {
            continue;
        }

        let Some(subst) = unify_impl_target(solver, &imp, norm_self, &norm_args) else {
            continue;
        };

        // Check `imp`'s own bounds & where clauses before accepting its associated type.
        match check_impl_obligations(solver, env, &imp, &subst, norm_self, depth + 1) {
            ProjSolveOutcome::Proven => {}
            ProjSolveOutcome::RecursionLimit => {
                let label = format_proj(solver.ast_table(), norm_self, trait_name, assoc_name);
                return Err(SemaDiagnostic {
                    code: "E0275",
                    message: format!(
                        "Overflow evaluating associated type projection `{}` (recursion limit {})",
                        label, MAX_RECURSION_DEPTH
                    ),
                    span,
                    labels: Vec::new(),
                    help: Some("break the cyclic trait obligation".to_string()),
                    fix: None,
                });
            }
            ProjSolveOutcome::Failed(_) => continue,
        }

        let trait_def_opt = solver.ast_table().cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(imp.trait_name));
        let trait_assoc_opt = trait_def_opt
            .and_then(|tdef| tdef.assoc_types.iter().find(|a| a.name == assoc_name));
        let impl_assoc_opt = imp.assoc_types.iter().find(|a| a.name == assoc_name);

        if let Some(arity_spec) = trait_assoc_opt.or(impl_assoc_opt) {
            let owner_desc = solver.ast_table().symbols.resolve(imp.trait_name);
            if let Some(diag) = validate_gat_arity(
                solver.ast_table(),
                arity_spec,
                &norm_gat_args,
                span,
                owner_desc,
            ) {
                return Err(diag);
            }
        }

        let assigned_opt = impl_assoc_opt
            .and_then(|a| a.assigned_ty)
            .or_else(|| trait_assoc_opt.and_then(|a| a.default_ty));

        let full_subst = build_gat_type_subst(
            trait_assoc_opt.or(impl_assoc_opt),
            &norm_gat_args,
            &subst,
        );

        validate_gat_projection_bounds(
            solver,
            env,
            trait_def_opt,
            trait_assoc_opt,
            impl_assoc_opt,
            norm_self,
            &full_subst,
            span,
        )?;

        if let Some(raw_rhs) = assigned_opt {
            let instantiated =
                substitute_ty(solver.ast_table(), raw_rhs, &full_subst, Some(norm_self));
            return normalize_ty_depth(solver, env, instantiated, depth + 1);
        }
    }

    // 3. Fallback: trait default associated type on `TraitDefExt` if a matching impl exists without overriding it.
    if let Some(tn) = trait_name {
        if let Some(tdef) = solver.ast_table().cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(tn)) {
            if let Some(trait_assoc) = tdef.assoc_types.iter().find(|a| a.name == assoc_name) {
                let owner_desc = solver.ast_table().symbols.resolve(tn);
                if let Some(diag) = validate_gat_arity(
                    solver.ast_table(),
                    trait_assoc,
                    &norm_gat_args,
                    span,
                    owner_desc,
                ) {
                    return Err(diag);
                }
                if let Some(default_ty) = trait_assoc.default_ty {
                    // Verify the receiver actually implements `tn`.
                    match solver.solve_proj_trait(env, norm_self, tn, &norm_args, &[], depth + 1) {
                        ProjSolveOutcome::Proven => {
                            let full_subst = build_gat_type_subst(
                                Some(trait_assoc),
                                &norm_gat_args,
                                &HashMap::new(),
                            );
                            validate_gat_projection_bounds(
                                solver,
                                env,
                                Some(tdef),
                                Some(trait_assoc),
                                None,
                                norm_self,
                                &full_subst,
                                span,
                            )?;
                            let instantiated = substitute_ty(
                                solver.ast_table(),
                                default_ty,
                                &full_subst,
                                Some(norm_self),
                            );
                            return normalize_ty_depth(solver, env, instantiated, depth + 1);
                        }
                        ProjSolveOutcome::RecursionLimit => {
                            let label = format_proj(solver.ast_table(), norm_self, trait_name, assoc_name);
                            return Err(SemaDiagnostic {
                                code: "E0275",
                                message: format!(
                                    "Overflow evaluating associated type `{}`",
                                    label
                                ),
                                span,
                                labels: Vec::new(),
                                help: None,
                                fix: None,
                            });
                        }
                        ProjSolveOutcome::Failed(_) => {}
                    }
                }
            }
        }
    }

    let proj_desc = format_proj(solver.ast_table(), norm_self, trait_name, assoc_name);
    let tr_desc = trait_name
        .map(|s| solver.ast_table().symbols.resolve(s))
        .unwrap_or("<inferred>");
    Err(SemaDiagnostic {
        code: "E0277",
        message: format!(
            "Cannot normalize associated type `{}`: `{}` does not implement `{}`",
            proj_desc,
            format_ty(solver.ast_table(), norm_self),
            tr_desc
        ),
        span,
        labels: Vec::new(),
        help: Some(format!(
            "ensure `{}` implements `{}` and defines `type {}`",
            format_ty(solver.ast_table(), norm_self),
            tr_desc,
            solver.ast_table().symbols.resolve(assoc_name)
        )),
        fix: None,
    })
}

fn keep_original_proj_or_unknown<'a>(
    solver: &dyn ProjectionSolverEnv<'a>,
    norm_self: TypeId,
    trait_name: Option<SymbolId>,
    assoc_name: SymbolId,
    gat_args: &[TypeId],
) -> TypeId {
    let mut idx = 0u32;
    while let Some(ap) = solver
        .ast_table()
        .cold
        .find_assoc_proj_by_type(TypeId::assoc_proj(idx))
    {
        if ap.self_ty == norm_self
            && ap.trait_name == trait_name
            && ap.assoc_name == assoc_name
            && ap.gat_args == gat_args
        {
            return TypeId::assoc_proj(idx);
        }
        idx += 1;
    }
    norm_self
}

fn impl_declares_assoc<'a>(
    solver: &dyn ProjectionSolverEnv<'a>,
    imp: &NormalizedImpl<'_>,
    assoc_name: SymbolId,
) -> bool {
    if imp.assoc_types.iter().any(|a| a.name == assoc_name) {
        return true;
    }
    solver
        .ast_table()
        .cold
        .find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(imp.trait_name))
        .is_some_and(|td| td.assoc_types.iter().any(|a| a.name == assoc_name))
}

fn unify_impl_target<'a>(
    solver: &dyn ProjectionSolverEnv<'a>,
    imp: &NormalizedImpl<'_>,
    concrete_self: TypeId,
    concrete_args: &[TypeId],
) -> Option<HashMap<TypeId, TypeId>> {
    if imp.trait_args.len() != concrete_args.len() {
        return None;
    }
    let has_gen = imp
        .generic_params
        .iter()
        .any(|g| g.kind == GenericParamKind::Type);
    let mut unifier = TypeUnifier::new();
    if !unifier.unify_types(
        solver.ast_table(),
        super::coherence::impl_head_target_ty(imp),
        imp.target_name,
        has_gen,
        concrete_self,
        SymbolId::NONE,
        false,
    ) {
        return None;
    }
    for (&pat_arg, &conc_arg) in imp.trait_args.iter().zip(concrete_args.iter()) {
        if !unifier.unify_types(
            solver.ast_table(),
            pat_arg,
            SymbolId::NONE,
            has_gen,
            conc_arg,
            SymbolId::NONE,
            false,
        ) {
            return None;
        }
    }
    Some(unifier.resolve_left_subst(solver.ast_table(), imp.generic_params))
}

fn check_impl_obligations<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    imp: &NormalizedImpl<'a>,
    subst: &HashMap<TypeId, TypeId>,
    self_ty: TypeId,
    depth: usize,
) -> ProjSolveOutcome {
    for (idx, gp) in imp.generic_params.iter().enumerate() {
        if gp.kind != GenericParamKind::Type {
            continue;
        }
        let target_ty = if idx == 0 {
            subst.get(&TypeId::GENERIC_T).copied().unwrap_or(TypeId::GENERIC_T)
        } else {
            TypeId::GENERIC_T
        };
        for bound in &gp.bounds {
            let sb = substitute_bound(solver.ast_table(), bound, subst, Some(self_ty));
            let r = solver.solve_proj_bound(env, target_ty, &sb, depth);
            if r != ProjSolveOutcome::Proven {
                return r;
            }
        }
    }
    for wp in imp.where_clauses {
        let target = substitute_ty(solver.ast_table(), wp.target_ty, subst, Some(self_ty));
        for bound in &wp.bounds {
            let sb = substitute_bound(solver.ast_table(), bound, subst, Some(self_ty));
            let r = solver.solve_proj_bound(env, target, &sb, depth);
            if r != ProjSolveOutcome::Proven {
                return r;
            }
        }
    }
    ProjSolveOutcome::Proven
}

fn projection_overflow_diag(table: &crate::core::pod_ast::AstTable, ty: TypeId, span: Span) -> SemaDiagnostic {
    SemaDiagnostic {
        code: "E0275",
        message: format!(
            "Overflow evaluating requirement involving `{}` (recursion limit {})",
            format_ty(table, ty),
            MAX_RECURSION_DEPTH
        ),
        span,
        labels: Vec::new(),
        help: Some("consider breaking the cyclic associated type reference".to_string()),
        fix: None,
    }
}

fn format_proj(
    table: &crate::core::pod_ast::AstTable,
    self_ty: TypeId,
    trait_name: Option<SymbolId>,
    assoc_name: SymbolId,
) -> String {
    let base = format_ty(table, self_ty);
    let assoc = table.symbols.resolve(assoc_name);
    if let Some(tn) = trait_name {
        format!("<{} as {}>::{}", base, table.symbols.resolve(tn), assoc)
    } else {
        format!("{}::{}", base, assoc)
    }
}

/// Resolves the `Output` type for built-in `FutureStateMachine`, `impl Future<Output = T>`,
/// and `dyn Future<Output = T>` types when present.
pub(in crate::sema) fn resolve_builtin_future_output_ty(
    table: &AstTable,
    ty: TypeId,
) -> Option<TypeId> {
    if let Some(m_idx) = ty.future_sm_idx() {
        return table
            .cold
            .pools()
            .async_machines
            .get(m_idx as usize)
            .map(|m| m.output_ty);
    }
    if let Some(it) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = it.resolved_ty {
            return resolve_builtin_future_output_ty(table, resolved);
        }
        for b in &it.bounds {
            if !b.is_negative
                && !b.is_maybe
                && super::strip_trait_path(table.symbols.resolve(b.trait_name)) == "Future"
            {
                if let Some(ab) = b
                    .assoc_bindings
                    .iter()
                    .find(|ab| table.symbols.resolve(ab.name) == "Output")
                {
                    return Some(ab.ty);
                }
            }
        }
    }
    if let Some(didx) = ty.dyn_trait_idx() {
        if let Some(spec) = table.cold.pools().dyn_traits.get(didx as usize) {
            if super::strip_trait_path(table.symbols.resolve(spec.trait_name)) == "Future" {
                if let Some(ab) = spec
                    .assoc_bindings
                    .iter()
                    .find(|ab| table.symbols.resolve(ab.name) == "Output")
                {
                    return Some(ab.ty);
                }
            }
        }
    }
    None
}
