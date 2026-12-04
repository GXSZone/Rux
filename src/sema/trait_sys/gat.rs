//! Generic Associated Types (GAT) arity checking (`E0107`), `where Self: 'a` and
//! generic bound verification (`E0277`), and positional GAT parameter substitution.

use super::super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use super::{format_ty, strip_trait_path, substitute_bound, substitute_ty, NormalizedImpl, ParamEnv};
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, GenericParamKind, GenericParamSpec,
    TraitBoundSpec, TraitDefExt, WherePredicateSpec,
};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Result of proving a trait obligation during projection or GAT normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ProjSolveOutcome {
    Proven,
    Failed(String),
    RecursionLimit,
}

/// Narrow solver interface shared between `gat`, `projection`, and `solver` without cycles.
pub(super) trait ProjectionSolverEnv<'a> {
    fn ast_table(&self) -> &'a AstTable;
    fn normalized_impls(&self) -> &[NormalizedImpl<'a>];
    fn solve_proj_bound(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        bound: &TraitBoundSpec,
        depth: usize,
    ) -> ProjSolveOutcome;
    fn solve_proj_trait(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> ProjSolveOutcome;
}

/// Counts `(lifetime_params, required_type_params, total_type_params)` declared on a GAT.
#[inline]
fn count_gat_param_kinds(params: &[GenericParamSpec]) -> (usize, usize, usize) {
    let mut lifetimes = 0usize;
    let mut required_types = 0usize;
    let mut total_types = 0usize;
    for gp in params {
        match gp.kind {
            GenericParamKind::Lifetime => lifetimes += 1,
            GenericParamKind::Type => {
                total_types += 1;
                if gp.default_ty.is_none() {
                    required_types += 1;
                }
            }
        }
    }
    (lifetimes, required_types, total_types)
}

/// Validates that `gat_args` matches the generic parameter arity declared on `decl` (`E0107`).
///
/// Accepts type-only `gat_args` (when frontend parsers elide lifetime arguments from `TypeId` lists)
/// as well as combined `(lifetime_placeholder + type)` argument lists when explicitly supplied.
pub(super) fn validate_gat_arity(
    table: &AstTable,
    decl: &AssocTypeSpec,
    gat_args: &[TypeId],
    span: Span,
    owner_desc: &str,
) -> Option<SemaDiagnostic> {
    let assoc_name = table.symbols.resolve(decl.name);
    let (lt_cnt, req_ty_cnt, max_ty_cnt) = count_gat_param_kinds(&decl.generic_params);
    let supplied = gat_args.len();

    if decl.generic_params.is_empty() {
        if supplied == 0 {
            return None;
        }
        return Some(
            SemaDiagnostic::error(
                "E0107",
                format!(
                    "Associated type `{}::{}` takes 0 generic arguments but {} {} supplied",
                    owner_desc,
                    assoc_name,
                    supplied,
                    if supplied == 1 { "was" } else { "were" }
                ),
                span,
            )
            .with_labels(vec![DiagnosticLabel {
                span: decl.span,
                message: format!("associated type `{}` defined here with no generic parameters", assoc_name),
            }])
            .with_help(Some(format!("remove the generic arguments on `{}`", assoc_name))),
        );
    }

    let valid_type_only = supplied >= req_ty_cnt && supplied <= max_ty_cnt;
    let valid_with_lts = lt_cnt > 0
        && supplied >= req_ty_cnt + lt_cnt
        && supplied <= max_ty_cnt + lt_cnt;

    if valid_type_only || valid_with_lts {
        return None;
    }

    let expected_desc = if req_ty_cnt == max_ty_cnt {
        format!("{}", max_ty_cnt)
    } else {
        format!("between {} and {}", req_ty_cnt, max_ty_cnt)
    };
    Some(
        SemaDiagnostic::error(
            "E0107",
            format!(
                "Associated type `{}::{}` takes {} generic type argument(s) but {} {} supplied",
                owner_desc,
                assoc_name,
                expected_desc,
                supplied,
                if supplied == 1 { "was" } else { "were" }
            ),
            span,
        )
        .with_labels(vec![DiagnosticLabel {
            span: decl.span,
            message: format!("expected {} type argument(s) here", expected_desc),
        }])
        .with_help(Some(format!(
            "adjust the generic arguments supplied to `{}::{}`",
            owner_desc, assoc_name
        ))),
    )
}

/// Builds a type substitution map binding GAT `Type` parameters (and `default_ty` fallbacks)
/// from `gat_args`, preserving outer `impl` substitutions for non-GAT parameters.
pub(super) fn build_gat_type_subst(
    decl: Option<&AssocTypeSpec>,
    gat_args: &[TypeId],
    base_subst: &HashMap<TypeId, TypeId>,
) -> HashMap<TypeId, TypeId> {
    let mut full = base_subst.clone();
    let Some(spec) = decl else {
        if let Some(&first_arg) = gat_args.first() {
            full.entry(TypeId::GENERIC_T).or_insert(first_arg);
        }
        return full;
    };

    let mut type_params: Vec<&GenericParamSpec> = spec
        .generic_params
        .iter()
        .filter(|p| p.kind == GenericParamKind::Type)
        .collect();
    if type_params.is_empty() {
        return full;
    }

    let lt_cnt = spec
        .generic_params
        .iter()
        .filter(|p| p.kind == GenericParamKind::Lifetime)
        .count();
    let type_arg_slice = if gat_args.len() > type_params.len() && gat_args.len() >= lt_cnt {
        &gat_args[lt_cnt..]
    } else {
        gat_args
    };

    if let Some(gp0) = type_params.first() {
        if let Some(&actual) = type_arg_slice.first() {
            full.insert(TypeId::GENERIC_T, actual);
        } else if let Some(def_ty) = gp0.default_ty {
            full.insert(TypeId::GENERIC_T, def_ty);
        }
    }
    let _ = &mut type_params;
    full
}

/// Returns `true` when `ty` contains any borrowed reference (`&T` / `&mut T` / `&str` / `&[u8]`)
/// and therefore cannot satisfy a `'static` lifetime requirement.
pub(super) fn type_contains_non_static_ref(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 32 {
        return false;
    }
    if ty.is_explicit_ref() || matches!(ty, TypeId::STR | TypeId::BYTES | TypeId::REF_I32 | TypeId::MUT_REF_I32) {
        return true;
    }
    if let Some(tmeta) = ty.tuple_idx().and_then(|idx| table.cold.tuple_meta(idx)) {
        return tmeta
            .elem_types
            .iter()
            .any(|&e| type_contains_non_static_ref(table, e, depth + 1));
    }
    if let Some(cmeta) = ty.closure_idx().and_then(|idx| table.cold.closure_meta(idx)) {
        return cmeta
            .captures
            .iter()
            .any(|c| c.mode != crate::core::cold_meta::CaptureMode::ByMove || type_contains_non_static_ref(table, c.ty, depth + 1));
    }
    match ty.classify() {
        TypeKind::Vec(e) | TypeKind::Array(e, _) | TypeKind::RawPtr { inner: e, .. } => {
            type_contains_non_static_ref(table, e, depth + 1)
        }
        TypeKind::Map(k, v) => {
            type_contains_non_static_ref(table, k, depth + 1)
                || type_contains_non_static_ref(table, v, depth + 1)
        }
        TypeKind::Struct(sidx) => table.structs.get(sidx).is_some_and(|sd| {
            sd.fields
                .iter()
                .enumerate()
                .any(|(fi, f)| {
                    table.struct_field_borrow(sidx, fi).is_some()
                        || type_contains_non_static_ref(table, f.ty, depth + 1)
                })
        }),
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|ed| {
            ed.variants.iter().any(|v| {
                v.payload_types
                    .iter()
                    .any(|&pt| type_contains_non_static_ref(table, pt, depth + 1))
            })
        }),
        _ => false,
    }
}

/// Verifies `where Self: 'a` and other GAT `where` obligations for a concrete projection (`E0277`).
pub(super) fn validate_gat_projection_bounds<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    trait_def: Option<&TraitDefExt>,
    trait_assoc: Option<&AssocTypeSpec>,
    impl_assoc: Option<&AssocTypeSpec>,
    norm_self: TypeId,
    gat_subst: &HashMap<TypeId, TypeId>,
    span: Span,
) -> Result<(), SemaDiagnostic> {
    let table = solver.ast_table();
    let in_scope_lts = collect_gat_lifetimes(table, trait_def, trait_assoc, impl_assoc);

    for spec_opt in [trait_assoc, impl_assoc] {
        let Some(spec) = spec_opt else {
            continue;
        };
        for gp in &spec.generic_params {
            if gp.kind != GenericParamKind::Type {
                continue;
            }
            let target_ty = gat_subst
                .get(&TypeId::GENERIC_T)
                .copied()
                .unwrap_or(TypeId::GENERIC_T);
            if target_ty == TypeId::GENERIC_T || target_ty == TypeId::UNKNOWN {
                continue;
            }
            for bound in &gp.bounds {
                let sb = substitute_bound(table, bound, gat_subst, Some(norm_self));
                match solver.solve_proj_bound(env, target_ty, &sb, 0) {
                    ProjSolveOutcome::Proven => {}
                    ProjSolveOutcome::RecursionLimit => {
                        return Err(gat_overflow_diag(table, spec.name, target_ty, span));
                    }
                    ProjSolveOutcome::Failed(reason) => {
                        return Err(gat_bound_e0277(
                            table,
                            target_ty,
                            table.symbols.resolve(sb.trait_name),
                            &reason,
                            span,
                        ));
                    }
                }
            }
        }
        for wp in &spec.where_clauses {
            validate_single_gat_where(
                solver,
                env,
                spec,
                wp,
                norm_self,
                gat_subst,
                &in_scope_lts,
                span,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_single_gat_where<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    env: &ParamEnv,
    spec: &AssocTypeSpec,
    wp: &WherePredicateSpec,
    norm_self: TypeId,
    gat_subst: &HashMap<TypeId, TypeId>,
    in_scope_lts: &HashSet<String>,
    span: Span,
) -> Result<(), SemaDiagnostic> {
    let table = solver.ast_table();
    let target_ty = resolve_where_target(table, wp, norm_self, gat_subst);
    if target_ty == TypeId::UNKNOWN || env.is_generic_param(table, target_ty) {
        return Ok(());
    }

    for &lt_sym in &wp.lifetime_bounds {
        let lt_name = table.symbols.resolve(lt_sym);
        if lt_name == "'static" {
            if type_contains_non_static_ref(table, target_ty, 0) {
                return Err(gat_bound_e0277(
                    table,
                    target_ty,
                    "'static",
                    &format!(
                        "`{}` contains a non-`'static` reference required by GAT `where` bound on `{}`",
                        format_ty(table, target_ty),
                        table.symbols.resolve(spec.name)
                    ),
                    span,
                ));
            }
        } else if !in_scope_lts.contains(lt_name) {
            return Err(gat_bound_e0277(
                table,
                target_ty,
                lt_name,
                &format!(
                    "undeclared lifetime `{}` in GAT `where` bound for `{}`",
                    lt_name,
                    table.symbols.resolve(spec.name)
                ),
                span,
            ));
        }
    }

    for bound in &wp.bounds {
        let sb = substitute_bound(table, bound, gat_subst, Some(norm_self));
        match solver.solve_proj_bound(env, target_ty, &sb, 0) {
            ProjSolveOutcome::Proven => {}
            ProjSolveOutcome::RecursionLimit => {
                return Err(gat_overflow_diag(table, spec.name, target_ty, span));
            }
            ProjSolveOutcome::Failed(reason) => {
                return Err(gat_bound_e0277(
                    table,
                    target_ty,
                    table.symbols.resolve(sb.trait_name),
                    &reason,
                    span,
                ));
            }
        }
    }
    Ok(())
}

/// Validates module-wide GAT impl definitions against their trait declarations (`E0107` and `E0277`).
pub(super) fn verify_module_gat_impls<'a>(
    solver: &mut dyn ProjectionSolverEnv<'a>,
    impls: &[NormalizedImpl<'a>],
    diags: &mut Vec<SemaDiagnostic>,
    normalize_ty: &mut dyn FnMut(&mut dyn ProjectionSolverEnv<'a>, &ParamEnv, TypeId) -> TypeId,
) {
    let table = solver.ast_table();
    for imp in impls {
        if imp.is_negative {
            continue;
        }
        let Some(tdef) = table.cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(imp.trait_name)) else {
            continue;
        };
        let tname = table.symbols.resolve(tdef.name);
        let env = ParamEnv::from_generic_and_where(table, imp.generic_params, imp.where_clauses);
        let norm_self = if imp.target_ty != TypeId::UNKNOWN && !imp.target_ty.is_self_type() {
            normalize_ty(solver, &env, imp.target_ty)
        } else {
            imp.target_ty
        };

        for impl_assoc in imp.assoc_types {
            let Some(trait_assoc) = tdef.assoc_types.iter().find(|a| a.name == impl_assoc.name) else {
                continue;
            };
            let aname = table.symbols.resolve(impl_assoc.name);

            // 1. Compare GAT generic parameter counts and kinds between trait and impl (`E0107`).
            if !trait_assoc.generic_params.is_empty() || !impl_assoc.generic_params.is_empty() {
                let (t_lt, _, t_ty) = count_gat_param_kinds(&trait_assoc.generic_params);
                let (i_lt, _, i_ty) = count_gat_param_kinds(&impl_assoc.generic_params);
                if (t_lt, t_ty) != (i_lt, i_ty) {
                    diags.push(
                        SemaDiagnostic::error(
                            "E0107",
                            format!(
                                "Impl of associated type `{}::{}` has {} lifetime and {} type parameter(s), but trait declares {} lifetime and {} type parameter(s)",
                                tname, aname, i_lt, i_ty, t_lt, t_ty
                            ),
                            impl_assoc.span,
                        )
                        .with_labels(vec![DiagnosticLabel {
                            span: trait_assoc.span,
                            message: format!("trait GAT `{}` declared here", aname),
                        }])
                        .with_help(Some(format!(
                            "match the generic parameters of `type {}` in `trait {}`",
                            aname, tname
                        ))),
                    );
                }
            }

            // 2. Reject impl GAT `where` bounds stricter than the trait declaration (`E0277`),
            //    and validate concrete `Self` lifetime/trait bounds.
            if !impl_assoc.where_clauses.is_empty() {
                let mut impl_stricter = false;
                for iwp in &impl_assoc.where_clauses {
                    if !trait_where_covers(table, trait_assoc, iwp) {
                        impl_stricter = true;
                        diags.push(
                            SemaDiagnostic::error(
                                "E0277",
                                format!(
                                    "Impl has stricter requirements than trait on GAT `{}::{}` (`where` bound not implied by trait)",
                                    tname, aname
                                ),
                                iwp.span,
                            )
                            .with_labels(vec![DiagnosticLabel {
                                span: trait_assoc.span,
                                message: format!("trait declaration of `{}` does not require this bound", aname),
                            }])
                            .with_help(Some(format!(
                                "add the `where` clause to `trait {}`'s `type {}` or remove it from the impl",
                                tname, aname
                            ))),
                        );
                    }
                }
                if !impl_stricter
                    && norm_self != TypeId::UNKNOWN
                    && !norm_self.is_self_type()
                    && !env.is_generic_param(table, norm_self)
                {
                    let empty_subst = HashMap::new();
                    if let Err(diag) = validate_gat_projection_bounds(
                        solver,
                        &env,
                        Some(tdef),
                        Some(trait_assoc),
                        Some(impl_assoc),
                        norm_self,
                        &empty_subst,
                        impl_assoc.span,
                    ) {
                        diags.push(diag);
                    }
                }
            } else if norm_self != TypeId::UNKNOWN
                && !norm_self.is_self_type()
                && !env.is_generic_param(table, norm_self)
                && !trait_assoc.where_clauses.is_empty()
            {
                let empty_subst = HashMap::new();
                if let Err(diag) = validate_gat_projection_bounds(
                    solver,
                    &env,
                    Some(tdef),
                    Some(trait_assoc),
                    Some(impl_assoc),
                    norm_self,
                    &empty_subst,
                    impl_assoc.span,
                ) {
                    diags.push(diag);
                }
            }
        }
    }

    // 3. Validate any interned `AssocProjMeta` entries whose `self_ty` is generic/`Self`/`UNKNOWN`
    //    (concrete receiver projections are validated and normalized via `resolve_assoc_proj_meta`).
    let mut idx = 0u32;
    while let Some(ap) = table.cold.find_assoc_proj_by_type(TypeId::assoc_proj(idx)) {
        idx += 1;
        if ap.self_ty != TypeId::UNKNOWN
            && ap.self_ty != TypeId::GENERIC_T
            && !ap.self_ty.is_self_type()
        {
            continue;
        }
        if let Some((tdef, trait_assoc)) = find_trait_assoc_for_proj(table, ap) {
            let owner_desc = table.symbols.resolve(tdef.name);
            if let Some(arity_diag) = validate_gat_arity(table, trait_assoc, &ap.gat_args, ap.span, owner_desc) {
                diags.push(arity_diag);
            }
        }
    }
}

fn find_trait_assoc_for_proj<'a>(
    table: &'a AstTable,
    ap: &AssocProjMeta,
) -> Option<(&'a TraitDefExt, &'a AssocTypeSpec)> {
    if let Some(tn) = ap.trait_name {
        let tdef = table.cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(tn))?;
        let assoc = tdef.assoc_types.iter().find(|a| a.name == ap.assoc_name)?;
        return Some((tdef, assoc));
    }
    let mut found: Option<(&TraitDefExt, &AssocTypeSpec)> = None;
    for td in &table.traits {
        let Some(tdef) = table.cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(td.name)) else {
            continue;
        };
        if let Some(assoc) = tdef.assoc_types.iter().find(|a| a.name == ap.assoc_name) {
            if found.is_some() {
                return None;
            }
            found = Some((tdef, assoc));
        }
    }
    found
}

fn trait_where_covers(
    table: &AstTable,
    trait_assoc: &AssocTypeSpec,
    impl_wp: &WherePredicateSpec,
) -> bool {
    let impl_target_is_self = impl_wp.target_ty.is_self_type()
        || (impl_wp.target_name != SymbolId::NONE && table.symbols.resolve(impl_wp.target_name) == "Self");
    trait_assoc.where_clauses.iter().any(|twp| {
        let trait_target_is_self = twp.target_ty.is_self_type()
            || (twp.target_name != SymbolId::NONE && table.symbols.resolve(twp.target_name) == "Self");
        let target_matches = (impl_target_is_self && trait_target_is_self)
            || (impl_wp.target_ty != TypeId::UNKNOWN && impl_wp.target_ty == twp.target_ty)
            || (impl_wp.target_name != SymbolId::NONE && impl_wp.target_name == twp.target_name);
        if !target_matches {
            return false;
        }
        let lts_covered = impl_wp.lifetime_bounds.iter().all(|&ilt| {
            let ils = table.symbols.resolve(ilt);
            twp.lifetime_bounds.iter().any(|&tlt| {
                let tls = table.symbols.resolve(tlt);
                tls == ils || (tls == "'static" && ils != "'static")
            })
        });
        let bounds_covered = impl_wp.bounds.iter().all(|ib| {
            let ibn = strip_trait_path(table.symbols.resolve(ib.trait_name));
            twp.bounds.iter().any(|tb| {
                strip_trait_path(table.symbols.resolve(tb.trait_name)) == ibn
                    && tb.type_args == ib.type_args
            })
        });
        lts_covered && bounds_covered
    })
}

fn resolve_where_target(
    table: &AstTable,
    wp: &WherePredicateSpec,
    norm_self: TypeId,
    gat_subst: &HashMap<TypeId, TypeId>,
) -> TypeId {
    if wp.target_ty.is_self_type()
        || (wp.target_name != SymbolId::NONE && table.symbols.resolve(wp.target_name) == "Self")
    {
        return norm_self;
    }
    if wp.target_ty != TypeId::UNKNOWN {
        return substitute_ty(table, wp.target_ty, gat_subst, Some(norm_self));
    }
    TypeId::UNKNOWN
}

fn collect_gat_lifetimes(
    table: &AstTable,
    trait_def: Option<&TraitDefExt>,
    trait_assoc: Option<&AssocTypeSpec>,
    impl_assoc: Option<&AssocTypeSpec>,
) -> HashSet<String> {
    let mut set = HashSet::new();
    set.insert("'static".to_string());
    if let Some(td) = trait_def {
        for gp in &td.generic_params {
            if gp.kind == GenericParamKind::Lifetime {
                set.insert(table.symbols.resolve(gp.name).to_string());
            }
        }
    }
    for spec in [trait_assoc, impl_assoc].into_iter().flatten() {
        for gp in &spec.generic_params {
            if gp.kind == GenericParamKind::Lifetime {
                set.insert(table.symbols.resolve(gp.name).to_string());
            }
        }
    }
    set
}

fn gat_overflow_diag(table: &AstTable, assoc_name: SymbolId, target_ty: TypeId, span: Span) -> SemaDiagnostic {
    SemaDiagnostic::error(
        "E0275",
        format!(
            "Overflow evaluating GAT obligation on `{}` for `{}`",
            table.symbols.resolve(assoc_name),
            format_ty(table, target_ty)
        ),
        span,
    )
    .with_help(Some("break the cyclic GAT `where` bound".to_string()))
}

fn gat_bound_e0277(
    table: &AstTable,
    target_ty: TypeId,
    req_desc: &str,
    reason: &str,
    span: Span,
) -> SemaDiagnostic {
    SemaDiagnostic::error(
        "E0277",
        format!(
            "The GAT bound `{}: {}` is not satisfied",
            format_ty(table, target_ty),
            req_desc
        ),
        span,
    )
    .with_help(Some(reason.to_string()))
}
