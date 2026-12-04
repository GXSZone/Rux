//! Higher-Ranked Trait Bounds (HRTB) verification via Skolemization.
//!
//! Creates rigid placeholder lifetimes (`SkolemLifetime`) inside isolated quantifier
//! universes (`UniverseId`) for `for<'a>` bounds, verifies universal instantiation
//! against trait impls / callable signatures (`E0277`), and rejects bound lifetimes
//! escaping into external concrete return types or outer bindings (`E0312` / `E0277`).

use super::super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use super::gat::type_contains_non_static_ref;
use super::solver::{SolveResult, TraitSolver};
use super::{format_ty, strip_trait_path, NormalizedImpl, ParamEnv};
use crate::core::cold_meta::{
    FnTraitBoundsMeta, GenericParamKind, TraitBoundSpec, WherePredicateSpec,
};
use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{Span, SymbolId, TypeId};
use std::collections::{HashMap, HashSet};

/// Monotonically increasing quantifier universe isolating higher-ranked lifetimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UniverseId(pub u32);

impl UniverseId {
    pub const ROOT: UniverseId = UniverseId(0);
}

/// Fresh rigid placeholder lifetime created when skolemizing a `for<'a>` binder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SkolemLifetime {
    pub id: u32,
    pub name: SymbolId,
    pub universe: UniverseId,
}

/// Lifetime term tracked during HRTB Skolem unification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LifetimeTerm {
    Static,
    External(SymbolId, UniverseId),
    Skolem(SkolemLifetime),
}

/// Outcome of unifying a Skolemized placeholder lifetime with another lifetime term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HrtbUnifyResult {
    Unified,
    RigidMismatch(String),
}

/// Isolated universe context managing Skolemized rigid lifetimes for `for<'a>` checking.
#[derive(Debug, Default)]
pub struct SkolemContext {
    next_universe: u32,
    next_skolem_id: u32,
    active_skolems: Vec<SkolemLifetime>,
    name_to_skolem: HashMap<String, SkolemLifetime>,
}

impl SkolemContext {
    /// Creates a new root universe `U_0` Skolem context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enters a fresh isolated universe `U_k` and allocates rigid placeholders for `lifetimes`.
    pub fn enter_scope(&mut self, table: &AstTable, lifetimes: &[SymbolId]) -> (UniverseId, Vec<SkolemLifetime>) {
        self.next_universe += 1;
        let universe = UniverseId(self.next_universe);
        let mut created = Vec::with_capacity(lifetimes.len());
        for &lt in lifetimes {
            let sk = SkolemLifetime {
                id: self.next_skolem_id,
                name: lt,
                universe,
            };
            self.next_skolem_id += 1;
            self.active_skolems.push(sk);
            let lname = table.symbols.resolve(lt).to_string();
            self.name_to_skolem.insert(lname, sk);
            created.push(sk);
        }
        (universe, created)
    }

    /// Leaves the scope of `universe`, pruning placeholders bound in it.
    pub fn exit_scope(&mut self, table: &AstTable, universe: UniverseId) {
        self.active_skolems.retain(|sk| sk.universe != universe);
        self.name_to_skolem.retain(|_, sk| sk.universe != universe);
        for sk in &self.active_skolems {
            self.name_to_skolem
                .insert(table.symbols.resolve(sk.name).to_string(), *sk);
        }
    }

    /// Resolves a lifetime symbol name to an active Skolem placeholder, `'static`, or external term.
    pub fn resolve_term(&self, table: &AstTable, sym: SymbolId) -> LifetimeTerm {
        let s = table.symbols.resolve(sym);
        if s == "'static" {
            return LifetimeTerm::Static;
        }
        if let Some(&sk) = self.name_to_skolem.get(s) {
            return LifetimeTerm::Skolem(sk);
        }
        LifetimeTerm::External(sym, UniverseId::ROOT)
    }

    /// Rigid Skolem unification: a placeholder in `U_k` only unifies with itself (never `'static`
    /// or any lifetime from an outer universe `U_j < U_k`).
    pub fn unify_terms(&self, table: &AstTable, lhs: LifetimeTerm, rhs: LifetimeTerm) -> HrtbUnifyResult {
        match (lhs, rhs) {
            (LifetimeTerm::Static, LifetimeTerm::Static) => HrtbUnifyResult::Unified,
            (a, b) if a == b => HrtbUnifyResult::Unified,
            (LifetimeTerm::Skolem(sk), other) | (other, LifetimeTerm::Skolem(sk)) => {
                let sk_name = table.symbols.resolve(sk.name);
                let other_desc = match other {
                    LifetimeTerm::Static => "'static".to_string(),
                    LifetimeTerm::External(sym, u) => {
                        format!("external lifetime `{}` (universe {})", table.symbols.resolve(sym), u.0)
                    }
                    LifetimeTerm::Skolem(o) => {
                        format!("skolem `{}` (universe {})", table.symbols.resolve(o.name), o.universe.0)
                    }
                };
                HrtbUnifyResult::RigidMismatch(format!(
                    "higher-ranked placeholder `{}` (universe {}) cannot unify with {}",
                    sk_name, sk.universe.0, other_desc
                ))
            }
            (LifetimeTerm::Static, LifetimeTerm::External(sym, _))
            | (LifetimeTerm::External(sym, _), LifetimeTerm::Static) => {
                HrtbUnifyResult::RigidMismatch(format!(
                    "lifetime `{}` is not `'static`",
                    table.symbols.resolve(sym)
                ))
            }
            (LifetimeTerm::External(a, ua), LifetimeTerm::External(b, ub)) => {
                if ua == ub && table.symbols.resolve(a) == table.symbols.resolve(b) {
                    HrtbUnifyResult::Unified
                } else {
                    HrtbUnifyResult::RigidMismatch(format!(
                        "external lifetimes `{}` and `{}` do not match",
                        table.symbols.resolve(a),
                        table.symbols.resolve(b)
                    ))
                }
            }
        }
    }
}

/// Checks all module-level HRTB `where` predicates and `TraitBoundSpec`s via Skolemization.
pub(super) fn verify_module_hrtb_bounds<'a>(
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    solver: &mut TraitSolver<'a>,
    diags: &mut Vec<SemaDiagnostic>,
) {
    let mut ctx = SkolemContext::new();
    let fn_limit = table.functions.len().max(64);
    for fn_idx in 0..fn_limit {
        let Some(fb) = table.cold.fn_trait_bounds(fn_idx) else {
            continue;
        };
        let func_opt = table.functions.get(fn_idx);
        let env = ParamEnv::from_fn_bounds(table, fb);
        check_fn_hrtb_meta(table, impls, solver, &mut ctx, &env, fb, func_opt, diags);
    }

    for imp in impls {
        if imp.is_negative {
            continue;
        }
        let env = ParamEnv::from_generic_and_where(table, imp.generic_params, imp.where_clauses);
        for wp in imp.where_clauses {
            check_hrtb_where_predicate(table, impls, solver, &mut ctx, &env, wp, &[], None, diags);
        }
    }
}

/// Validates HRTB obligations at a generic call site after substituting generic type arguments.
pub(super) fn verify_call_hrtb_bounds<'a>(
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    solver: &mut TraitSolver<'a>,
    fb: &FnTraitBoundsMeta,
    type_map: &HashMap<TypeId, TypeId>,
    call_span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    let mut ctx = SkolemContext::new();
    let empty_env = ParamEnv::empty();
    for wp in &fb.where_clauses {
        let mut subst_wp = wp.clone();
        subst_wp.target_ty = super::substitute_ty(table, wp.target_ty, type_map, None);
        for b in &mut subst_wp.bounds {
            *b = super::substitute_bound(table, b, type_map, None);
        }
        subst_wp.span = call_span;
        if subst_wp.target_ty == TypeId::UNKNOWN || subst_wp.target_ty == TypeId::GENERIC_T {
            continue;
        }
        check_hrtb_where_predicate(
            table,
            impls,
            solver,
            &mut ctx,
            &empty_env,
            &subst_wp,
            &fb.generic_params,
            None,
            diags,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check_fn_hrtb_meta<'a>(
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    solver: &mut TraitSolver<'a>,
    ctx: &mut SkolemContext,
    env: &ParamEnv,
    fb: &FnTraitBoundsMeta,
    func_opt: Option<&FunctionDef>,
    diags: &mut Vec<SemaDiagnostic>,
) {
    for gp in &fb.generic_params {
        for b in &gp.bounds {
            if !b.higher_ranked_lifetimes.is_empty() {
                check_hrtb_trait_bound(
                    table,
                    impls,
                    solver,
                    ctx,
                    env,
                    TypeId::GENERIC_T,
                    b,
                    &fb.generic_params,
                    func_opt,
                    b.span,
                    diags,
                );
            }
        }
    }
    for wp in &fb.where_clauses {
        check_hrtb_where_predicate(
            table,
            impls,
            solver,
            ctx,
            env,
            wp,
            &fb.generic_params,
            func_opt,
            diags,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check_hrtb_where_predicate<'a>(
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    solver: &mut TraitSolver<'a>,
    ctx: &mut SkolemContext,
    env: &ParamEnv,
    wp: &WherePredicateSpec,
    outer_generics: &[crate::core::cold_meta::GenericParamSpec],
    func_opt: Option<&FunctionDef>,
    diags: &mut Vec<SemaDiagnostic>,
) {
    let has_wp_hrtb = !wp.hrtb_lifetimes.is_empty();
    let has_bound_hrtb = wp.bounds.iter().any(|b| !b.higher_ranked_lifetimes.is_empty());
    if !has_wp_hrtb && !has_bound_hrtb {
        return;
    }

    let (outer_u, skolems) = if has_wp_hrtb {
        ctx.enter_scope(table, &wp.hrtb_lifetimes)
    } else {
        (UniverseId::ROOT, Vec::new())
    };

    // 1. Reject `for<'a>` where predicates that constrain a bound lifetime to `'static`
    //    or try to equate `'a` with an outer universe lifetime.
    if has_wp_hrtb {
        for &lt_bound in &wp.lifetime_bounds {
            let term = ctx.resolve_term(table, lt_bound);
            for &sk in &skolems {
                if let HrtbUnifyResult::RigidMismatch(reason) =
                    ctx.unify_terms(table, LifetimeTerm::Skolem(sk), term)
                {
                    diags.push(hrtb_e0277(
                        table,
                        wp.target_ty,
                        &format_hrtb_prefix(table, &wp.hrtb_lifetimes),
                        &reason,
                        wp.span,
                    ));
                    break;
                }
            }
        }

        // Forbid bound `'a` from escaping into an external concrete return type.
        if let Some(func) = func_opt {
            check_hrtb_return_escape(
                table,
                func,
                outer_generics,
                &wp.hrtb_lifetimes,
                wp,
                wp.span,
                diags,
            );
        }
    }

    // 2. Verify each trait bound under Skolemized lifetimes.
    for bound in &wp.bounds {
        let mut combined_lts = wp.hrtb_lifetimes.clone();
        for &blt in &bound.higher_ranked_lifetimes {
            if !combined_lts.contains(&blt) {
                combined_lts.push(blt);
            }
        }
        if combined_lts.is_empty() {
            continue;
        }
        let mut effective_bound = bound.clone();
        effective_bound.higher_ranked_lifetimes = combined_lts;
        check_hrtb_trait_bound(
            table,
            impls,
            solver,
            ctx,
            env,
            wp.target_ty,
            &effective_bound,
            outer_generics,
            func_opt,
            wp.span,
            diags,
        );
    }

    if has_wp_hrtb {
        ctx.exit_scope(table, outer_u);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_hrtb_trait_bound<'a>(
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    solver: &mut TraitSolver<'a>,
    ctx: &mut SkolemContext,
    env: &ParamEnv,
    target_ty: TypeId,
    bound: &TraitBoundSpec,
    outer_generics: &[crate::core::cold_meta::GenericParamSpec],
    func_opt: Option<&FunctionDef>,
    span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    let (u, skolems) = ctx.enter_scope(table, &bound.higher_ranked_lifetimes);

    // Check return-type escape from `for<'a> Fn(...) -> Ret` or `for<'a> Trait<Output = &...>`.
    if let Some(func) = func_opt {
        check_hrtb_bound_return_escape(
            table,
            func,
            outer_generics,
            &bound.higher_ranked_lifetimes,
            bound,
            span,
            diags,
        );
    }

    // Symbolic generic target inside an assumed `ParamEnv` (not concrete yet):
    // universal assumption is valid once escape checks pass.
    if target_ty == TypeId::UNKNOWN
        || env.is_generic_param(table, target_ty)
        || target_ty.is_self_type()
    {
        ctx.exit_scope(table, u);
        return;
    }

    let tcanon = strip_trait_path(table.symbols.resolve(bound.trait_name));
    if matches!(tcanon, "Fn" | "FnMut" | "FnOnce") {
        check_callable_hrtb_instantiation(table, target_ty, bound, &skolems, span, diags);
        ctx.exit_scope(table, u);
        return;
    }

    // For non-callable traits (`for<'a> T: Trait<'a>`), first verify normal trait solving,
    // then ensure the matching impl does not specialize away `'a` to `'static` or a fixed bound.
    let base_res = solver.solve_bound(env, target_ty, bound, 0);
    if let SolveResult::Failed(reason) = base_res {
        diags.push(hrtb_e0277(
            table,
            target_ty,
            &format!(
                "{}{}",
                format_hrtb_prefix(table, &bound.higher_ranked_lifetimes),
                table.symbols.resolve(bound.trait_name)
            ),
            &reason,
            span,
        ));
        ctx.exit_scope(table, u);
        return;
    }

    if !impl_universally_quantified_for_skolem(table, impls, ctx, target_ty, bound, &skolems) {
        diags.push(hrtb_e0277(
            table,
            target_ty,
            &format!(
                "{}{}",
                format_hrtb_prefix(table, &bound.higher_ranked_lifetimes),
                table.symbols.resolve(bound.trait_name)
            ),
            "implementation is not general enough for all higher-ranked lifetimes",
            span,
        ));
    }

    ctx.exit_scope(table, u);
}

fn check_callable_hrtb_instantiation(
    table: &AstTable,
    target_ty: TypeId,
    bound: &TraitBoundSpec,
    _skolems: &[SkolemLifetime],
    span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    let tname = table.symbols.resolve(bound.trait_name);
    if let Some(fp_idx) = target_ty.fn_ptr_idx() {
        if let Some(sig) = table.cold.fn_ptr_sig(fp_idx) {
            let has_ref_param = sig.param_types.iter().any(|&p| p.is_explicit_ref());
            // A concrete `fn(&'static T)` without higher-ranked binder cannot satisfy `for<'a> Fn(&'a T)`.
            if has_ref_param && sig.hrtb_lifetimes.is_empty() && bound.higher_ranked_lifetimes.len() > 0 {
                // Allow when the bound has `higher_ranked_lifetimes` only if `sig` itself is polymorphic (`!hrtb_lifetimes.is_empty()`)
                // or none of the bound's args force `'static`. Wait: if `sig` comes from a concrete non-HRTB `fn(&'static i32)`,
                // `sig.hrtb_lifetimes` is empty, so check if bound has `assoc_bindings` or `type_args` requiring ref.
                let bound_uses_ref = bound.type_args.iter().any(|&t| has_any_ref(table, t))
                    || bound.assoc_bindings.iter().any(|ab| has_any_ref(table, ab.ty));
                if bound_uses_ref {
                    diags.push(hrtb_e0277(
                        table,
                        target_ty,
                        &format!("{}{}", format_hrtb_prefix(table, &bound.higher_ranked_lifetimes), tname),
                        "function pointer signature has a fixed lifetime and is not general enough for `for<'a>`",
                        span,
                    ));
                }
            }
        }
        return;
    }

    if let Some(cidx) = target_ty.closure_idx() {
        if let Some(cmeta) = table.cold.closure_meta(cidx) {
            let req_canon = strip_trait_path(tname);
            let kind_ok = match req_canon {
                "Fn" => cmeta.fn_kind == crate::core::cold_meta::ClosureFnKind::Fn,
                "FnMut" => matches!(
                    cmeta.fn_kind,
                    crate::core::cold_meta::ClosureFnKind::Fn
                        | crate::core::cold_meta::ClosureFnKind::FnMut
                ),
                "FnOnce" => true,
                _ => false,
            };
            if !kind_ok {
                diags.push(hrtb_e0277(
                    table,
                    target_ty,
                    &format!("{}{}", format_hrtb_prefix(table, &bound.higher_ranked_lifetimes), tname),
                    "closure does not implement the required callable trait",
                    span,
                ));
            }
        }
        return;
    }

    diags.push(hrtb_e0277(
        table,
        target_ty,
        &format!("{}{}", format_hrtb_prefix(table, &bound.higher_ranked_lifetimes), tname),
        &format!("`{}` is not callable", format_ty(table, target_ty)),
        span,
    ));
}

fn impl_universally_quantified_for_skolem(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    ctx: &SkolemContext,
    target_ty: TypeId,
    bound: &TraitBoundSpec,
    skolems: &[SkolemLifetime],
) -> bool {
    let req_canon = strip_trait_path(table.symbols.resolve(bound.trait_name));
    let matching: Vec<&NormalizedImpl<'_>> = impls
        .iter()
        .filter(|imp| {
            !imp.is_negative
                && (imp.trait_name == bound.trait_name
                    || strip_trait_path(table.symbols.resolve(imp.trait_name)) == req_canon)
                && (imp.target_ty == target_ty || imp.target_ty == TypeId::GENERIC_T)
        })
        .collect();

    if matching.is_empty() {
        return true;
    }

    // If any matching impl quantifies over its own generic lifetime parameter without restricting
    // that lifetime to `'static`, Skolem instantiation succeeds universally.
    matching.iter().any(|imp| {
        let impl_lts: Vec<SymbolId> = imp
            .generic_params
            .iter()
            .filter(|g| g.kind == GenericParamKind::Lifetime)
            .map(|g| g.name)
            .collect();
        let has_static_only_where = imp.where_clauses.iter().any(|wp| {
            wp.lifetime_bounds
                .iter()
                .any(|&lt| table.symbols.resolve(lt) == "'static")
                && (wp.target_ty.is_self_type() || impl_lts.contains(&wp.target_name))
        });
        if has_static_only_where {
            return false;
        }
        // Check if `imp` requires the Skolem placeholder to unify with `'static`.
        for gp in imp.generic_params {
            if gp.kind == GenericParamKind::Lifetime {
                let forbids_skolem = gp.bounds.iter().any(|b| {
                    table.symbols.resolve(b.trait_name) == "'static"
                        || skolems.iter().any(|sk| {
                            ctx.unify_terms(
                                table,
                                LifetimeTerm::Skolem(*sk),
                                LifetimeTerm::Static,
                            ) != HrtbUnifyResult::Unified
                                && table.symbols.resolve(b.trait_name) == "'static"
                        })
                });
                if forbids_skolem {
                    return false;
                }
            }
        }
        // If trait itself declares lifetime params, an impl without any generic lifetime param
        // (e.g. `impl Trait<'static> for Foo`) cannot satisfy `for<'a>`.
        let trait_has_lt_param = table
            .cold
            .find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(bound.trait_name))
            .is_some_and(|td| td.generic_params.iter().any(|p| p.kind == GenericParamKind::Lifetime));
        if trait_has_lt_param && impl_lts.is_empty() {
            return false;
        }
        true
    })
}

/// Checks if a `for<'a>` `WherePredicateSpec`'s bound lifetime escapes into an external return type.
fn check_hrtb_return_escape(
    table: &AstTable,
    func: &FunctionDef,
    outer_generics: &[crate::core::cold_meta::GenericParamSpec],
    hrtb_lts: &[SymbolId],
    wp: &WherePredicateSpec,
    span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    if hrtb_lts.is_empty() {
        return;
    }
    let outer_lt_names: HashSet<&str> = outer_generics
        .iter()
        .filter(|g| g.kind == GenericParamKind::Lifetime)
        .map(|g| table.symbols.resolve(g.name))
        .collect();
    let hrtb_lt_names: Vec<&str> = hrtb_lts
        .iter()
        .map(|&s| table.symbols.resolve(s))
        .filter(|n| !outer_lt_names.contains(n))
        .collect();
    if hrtb_lt_names.is_empty() {
        return;
    }

    // Case 1: Function returns a concrete reference type `&T` / `&mut T` / struct holding ref
    // while having no outer lifetime parameter, and `wp` binds `for<'a>` returning a ref
    // (or `func.return_ty` is an `AssocProj` referencing `wp.target_ty`).
    let ret_is_ref = type_contains_non_static_ref(table, func.return_ty, 0);
    let ret_is_proj_from_hrtb = table
        .cold
        .find_assoc_proj_by_type(func.return_ty)
        .is_some_and(|ap| ap.self_ty == wp.target_ty);

    let bound_produces_ref = wp.bounds.iter().any(|b| {
        b.assoc_bindings.iter().any(|ab| has_any_ref(table, ab.ty))
            || b.type_args.iter().any(|&ta| has_any_ref(table, ta))
    });

    if bound_produces_ref && ((ret_is_ref && outer_lt_names.is_empty()) || ret_is_proj_from_hrtb) {
        diags.push(
            SemaDiagnostic::error(
                "E0312",
                format!(
                    "Higher-ranked lifetime `{}` from `for<...>` bound escapes into external return type `{}`",
                    hrtb_lt_names.join(", "),
                    format_ty(table, func.return_ty)
                ),
                span,
            )
            .with_labels(vec![DiagnosticLabel {
                span: func.name_span,
                message: "external concrete return type cannot capture higher-ranked lifetime".to_string(),
            }])
            .with_help(Some(
                "introduce an explicit outer lifetime parameter on the function instead of `for<'a>`"
                    .to_string(),
            )),
        );
    }
}

fn check_hrtb_bound_return_escape(
    table: &AstTable,
    func: &FunctionDef,
    outer_generics: &[crate::core::cold_meta::GenericParamSpec],
    hrtb_lts: &[SymbolId],
    bound: &TraitBoundSpec,
    span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    if hrtb_lts.is_empty() {
        return;
    }
    let outer_lt_names: HashSet<&str> = outer_generics
        .iter()
        .filter(|g| g.kind == GenericParamKind::Lifetime)
        .map(|g| table.symbols.resolve(g.name))
        .collect();
    let any_hrtb_local = hrtb_lts
        .iter()
        .any(|&s| !outer_lt_names.contains(table.symbols.resolve(s)));
    if !any_hrtb_local {
        return;
    }

    // If `bound` binds an associated type (`Output = &T`) under `for<'a>` and the enclosing function's
    // return type is a non-HRTB reference (or matches the escaped assoc binding), reject the escape.
    if outer_lt_names.is_empty() && type_contains_non_static_ref(table, func.return_ty, 0) {
        let ret_matches_assoc = bound
            .assoc_bindings
            .iter()
            .any(|ab| ab.ty == func.return_ty || has_any_ref(table, ab.ty));
        if ret_matches_assoc {
            let lts = hrtb_lts
                .iter()
                .map(|&s| table.symbols.resolve(s))
                .collect::<Vec<_>>()
                .join(", ");
            diags.push(
                SemaDiagnostic::error(
                    "E0312",
                    format!(
                        "Higher-ranked lifetime `{}` cannot escape into return type `{}`",
                        lts,
                        format_ty(table, func.return_ty)
                    ),
                    span,
                )
                .with_labels(vec![DiagnosticLabel {
                    span: func.name_span,
                    message: "return type outlives the higher-ranked `for<...>` scope".to_string(),
                }])
                .with_help(Some(
                    "return an owned value or declare an outer lifetime parameter on the function".to_string(),
                )),
            );
        }
    }
}

fn has_any_ref(table: &AstTable, ty: TypeId) -> bool {
    type_contains_non_static_ref(table, ty, 0)
}

fn format_hrtb_prefix(table: &AstTable, lts: &[SymbolId]) -> String {
    if lts.is_empty() {
        return String::new();
    }
    let list: Vec<&str> = lts.iter().map(|&s| table.symbols.resolve(s)).collect();
    format!("for<{}> ", list.join(", "))
}

fn hrtb_e0277(
    table: &AstTable,
    target_ty: TypeId,
    bound_desc: &str,
    reason: &str,
    span: Span,
) -> SemaDiagnostic {
    SemaDiagnostic::error(
        "E0277",
        format!(
            "The higher-ranked trait bound `{}: {}` is not satisfied",
            format_ty(table, target_ty),
            bound_desc
        ),
        span,
    )
    .with_help(Some(reason.to_string()))
}
