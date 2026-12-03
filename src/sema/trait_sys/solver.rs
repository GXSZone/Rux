//! Table-memoized goal-driven trait solver with recursion limit 64 (`E0275`),
//! `where` & inline bound verification (`E0277`), supertrait entailment, and
//! built-in standard marker rules.

use crate::core::cold_meta::{TraitExtKey};
use super::super::diagnostic::SemaDiagnostic;
use super::auto_traits::{classify_marker_trait, eval_marker_with_impls, AutoTraitOutcome};
use super::coherence::TypeUnifier;
use super::projection::{self, ProjSolveOutcome, ProjectionSolverEnv};
use super::{
    format_ty, strip_trait_path, substitute_bound, substitute_ty, NormalizedImpl, ParamEnv,
    MAX_RECURSION_DEPTH,
};
use crate::core::cold_meta::{AssocBindingSpec, GenericParamKind, TraitBoundSpec};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Memoization key for a trait obligation `(target_ty: Trait<args, assoc_bindings>)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GoalKey {
    trait_name: SymbolId,
    target_ty: TypeId,
    trait_args: Vec<TypeId>,
    assoc_bindings: Vec<(SymbolId, TypeId)>,
}

/// Result of attempting to prove a single trait goal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolveResult {
    Proven,
    Failed(String),
    RecursionLimit,
}

/// Table-memoized goal-driven trait solver.
pub struct TraitSolver<'a> {
    table: &'a AstTable,
    impls: &'a [NormalizedImpl<'a>],
    global_memo: HashMap<GoalKey, SolveResult>,
}

impl<'a> ProjectionSolverEnv<'a> for TraitSolver<'a> {
    fn ast_table(&self) -> &'a AstTable {
        self.table
    }

    fn normalized_impls(&self) -> &[NormalizedImpl<'a>] {
        self.impls
    }

    fn solve_proj_bound(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        bound: &TraitBoundSpec,
        depth: usize,
    ) -> ProjSolveOutcome {
        match self.solve_bound(env, target_ty, bound, depth) {
            SolveResult::Proven => ProjSolveOutcome::Proven,
            SolveResult::Failed(r) => ProjSolveOutcome::Failed(r),
            SolveResult::RecursionLimit => ProjSolveOutcome::RecursionLimit,
        }
    }

    fn solve_proj_trait(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> ProjSolveOutcome {
        match self.solve_trait(env, target_ty, trait_name, trait_args, assoc_bindings, depth) {
            SolveResult::Proven => ProjSolveOutcome::Proven,
            SolveResult::Failed(r) => ProjSolveOutcome::Failed(r),
            SolveResult::RecursionLimit => ProjSolveOutcome::RecursionLimit,
        }
    }
}

impl<'a> TraitSolver<'a> {
    /// Creates a new trait solver bound to an `AstTable` and its normalized impl set.
    pub(super) fn new(table: &'a AstTable, impls: &'a [NormalizedImpl<'a>]) -> Self {
        Self {
            table,
            impls,
            global_memo: HashMap::new(),
        }
    }

    /// Checks a trait bound under `env` and returns an `E0275` / `E0277` diagnostic if unsatisfied.
    pub fn require_bound(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        bound: &TraitBoundSpec,
        span: Span,
    ) -> Option<SemaDiagnostic> {
        match self.solve_bound(env, target_ty, bound, 0) {
            SolveResult::Proven => None,
            SolveResult::RecursionLimit => Some(SemaDiagnostic {
                code: "E0275",
                message: format!(
                    "Overflow evaluating the requirement `{}: {}` (recursion limit {})",
                    format_ty(self.table, target_ty),
                    format_bound(self.table, bound),
                    MAX_RECURSION_DEPTH
                ),
                span,
                labels: Vec::new(),
                help: Some(format!(
                    "consider breaking the recursive trait bound cycle (limit is {})",
                    MAX_RECURSION_DEPTH
                )),
                fix: None,
            }),
            SolveResult::Failed(reason) => Some(SemaDiagnostic {
                code: "E0277",
                message: format!(
                    "The trait bound `{}: {}` is not satisfied",
                    format_ty(self.table, target_ty),
                    format_bound(self.table, bound)
                ),
                span,
                labels: Vec::new(),
                help: Some(reason),
                fix: None,
            }),
        }
    }

    /// Evaluates whether `target_ty` satisfies `bound` under `env` starting at `depth`.
    pub fn solve_bound(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        bound: &TraitBoundSpec,
        depth: usize,
    ) -> SolveResult {
        if bound.is_maybe && strip_trait_path(self.table.symbols.resolve(bound.trait_name)) == "Sized" {
            return SolveResult::Proven;
        }
        if bound.is_negative {
            let mut pos = bound.clone();
            pos.is_negative = false;
            return match self.solve_bound(env, target_ty, &pos, depth) {
                SolveResult::Proven => SolveResult::Failed(format!(
                    "`{}` unexpectedly implements `{}`",
                    format_ty(self.table, target_ty),
                    self.table.symbols.resolve(bound.trait_name)
                )),
                SolveResult::Failed(_) => SolveResult::Proven,
                SolveResult::RecursionLimit => SolveResult::RecursionLimit,
            };
        }
        self.solve_trait(
            env,
            target_ty,
            bound.trait_name,
            &bound.type_args,
            &bound.assoc_bindings,
            depth,
        )
    }

    /// Evaluates whether `target_ty: trait_name<trait_args, assoc_bindings>` holds under `env`.
    pub fn solve_trait(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> SolveResult {
        if depth >= MAX_RECURSION_DEPTH {
            return SolveResult::RecursionLimit;
        }

        // Normalize associated projections before goal lookup when possible.
        let norm_target = if target_ty.is_assoc_proj() {
            match projection::try_normalize_type(self, env, target_ty) {
                Ok(t) => t,
                Err(diag) => {
                    return if diag.code == "E0275" {
                        SolveResult::RecursionLimit
                    } else {
                        SolveResult::Failed(diag.message)
                    };
                }
            }
        } else {
            target_ty
        };

        let key = GoalKey {
            trait_name,
            target_ty: norm_target,
            trait_args: trait_args.to_vec(),
            assoc_bindings: assoc_bindings.iter().map(|ab| (ab.name, ab.ty)).collect(),
        };

        let env_is_empty = env_has_no_assumptions(self.table, env, norm_target);
        if env_is_empty {
            if let Some(cached) = self.global_memo.get(&key) {
                return cached.clone();
            }
        }

        let res = self.solve_trait_uncached(
            env,
            norm_target,
            trait_name,
            trait_args,
            assoc_bindings,
            depth,
        );

        // Cache only definitive outcomes in the empty-environment table so generic `ParamEnv`
        // assumptions never leak across unrelated contexts.
        if env_is_empty && !matches!(res, SolveResult::RecursionLimit) {
            self.global_memo.insert(key, res.clone());
        }
        res
    }

    fn solve_trait_uncached(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> SolveResult {
        if depth >= MAX_RECURSION_DEPTH {
            return SolveResult::RecursionLimit;
        }

        // 1. Check `ParamEnv` assumptions and supertrait entailment (`Ord -> Eq + PartialOrd + PartialEq`, etc.).
        if self.check_param_env_with_supertraits(env, target_ty, trait_name, trait_args, assoc_bindings) {
            return SolveResult::Proven;
        }

        // 2. Check opaque `impl Trait` bounds (`TypeId::impl_trait`).
        if let Some(it_meta) = self.table.cold.find_impl_trait_by_type(target_ty) {
            if let Some(resolved) = it_meta.resolved_ty {
                return self.solve_trait(
                    env,
                    resolved,
                    trait_name,
                    trait_args,
                    assoc_bindings,
                    depth + 1,
                );
            }
            for b in &it_meta.bounds {
                if !b.is_negative
                    && !b.is_maybe
                    && self.bound_entails(b.trait_name, &b.type_args, trait_name, trait_args)
                    && self.assoc_bindings_match_spec(&b.assoc_bindings, assoc_bindings)
                {
                    return SolveResult::Proven;
                }
            }
        }

        // 2b. Check dynamic trait object (`TypeId::dyn_trait`) primary trait, supertraits, and auto bounds.
        if let Some(dyn_idx) = target_ty.dyn_trait_idx() {
            if let Some(spec) = self.table.cold.pools().dyn_traits.get(dyn_idx as usize) {
                if self.bound_entails(spec.trait_name, &spec.trait_args, trait_name, trait_args)
                    && self.assoc_bindings_match_spec(&spec.assoc_bindings, assoc_bindings)
                {
                    return SolveResult::Proven;
                }
                for &ab in &spec.auto_bounds {
                    if self.bound_entails(ab, &[], trait_name, trait_args)
                        && assoc_bindings.is_empty()
                    {
                        return SolveResult::Proven;
                    }
                }
            }
        }

        // 2c. Built-in `Future` implementation for `FutureStateMachine`.
        if let Some(machine_idx) = target_ty.future_sm_idx() {
            let canon = strip_trait_path(self.table.symbols.resolve(trait_name));
            if canon == "Future" && trait_args.is_empty() {
                if let Some(meta) = self.table.cold.pools().async_machines.get(machine_idx as usize) {
                    for ab in assoc_bindings {
                        if self.table.symbols.resolve(ab.name) == "Output"
                            && ab.ty != meta.output_ty
                            && !matches!(ab.ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
                            && !matches!(meta.output_ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
                        {
                            return SolveResult::Failed(format!(
                                "future output type mismatch: expected `{}`, found `{}`",
                                format_ty(self.table, ab.ty),
                                format_ty(self.table, meta.output_ty)
                            ));
                        }
                    }
                }
                return SolveResult::Proven;
            }
        }

        // 3. Delegate core markers (`Sized`, `Copy`, `Clone`, `Send`, `Sync`) to `auto_traits`.
        if let Some(marker) = classify_marker_trait(self.table, trait_name) {
            if !self.has_custom_required_methods(trait_name) {
                match eval_marker_with_impls(self.table, self.impls, env, marker, target_ty, depth) {
                    AutoTraitOutcome::Satisfied => {
                        // Also check any explicit generic impl predicates if a matching generic impl exists.
                        if self.explicit_marker_impl_needs_where_check(target_ty, trait_name) {
                            return self.search_impl_candidates(
                                env,
                                target_ty,
                                trait_name,
                                trait_args,
                                assoc_bindings,
                                depth,
                            );
                        }
                        return SolveResult::Proven;
                    }
                    AutoTraitOutcome::RecursionLimit => return SolveResult::RecursionLimit,
                    AutoTraitOutcome::Unsatisfied(reason) => {
                        // Fall through to check generic/conditional explicit impls (e.g., `impl<T: Clone> Clone for Wrapper<T>`).
                        let cand = self.search_impl_candidates(
                            env,
                            target_ty,
                            trait_name,
                            trait_args,
                            assoc_bindings,
                            depth,
                        );
                        if matches!(cand, SolveResult::Proven | SolveResult::RecursionLimit) {
                            return cand;
                        }
                        return SolveResult::Failed(reason);
                    }
                }
            }
        }

        // 4. Built-in callable traits (`Fn`, `FnMut`, `FnOnce`) for closures and function pointers.
        if !self.has_custom_required_methods(trait_name) {
            if let Some(callable_res) = self.check_builtin_callable_trait(
                target_ty,
                trait_name,
                trait_args,
                assoc_bindings,
            ) {
                return callable_res;
            }
        }

        // 5. Built-in standard library traits for primitive and built-in container types.
        if trait_args.is_empty() {
            let canon = strip_trait_path(self.table.symbols.resolve(trait_name));
            if let Some(out) = super::std_traits::check_std_trait_goal(
                self.table,
                self.impls,
                target_ty,
                canon,
                assoc_bindings,
            ) {
                return match out {
                    super::std_traits::StdTraitOutcome::Proven => SolveResult::Proven,
                    super::std_traits::StdTraitOutcome::Failed(msg) => SolveResult::Failed(msg),
                    super::std_traits::StdTraitOutcome::CheckInner(inner_ty) => {
                        self.solve_trait(env, inner_ty, trait_name, &[], &[], depth + 1)
                    }
                };
            }
        }
        if !self.has_custom_required_methods(trait_name) {
            if let Some(builtin_res) = self.check_builtin_std_trait(
                env,
                target_ty,
                trait_name,
                trait_args,
                assoc_bindings,
                depth,
            ) {
                return builtin_res;
            }
        }

        // 5. Search user-defined explicit/generic `impl` candidates.
        self.search_impl_candidates(
            env,
            target_ty,
            trait_name,
            trait_args,
            assoc_bindings,
            depth,
        )
    }

    fn explicit_marker_impl_needs_where_check(&self, target_ty: TypeId, trait_name: SymbolId) -> bool {
        self.impls.iter().any(|imp| {
            !imp.is_negative
                && imp.trait_name == trait_name
                && imp.target_ty == target_ty
                && (!imp.where_clauses.is_empty()
                    || imp.generic_params.iter().any(|g| !g.bounds.is_empty()))
        })
    }

    fn has_custom_required_methods(&self, trait_name: SymbolId) -> bool {
        if let Some(ext) = self.table.cold.find_trait_ext(TraitExtKey::Name(trait_name)) {
            if ext.methods.iter().any(|m| m.default_body_tokens.is_none()) {
                return true;
            }
        }
        self.table
            .traits
            .iter()
            .find(|t| t.name == trait_name)
            .is_some_and(|t| !t.required_methods.is_empty())
    }

    fn search_impl_candidates(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> SolveResult {
        let mut last_failure: Option<SolveResult> = None;
        let impl_len = self.impls.len();

        for idx in 0..impl_len {
            let imp = self.impls[idx].clone();
            if imp.trait_name != trait_name && !self.same_canonical_trait(imp.trait_name, trait_name) {
                continue;
            }
            if imp.trait_args.len() != trait_args.len() {
                continue;
            }
            let has_gen = imp
                .generic_params
                .iter()
                .any(|g| g.kind == GenericParamKind::Type);
            let mut unifier = TypeUnifier::new();
            if !unifier.unify_types(
                self.table,
                super::coherence::impl_head_target_ty(&imp),
                imp.target_name,
                has_gen,
                target_ty,
                SymbolId::NONE,
                false,
            ) {
                continue;
            }
            let mut args_ok = true;
            for (&pat, &conc) in imp.trait_args.iter().zip(trait_args.iter()) {
                if !unifier.unify_types(
                    self.table,
                    pat,
                    SymbolId::NONE,
                    has_gen,
                    conc,
                    SymbolId::NONE,
                    false,
                ) {
                    args_ok = false;
                    break;
                }
            }
            if !args_ok {
                continue;
            }
            if imp.is_negative {
                return SolveResult::Failed(format!(
                    "negative implementation `!{}` matches `{}`",
                    self.table.symbols.resolve(trait_name),
                    format_ty(self.table, target_ty)
                ));
            }

            let subst = unifier.resolve_left_subst(self.table, imp.generic_params);

            // Check `generic_params` inline bounds under `subst`.
            let mut pred_ok = SolveResult::Proven;
            for (gp_idx, gp) in imp.generic_params.iter().enumerate() {
                if gp.kind != GenericParamKind::Type {
                    continue;
                }
                let sub_target = if gp_idx == 0 {
                    subst.get(&TypeId::GENERIC_T).copied().unwrap_or(TypeId::GENERIC_T)
                } else {
                    TypeId::GENERIC_T
                };
                for b in &gp.bounds {
                    let sb = substitute_bound(self.table, b, &subst, Some(target_ty));
                    let r = self.solve_bound(env, sub_target, &sb, depth + 1);
                    if r != SolveResult::Proven {
                        pred_ok = r;
                        break;
                    }
                }
                if pred_ok != SolveResult::Proven {
                    break;
                }
            }

            // Check `where_clauses` under `subst`.
            if pred_ok == SolveResult::Proven {
                for wp in imp.where_clauses {
                    let wt = substitute_ty(self.table, wp.target_ty, &subst, Some(target_ty));
                    for b in &wp.bounds {
                        let sb = substitute_bound(self.table, b, &subst, Some(target_ty));
                        let r = self.solve_bound(env, wt, &sb, depth + 1);
                        if r != SolveResult::Proven {
                            pred_ok = r;
                            break;
                        }
                    }
                    if pred_ok != SolveResult::Proven {
                        break;
                    }
                }
            }

            if pred_ok == SolveResult::RecursionLimit {
                return SolveResult::RecursionLimit;
            }
            if pred_ok != SolveResult::Proven {
                last_failure = Some(pred_ok);
                continue;
            }

            // Verify requested associated type equality bindings (`Item = ExpectedTy`).
            if !assoc_bindings.is_empty()
                && !self.check_impl_assoc_bindings(env, &imp, &subst, target_ty, assoc_bindings, depth)
            {
                last_failure = Some(SolveResult::Failed(format!(
                    "associated type binding mismatch on `{}` for `{}`",
                    self.table.symbols.resolve(trait_name),
                    format_ty(self.table, target_ty)
                )));
                continue;
            }

            return SolveResult::Proven;
        }

        last_failure.unwrap_or_else(|| {
            SolveResult::Failed(format!(
                "no implementation of `{}` found for `{}`",
                self.table.symbols.resolve(trait_name),
                format_ty(self.table, target_ty)
            ))
        })
    }

    fn check_impl_assoc_bindings(
        &mut self,
        env: &ParamEnv,
        imp: &NormalizedImpl<'_>,
        subst: &HashMap<TypeId, TypeId>,
        self_ty: TypeId,
        required: &[AssocBindingSpec],
        depth: usize,
    ) -> bool {
        for req in required {
            let assigned = imp
                .assoc_types
                .iter()
                .find(|a| a.name == req.name)
                .and_then(|a| a.assigned_ty)
                .or_else(|| {
                    self.table
                        .cold
                        .find_trait_ext(TraitExtKey::Name(imp.trait_name))
                        .and_then(|td| {
                            td.assoc_types
                                .iter()
                                .find(|a| a.name == req.name)
                                .and_then(|a| a.default_ty)
                        })
                });
            let Some(raw_rhs) = assigned else {
                return false;
            };
            let inst = substitute_ty(self.table, raw_rhs, subst, Some(self_ty));
            let norm_rhs = projection::normalize_ty_depth(self, env, inst, depth + 1).unwrap_or(inst);
            let norm_req =
                projection::normalize_ty_depth(self, env, req.ty, depth + 1).unwrap_or(req.ty);
            if norm_rhs != norm_req {
                return false;
            }
        }
        true
    }

    fn check_param_env_with_supertraits(
        &self,
        env: &ParamEnv,
        target_ty: TypeId,
        req_trait: SymbolId,
        req_args: &[TypeId],
        req_assoc: &[AssocBindingSpec],
    ) -> bool {
        for b in env.assumed_bounds_for(self.table, target_ty) {
            if b.is_negative || b.is_maybe {
                continue;
            }
            if self.bound_entails(b.trait_name, &b.type_args, req_trait, req_args)
                && self.assoc_bindings_match_spec(&b.assoc_bindings, req_assoc)
            {
                return true;
            }
        }
        false
    }

    fn assoc_bindings_match_spec(
        &self,
        provided: &[AssocBindingSpec],
        required: &[AssocBindingSpec],
    ) -> bool {
        required.iter().all(|req| {
            provided
                .iter()
                .any(|p| p.name == req.name && p.ty == req.ty)
        })
    }

    fn bound_entails(
        &self,
        have_trait: SymbolId,
        have_args: &[TypeId],
        want_trait: SymbolId,
        want_args: &[TypeId],
    ) -> bool {
        if (have_trait == want_trait || self.same_canonical_trait(have_trait, want_trait))
            && have_args == want_args
        {
            return true;
        }
        let want_canon = strip_trait_path(self.table.symbols.resolve(want_trait));
        let mut queue: Vec<SymbolId> = vec![have_trait];
        let mut visited: HashSet<SymbolId> = HashSet::new();

        while let Some(cur) = queue.pop() {
            if !visited.insert(cur) {
                continue;
            }
            let cur_canon = strip_trait_path(self.table.symbols.resolve(cur));
            if cur == want_trait || cur_canon == want_canon {
                return want_args.is_empty();
            }
            // Built-in standard supertrait hierarchy.
            for &sup_name in builtin_supertraits(cur_canon) {
                if sup_name == want_canon {
                    return want_args.is_empty();
                }
                if let Some(sup_sym) = self.find_trait_symbol_by_canon(sup_name) {
                    queue.push(sup_sym);
                }
            }
            // User-declared supertraits from `AstColdMeta::trait_exts`.
            if let Some(tdef) = self.table.cold.find_trait_ext(TraitExtKey::Name(cur)) {
                for sup in &tdef.super_traits {
                    if !sup.is_negative && !sup.is_maybe {
                        queue.push(sup.trait_name);
                    }
                }
            }
        }
        false
    }

    fn find_trait_symbol_by_canon(&self, canon: &str) -> Option<SymbolId> {
        if let Some(t) = self
            .table
            .traits
            .iter()
            .find(|t| strip_trait_path(self.table.symbols.resolve(t.name)) == canon)
        {
            return Some(t.name);
        }
        let max_idx = self.table.traits.len().max(64) as u32;
        for idx in 0..max_idx {
            if let Some(ext) = self.table.cold.find_trait_ext(TraitExtKey::Index(idx)) {
                if strip_trait_path(self.table.symbols.resolve(ext.name)) == canon {
                    return Some(ext.name);
                }
            }
        }
        None
    }

    fn same_canonical_trait(&self, a: SymbolId, b: SymbolId) -> bool {
        if a == b {
            return true;
        }
        let sa = strip_trait_path(self.table.symbols.resolve(a));
        let sb = strip_trait_path(self.table.symbols.resolve(b));
        sa == sb && is_known_std_trait_name(sa)
    }

    fn check_builtin_std_trait(
        &mut self,
        env: &ParamEnv,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
        depth: usize,
    ) -> Option<SolveResult> {
        if !assoc_bindings.is_empty() || !trait_args.is_empty() {
            return None;
        }
        let canon = strip_trait_path(self.table.symbols.resolve(trait_name));
        if !matches!(
            canon,
            "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Default" | "Debug" | "Display" | "Hash"
        ) {
            return None;
        }

        // Scalar primitives
        if target_ty.is_integer()
            || matches!(
                target_ty,
                TypeId::BOOL
                    | TypeId::CHAR
                    | TypeId::UNIT
                    | TypeId::NEVER
                    | TypeId::ORDERING
                    | TypeId::STR
                    | TypeId::BYTES
            )
        {
            return Some(if canon == "Display" && matches!(target_ty, TypeId::BYTES | TypeId::UNIT) {
                SolveResult::Failed(format!(
                    "`{}` does not implement `Display`",
                    format_ty(self.table, target_ty)
                ))
            } else {
                SolveResult::Proven
            });
        }

        if target_ty.is_float() {
            return Some(match canon {
                "PartialEq" | "PartialOrd" | "Default" | "Debug" | "Display" => SolveResult::Proven,
                _ => SolveResult::Failed(format!(
                    "floating-point type `{}` does not implement `{}` (NaN violates total equivalence/order)",
                    format_ty(self.table, target_ty),
                    canon
                )),
            });
        }

        if target_ty == TypeId::STRING {
            return Some(SolveResult::Proven);
        }

        if let Some(tmeta) = target_ty.tuple_idx().and_then(|i| self.table.cold.tuple_meta(i)) {
            if canon == "Display" {
                return Some(SolveResult::Failed("tuples do not implement `Display`".to_string()));
            }
            for &elem in &tmeta.elem_types {
                let res = self.solve_trait(env, elem, trait_name, &[], &[], depth + 1);
                if res != SolveResult::Proven {
                    return Some(res);
                }
            }
            return Some(SolveResult::Proven);
        }

        if let Some(bk) = target_ty.borrow_kind() {
            let inner = target_ty.strip_one_ref();
            if inner != target_ty {
                if canon == "Default" {
                    return Some(SolveResult::Failed(format!(
                        "reference `{}` does not implement `Default`",
                        format_ty(self.table, target_ty)
                    )));
                }
                let _ = bk;
                return Some(self.solve_trait(env, inner, trait_name, &[], &[], depth + 1));
            }
        }

        match target_ty.classify() {
            TypeKind::Vec(elem) => {
                if canon == "Default" {
                    return Some(SolveResult::Proven);
                }
                if canon == "Display" {
                    return Some(SolveResult::Failed("`Vec<T>` does not implement `Display`".to_string()));
                }
                Some(self.solve_trait(env, elem, trait_name, &[], &[], depth + 1))
            }
            TypeKind::ArrayI32(_) => Some(if canon == "Display" {
                SolveResult::Failed("arrays do not implement `Display`".to_string())
            } else {
                SolveResult::Proven
            }),
            TypeKind::Array(elem, len) => {
                if canon == "Display" {
                    return Some(SolveResult::Failed("arrays do not implement `Display`".to_string()));
                }
                if canon == "Default" && len > 32 {
                    return Some(SolveResult::Failed("array longer than 32 elements".to_string()));
                }
                Some(self.solve_trait(env, elem, trait_name, &[], &[], depth + 1))
            }
            TypeKind::Map(_, _) if canon == "Default" => Some(SolveResult::Proven),
            TypeKind::RawPtr { .. }
                if matches!(canon, "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Debug" | "Hash") =>
            {
                Some(SolveResult::Proven)
            }
            _ => None,
        }
    }

    fn check_builtin_callable_trait(
        &self,
        target_ty: TypeId,
        trait_name: SymbolId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
    ) -> Option<SolveResult> {
        let canon = strip_trait_path(self.table.symbols.resolve(trait_name));
        if !matches!(canon, "Fn" | "FnMut" | "FnOnce") {
            return None;
        }
        if let Some(cidx) = target_ty.closure_idx() {
            let cmeta = self.table.cold.closure_meta(cidx)?;
            let kind_ok = match canon {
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
                return Some(SolveResult::Failed(format!(
                    "closure only implements `{}` and cannot satisfy `{}`",
                    match cmeta.fn_kind {
                        crate::core::cold_meta::ClosureFnKind::Fn => "Fn",
                        crate::core::cold_meta::ClosureFnKind::FnMut => "FnMut",
                        crate::core::cold_meta::ClosureFnKind::FnOnce => "FnOnce",
                    },
                    canon
                )));
            }
            return Some(self.check_callable_sig_args(
                &cmeta.param_types,
                cmeta.return_ty,
                trait_args,
                assoc_bindings,
            ));
        }
        if let Some(fp_idx) = target_ty.fn_ptr_idx() {
            let sig = self.table.cold.fn_ptr_sig(fp_idx)?;
            return Some(self.check_callable_sig_args(
                &sig.param_types,
                sig.return_ty,
                trait_args,
                assoc_bindings,
            ));
        }
        None
    }

    fn check_callable_sig_args(
        &self,
        param_types: &[TypeId],
        return_ty: TypeId,
        trait_args: &[TypeId],
        assoc_bindings: &[AssocBindingSpec],
    ) -> SolveResult {
        if let Some(&arg_ty) = trait_args.first() {
            let expected_params: Vec<TypeId> = if let Some(tmeta) =
                arg_ty.tuple_idx().and_then(|i| self.table.cold.tuple_meta(i))
            {
                tmeta.elem_types.clone()
            } else {
                trait_args.to_vec()
            };
            if expected_params.len() != param_types.len() {
                return SolveResult::Failed(format!(
                    "callable signature expects {} parameter(s), found {}",
                    param_types.len(),
                    expected_params.len()
                ));
            }
            for (&actual, &exp) in param_types.iter().zip(expected_params.iter()) {
                if actual != exp
                    && !matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T)
                    && !matches!(exp, TypeId::UNKNOWN | TypeId::GENERIC_T)
                {
                    return SolveResult::Failed(format!(
                        "callable parameter type mismatch: expected `{}`, found `{}`",
                        format_ty(self.table, exp),
                        format_ty(self.table, actual)
                    ));
                }
            }
        }
        for ab in assoc_bindings {
            if self.table.symbols.resolve(ab.name) == "Output"
                && ab.ty != return_ty
                && !matches!(ab.ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
                && !matches!(return_ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
            {
                return SolveResult::Failed(format!(
                    "callable return type mismatch: expected `{}`, found `{}`",
                    format_ty(self.table, ab.ty),
                    format_ty(self.table, return_ty)
                ));
            }
        }
        SolveResult::Proven
    }
}

fn builtin_supertraits(canon: &str) -> &'static [&'static str] {
    match canon {
        "Ord" => &["Eq", "PartialOrd", "PartialEq"],
        "PartialOrd" => &["PartialEq"],
        "Eq" => &["PartialEq"],
        "Copy" => &["Clone"],
        "Error" => &["Debug", "Display"],
        "Fn" => &["FnMut", "FnOnce"],
        "FnMut" => &["FnOnce"],
        _ => &[],
    }
}

fn is_known_std_trait_name(name: &str) -> bool {
    matches!(
        name,
        "Sized"
            | "Copy"
            | "Clone"
            | "Send"
            | "Sync"
            | "Drop"
            | "PartialEq"
            | "Eq"
            | "PartialOrd"
            | "Ord"
            | "Default"
            | "Debug"
            | "Display"
            | "Hash"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "Add"
            | "Sub" | "Mul" | "Div" | "Rem" | "Index" | "IndexMut" | "Deref" | "DerefMut"
            | "Iterator" | "Future" | "Error" | "UnwindSafe" | "RefUnwindSafe" | "From"
            | "Into"
    )
}

fn env_has_no_assumptions(table: &AstTable, env: &ParamEnv, ty: TypeId) -> bool {
    !env.is_generic_param(table, ty) && env.assumed_bounds_for(table, ty).is_empty()
}

fn format_bound(table: &AstTable, bound: &TraitBoundSpec) -> String {
    let mut out = String::new();
    if bound.is_maybe {
        out.push('?');
    }
    if bound.is_negative {
        out.push('!');
    }
    out.push_str(table.symbols.resolve(bound.trait_name));
    if !bound.type_args.is_empty() || !bound.assoc_bindings.is_empty() {
        out.push('<');
        let mut parts: Vec<String> = bound.type_args.iter().map(|&t| format_ty(table, t)).collect();
        for ab in &bound.assoc_bindings {
            parts.push(format!(
                "{} = {}",
                table.symbols.resolve(ab.name),
                format_ty(table, ab.ty)
            ));
        }
        out.push_str(&parts.join(", "));
        out.push('>');
    }
    out
}

/// Resolves `<ty as Future>::Output` for built-in state machines, `impl Future`, `dyn Future`,
/// or explicit `impl Future for Ty` blocks without emitting diagnostics.
pub(in crate::sema) fn resolve_future_output_ty(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    if let Some(out_ty) = projection::resolve_builtin_future_output_ty(table, ty) {
        return Some(out_ty);
    }
    let impls = super::collect_normalized_impls(table);
    let mut solver = TraitSolver::new(table, &impls);
    let env = ParamEnv::empty();
    for imp in &impls {
        if imp.is_negative || strip_trait_path(table.symbols.resolve(imp.trait_name)) != "Future" {
            continue;
        }
        let mut unifier = TypeUnifier::new();
        let has_gen = imp.generic_params.iter().any(|g| g.kind == GenericParamKind::Type);
        if !unifier.unify_types(
            table,
            super::coherence::impl_head_target_ty(imp),
            imp.target_name,
            has_gen,
            ty,
            SymbolId::NONE,
            false,
        ) {
            continue;
        }
        if let Some(raw_out) = imp
            .assoc_types
            .iter()
            .find(|a| table.symbols.resolve(a.name) == "Output")
            .and_then(|a| a.assigned_ty)
        {
            let subst = unifier.resolve_left_subst(table, imp.generic_params);
            let inst = substitute_ty(table, raw_out, &subst, Some(ty));
            return Some(projection::normalize_type_with_solver(&mut solver, &env, inst));
        }
    }
    None
}

/// Verifies that `ty` implements `Future` and returns its resolved `Output` type.
pub(in crate::sema) fn verify_future_trait_and_output(
    table: &AstTable,
    ty: TypeId,
) -> Result<TypeId, String> {
    if matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return Ok(TypeId::UNKNOWN);
    }
    if let Some(out) = projection::resolve_builtin_future_output_ty(table, ty) {
        return Ok(out);
    }
    if let Some(it) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = it.resolved_ty {
            return verify_future_trait_and_output(table, resolved);
        }
        let has_fut = it.bounds.iter().any(|b| {
            !b.is_negative && !b.is_maybe && strip_trait_path(table.symbols.resolve(b.trait_name)) == "Future"
        });
        return if has_fut {
            Ok(TypeId::UNKNOWN)
        } else {
            Err(format!("opaque type `{}` does not implement `Future`", format_ty(table, ty)))
        };
    }
    if let Some(didx) = ty.dyn_trait_idx() {
        let is_dyn_fut = table.cold.pools().dyn_traits.get(didx as usize).is_some_and(|s| {
            strip_trait_path(table.symbols.resolve(s.trait_name)) == "Future"
        });
        return if is_dyn_fut {
            Ok(TypeId::UNKNOWN)
        } else {
            Err(format!("trait object `{}` does not implement `Future`", format_ty(table, ty)))
        };
    }
    let impls = super::collect_normalized_impls(table);
    let mut solver = TraitSolver::new(table, &impls);
    let fut_sym = solver.find_trait_symbol_by_canon("Future").or_else(|| {
        impls
            .iter()
            .find(|i| strip_trait_path(table.symbols.resolve(i.trait_name)) == "Future")
            .map(|i| i.trait_name)
    });
    let Some(fut_trait) = fut_sym else {
        return Err(format!("`{}` is not a `Future`", format_ty(table, ty)));
    };
    let env = ParamEnv::empty();
    let norm_ty = projection::normalize_type_with_solver(&mut solver, &env, ty);
    match solver.solve_trait(&env, norm_ty, fut_trait, &[], &[], 0) {
        SolveResult::Proven => Ok(resolve_future_output_ty(table, norm_ty).unwrap_or(TypeId::UNKNOWN)),
        SolveResult::Failed(reason) => Err(reason),
        SolveResult::RecursionLimit => Err(format!("overflow evaluating whether `{}` implements `Future`", format_ty(table, ty))),
    }
}
