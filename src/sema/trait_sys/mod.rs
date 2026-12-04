//! # DP3 `sema::trait_sys` — Coherence, Tabled Trait Solver, Projection Normalization, and Auto Traits
//!
//! Boundary invariant: depends solely on `super::diagnostic` and `crate::core`
//! (never imports `syntax`, `mir`, `borrow`, `ownership`, `call_check`, or `expr_check`).

pub mod auto_traits;
pub mod coherence;
pub mod gat;
pub mod hrtb;
pub mod object_safety;
pub mod projection;
pub mod solver;
pub(in crate::sema) mod std_traits;

pub(in crate::sema) use solver::{resolve_future_output_ty, verify_future_trait_and_output};
pub(in crate::sema) use std_traits::{
    infer_std_call_ty, is_std_builtin_callee, is_std_rt_enabled,
};

pub(in crate::sema) fn verify_std_closure_call_bounds(
    table: &AstTable,
    cname: &str,
    arg_tys: &[Option<TypeId>],
    call_span: Span,
    diags: &mut Vec<SemaDiagnostic>,
) {
    std_traits::verify_std_closure_call_bounds_with(
        table,
        cname,
        arg_tys,
        call_span,
        &mut |ty| match auto_traits::satisfies_marker(
            table,
            &ParamEnv::empty(),
            auto_traits::AutoTraitKind::Send,
            ty,
        ) {
            auto_traits::AutoTraitOutcome::Unsatisfied(reason) => Err(reason),
            _ => Ok(()),
        },
        diags,
    );
}

use crate::core::cold_meta::{TraitExtKey, ColdEntryUpdate};
use super::diagnostic::{DiagnosticLabel, SemaDiagnostic, SemaReport};
use crate::core::cold_meta::{
    AssocTypeSpec, FnTraitBoundsMeta, GenericParamKind, GenericParamSpec, TraitBoundSpec,
    TraitDefExt, WherePredicateSpec,
};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Default maximum recursion depth for tabled trait and projection evaluation (`E0275`).
pub const MAX_RECURSION_DEPTH: usize = 64;

/// Unified view combining legacy `TraitImplDef` with extended `TraitImplExt` cold metadata.
#[derive(Debug, Clone)]
pub(super) struct NormalizedImpl<'a> {
    pub trait_name: SymbolId,
    pub trait_args: Vec<TypeId>,
    pub target_ty: TypeId,
    pub target_name: SymbolId,
    pub generic_params: &'a [GenericParamSpec],
    pub where_clauses: &'a [WherePredicateSpec],
    pub assoc_types: &'a [AssocTypeSpec],
    pub implemented_methods: &'a [SymbolId],
    pub is_negative: bool,
    pub is_imported_from_extern: bool,
    pub span: Span,
}

/// Assumption environment extracted from generic parameters and `where` clauses.
#[derive(Debug, Default, Clone)]
pub struct ParamEnv {
    assumed_by_ty: Vec<(TypeId, TraitBoundSpec)>,
    assumed_by_name: Vec<(SymbolId, TraitBoundSpec)>,
    unsized_tys: HashSet<TypeId>,
    unsized_names: HashSet<SymbolId>,
    generic_tys: HashSet<TypeId>,
    generic_names: HashSet<SymbolId>,
}

impl ParamEnv {
    /// Creates an empty parameter environment with no ambient trait assumptions.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a parameter environment from a function's generic parameters and `where` clauses.
    pub fn from_fn_bounds(table: &AstTable, meta: &FnTraitBoundsMeta) -> Self {
        Self::from_generic_and_where(table, &meta.generic_params, &meta.where_clauses)
    }

    /// Builds a parameter environment from an extended trait declaration.
    pub fn from_trait_ext(table: &AstTable, tdef: &TraitDefExt) -> Self {
        let mut env = Self::from_generic_and_where(table, &tdef.generic_params, &tdef.where_clauses);
        env.generic_tys.insert(TypeId::SELF_TYPE);
        for sup in &tdef.super_traits {
            if sup.is_maybe && strip_trait_path(table.symbols.resolve(sup.trait_name)) == "Sized" {
                env.unsized_tys.insert(TypeId::SELF_TYPE);
            } else {
                env.add_assumption(TypeId::SELF_TYPE, sup.clone());
            }
        }
        env
    }

    pub(super) fn from_generic_and_where(
        _table: &AstTable,
        generic_params: &[GenericParamSpec],
        where_clauses: &[WherePredicateSpec],
    ) -> Self {
        let mut env = Self::empty();
        for (idx, gp) in generic_params.iter().enumerate() {
            if gp.kind != GenericParamKind::Type {
                continue;
            }
            env.generic_names.insert(gp.name);
            if idx == 0 {
                env.generic_tys.insert(TypeId::GENERIC_T);
            }
            if gp.is_maybe_unsized {
                env.unsized_names.insert(gp.name);
                if idx == 0 {
                    env.unsized_tys.insert(TypeId::GENERIC_T);
                }
            }
            for b in &gp.bounds {
                env.assumed_by_name.push((gp.name, b.clone()));
                if idx == 0 {
                    env.assumed_by_ty.push((TypeId::GENERIC_T, b.clone()));
                }
            }
        }
        for wp in where_clauses {
            let is_symbolic = wp.target_ty == TypeId::UNKNOWN
                || env.is_generic_param(_table, wp.target_ty)
                || contains_generic_or_self(_table, wp.target_ty, &env.generic_names);
            if !is_symbolic {
                continue;
            }
            if wp.target_name != SymbolId::NONE {
                for b in &wp.bounds {
                    env.assumed_by_name.push((wp.target_name, b.clone()));
                }
            }
            if wp.target_ty != TypeId::UNKNOWN {
                for b in &wp.bounds {
                    env.assumed_by_ty.push((wp.target_ty, b.clone()));
                }
            }
        }
        env
    }

    /// Adds an assumed `ty: bound` obligation into the parameter environment.
    pub fn add_assumption(&mut self, ty: TypeId, bound: TraitBoundSpec) {
        self.assumed_by_ty.push((ty, bound));
    }

    /// Returns `true` if `ty` has an explicit `?Sized` relaxation in this environment.
    pub fn is_maybe_unsized(&self, table: &AstTable, ty: TypeId) -> bool {
        if self.unsized_tys.contains(&ty) {
            return true;
        }
        if let Some(sym) = generic_param_symbol_of(table, ty) {
            if self.unsized_names.contains(&sym) {
                return true;
            }
        }
        self.assumed_by_ty.iter().any(|(t, b)| {
            *t == ty && b.is_maybe && strip_trait_path(table.symbols.resolve(b.trait_name)) == "Sized"
        })
    }

    /// Returns `true` if `ty` represents a generic type parameter in this environment.
    pub fn is_generic_param(&self, table: &AstTable, ty: TypeId) -> bool {
        if ty == TypeId::GENERIC_T || ty.is_self_type() || self.generic_tys.contains(&ty) {
            return true;
        }
        generic_param_symbol_of(table, ty).is_some_and(|s| self.generic_names.contains(&s))
    }

    pub(super) fn assumed_bounds_for<'a>(
        &'a self,
        table: &AstTable,
        ty: TypeId,
    ) -> Vec<&'a TraitBoundSpec> {
        let mut out = Vec::new();
        let query_proj = table.cold.find_assoc_proj_by_type(ty);
        for (t, b) in &self.assumed_by_ty {
            let matches_proj = if let (Some(qp), Some(ap)) =
                (query_proj, table.cold.find_assoc_proj_by_type(*t))
            {
                qp.self_ty == ap.self_ty
                    && qp.assoc_name == ap.assoc_name
                    && (qp.trait_name == ap.trait_name
                        || qp.trait_name.is_none()
                        || ap.trait_name.is_none())
            } else {
                false
            };
            if *t == ty || matches_proj {
                out.push(b);
            }
        }
        if let Some(sym) = generic_param_symbol_of(table, ty) {
            for (s, b) in &self.assumed_by_name {
                if *s == sym && !out.contains(&b) {
                    out.push(b);
                }
            }
        } else if ty == TypeId::GENERIC_T {
            if let Some(first_name) = self.generic_names.iter().next().copied() {
                for (s, b) in &self.assumed_by_name {
                    if *s == first_name && !out.contains(&b) {
                        out.push(b);
                    }
                }
            }
        }
        out
    }
}

#[inline]
pub(super) fn strip_trait_path(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

#[inline]
pub(super) fn generic_param_symbol_of(_table: &AstTable, _ty: TypeId) -> Option<SymbolId> {
    None
}

fn contains_generic_or_self(
    table: &AstTable,
    ty: TypeId,
    generic_names: &HashSet<SymbolId>,
) -> bool {
    contains_generic_depth(table, ty, generic_names, 0)
}

fn contains_generic_depth(
    table: &AstTable,
    ty: TypeId,
    generic_names: &HashSet<SymbolId>,
    depth: usize,
) -> bool {
    if depth >= 32 {
        return false;
    }
    if ty == TypeId::GENERIC_T || ty.is_self_type() || ty.is_impl_trait() {
        return true;
    }
    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        return contains_generic_depth(table, ap.self_ty, generic_names, depth + 1)
            || ap
                .trait_args
                .iter()
                .any(|&a| contains_generic_depth(table, a, generic_names, depth + 1));
    }
    if let Some(_) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            return contains_generic_depth(table, inner, generic_names, depth + 1);
        }
    }
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return contains_generic_depth(table, pin_inner, generic_names, depth + 1);
    }
    match ty.classify() {
        TypeKind::Vec(e) | TypeKind::Array(e, _) | TypeKind::RawPtr { inner: e, .. } => {
            contains_generic_depth(table, e, generic_names, depth + 1)
        }
        TypeKind::Map(k, v) => {
            contains_generic_depth(table, k, generic_names, depth + 1)
                || contains_generic_depth(table, v, generic_names, depth + 1)
        }
        _ => false,
    }
}

pub(super) fn resolve_named_type(table: &AstTable, sym: SymbolId) -> TypeId {
    if sym == SymbolId::NONE {
        return TypeId::UNKNOWN;
    }
    resolve_type_by_name_str(table, table.symbols.resolve(sym))
}

pub(super) fn resolve_type_by_name_str(table: &AstTable, name: &str) -> TypeId {
    match name {
        "()" => return TypeId::UNIT,
        "!" => return TypeId::NEVER,
        "i8" => return TypeId::I8,
        "i16" => return TypeId::I16,
        "i32" => return TypeId::I32,
        "i64" => return TypeId::I64,
        "isize" => return TypeId::ISIZE,
        "u8" => return TypeId::U8,
        "u16" => return TypeId::U16,
        "u32" => return TypeId::U32,
        "u64" => return TypeId::U64,
        "usize" => return TypeId::USIZE,
        "f32" => return TypeId::F32,
        "f64" => return TypeId::F64,
        "bool" => return TypeId::BOOL,
        "char" => return TypeId::CHAR,
        "str" | "&str" => return TypeId::STR,
        "&[u8]" => return TypeId::BYTES,
        "String" => return TypeId::STRING,
        "AtomicBool" => return TypeId::ATOMIC_BOOL,
        "AtomicI32" => return TypeId::ATOMIC_I32,
        "AtomicU32" => return TypeId::ATOMIC_U32,
        "AtomicI64" => return TypeId::ATOMIC_I64,
        "AtomicU64" => return TypeId::ATOMIC_U64,
        "AtomicIsize" => return TypeId::ATOMIC_ISIZE,
        "AtomicUsize" => return TypeId::ATOMIC_USIZE,
        "Ordering" => return TypeId::ORDERING,
        "Waker" => return TypeId::WAKER,
        "Self" => return TypeId::SELF_TYPE,
        "T" => return TypeId::GENERIC_T,
        _ => {}
    }
    if let Some(sidx) = table
        .structs
        .iter()
        .position(|s| table.symbols.resolve(s.name) == name)
    {
        return TypeId::struct_type(sidx as u32);
    }
    if let Some(eidx) = table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == name)
    {
        return TypeId::enum_type(eidx as u32);
    }
    let mut uidx = 0usize;
    while let Some(u) = table.cold.union_def(uidx) {
        if table.symbols.resolve(u.name) == name {
            return TypeId::union_type(uidx as u32);
        }
        uidx += 1;
    }
    TypeId::UNKNOWN
}

pub(super) fn collect_normalized_impls(table: &AstTable) -> Vec<NormalizedImpl<'_>> {
    let mut out = Vec::with_capacity(table.trait_impls.len());
    let mut covered_ext_indices = HashSet::new();

    for (idx, imp) in table.trait_impls.iter().enumerate() {
        if let Some(ext) = table.cold.pools().trait_impl_exts.iter().find(|i| i.impl_idx == idx as u32) {
            covered_ext_indices.insert(ext.impl_idx);
            let target_ty = if ext.target_ty != TypeId::UNKNOWN {
                ext.target_ty
            } else {
                resolve_named_type(table, ext.target_name)
            };
            let target_name = if ext.target_name != SymbolId::NONE {
                ext.target_name
            } else {
                imp.struct_name
            };
            out.push(NormalizedImpl {
                trait_name: ext.trait_name,
                trait_args: ext.trait_args.clone(),
                target_ty,
                target_name,
                generic_params: &ext.generic_params,
                where_clauses: &ext.where_clauses,
                assoc_types: &ext.assoc_types,
                implemented_methods: &imp.implemented_methods,
                is_negative: ext.is_negative,
                is_imported_from_extern: false,
                span: ext.span,
            });
        } else {
            out.push(NormalizedImpl {
                trait_name: imp.trait_name,
                trait_args: Vec::new(),
                target_ty: resolve_named_type(table, imp.struct_name),
                target_name: imp.struct_name,
                generic_params: &[],
                where_clauses: &[],
                assoc_types: &[],
                implemented_methods: &imp.implemented_methods,
                is_negative: false,
                is_imported_from_extern: false,
                span: imp.span,
            });
        }
    }

    let mut extra_idx = table.trait_impls.len() as u32;
    let mut misses = 0u32;
    while misses < 16 {
        if let Some(ext) = table.cold.pools().trait_impl_exts.iter().find(|i| i.impl_idx == extra_idx) {
            misses = 0;
            if !covered_ext_indices.contains(&ext.impl_idx) {
                covered_ext_indices.insert(ext.impl_idx);
                let target_ty = if ext.target_ty != TypeId::UNKNOWN {
                    ext.target_ty
                } else {
                    resolve_named_type(table, ext.target_name)
                };
                let is_imported_from_extern = table.imports.iter().any(|imp| {
                    imp.item_name == Some(ext.trait_name) || imp.item_name == Some(ext.target_name)
                });
                out.push(NormalizedImpl {
                    trait_name: ext.trait_name,
                    trait_args: ext.trait_args.clone(),
                    target_ty,
                    target_name: ext.target_name,
                    generic_params: &ext.generic_params,
                    where_clauses: &ext.where_clauses,
                    assoc_types: &ext.assoc_types,
                    implemented_methods: &[],
                    is_negative: ext.is_negative,
                    is_imported_from_extern,
                    span: ext.span,
                });
            }
        } else {
            misses += 1;
        }
        extra_idx += 1;
    }

    out
}

/// Checks cold `TraitImplExt` metadata for an explicit `Drop` implementation on `struct_idx`.
pub(in crate::sema) fn struct_has_cold_drop_impl(table: &AstTable, struct_idx: usize) -> bool {
    let Some(sdef) = table.structs.get(struct_idx) else {
        return false;
    };
    let sty = TypeId::struct_type(struct_idx as u32);
    let max_idx = table.trait_impls.len().max(32) as u32;
    for idx in 0..max_idx {
        if let Some(ext) = table.cold.pools().trait_impl_exts.iter().find(|i| i.impl_idx == idx) {
            if !ext.is_negative
                && strip_trait_path(table.symbols.resolve(ext.trait_name)) == "Drop"
                && (ext.target_ty == sty || ext.target_name == sdef.name)
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn impl_list_has_drop(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    ty: TypeId,
) -> bool {
    if let TypeKind::Struct(sidx) = ty.classify() {
        if table.struct_has_drop(sidx) {
            return true;
        }
    }
    impls.iter().any(|imp| {
        !imp.is_negative
            && strip_trait_path(table.symbols.resolve(imp.trait_name)) == "Drop"
            && imp.target_ty == ty
    })
}

pub(super) fn has_explicit_drop_impl(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    ty: TypeId,
) -> bool {
    impls.iter().any(|imp| {
        !imp.is_negative
            && strip_trait_path(table.symbols.resolve(imp.trait_name)) == "Drop"
            && imp.target_ty == ty
    })
}

pub(super) fn substitute_ty(
    table: &AstTable,
    ty: TypeId,
    type_map: &HashMap<TypeId, TypeId>,
    self_ty: Option<TypeId>,
) -> TypeId {
    substitute_ty_depth(table, ty, type_map, self_ty, 0)
}

fn substitute_ty_depth(
    _table: &AstTable,
    ty: TypeId,
    type_map: &HashMap<TypeId, TypeId>,
    self_ty: Option<TypeId>,
    depth: usize,
) -> TypeId {
    if depth >= 128 {
        return ty;
    }
    if ty.is_self_type() {
        if let Some(s) = self_ty {
            return s;
        }
    }
    if let Some(&mapped) = type_map.get(&ty) {
        return mapped;
    }
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            let new_inner = substitute_ty_depth(_table, inner, type_map, self_ty, depth + 1);
            if new_inner != inner {
                return TypeId::ref_of_elem(new_inner, bk);
            }
        }
        return ty;
    }
    if let Some(pin_inner) = ty.pin_inner_ty() {
        let new_inner = substitute_ty_depth(_table, pin_inner, type_map, self_ty, depth + 1);
        return if new_inner != pin_inner {
            TypeId::pin_ty(new_inner)
        } else {
            ty
        };
    }
    match ty.classify() {
        TypeKind::RawPtr { inner, mutable } => {
            let new_inner = substitute_ty_depth(_table, inner, type_map, self_ty, depth + 1);
            if new_inner != inner {
                TypeId::raw_ptr_of(new_inner, mutable)
            } else {
                ty
            }
        }
        TypeKind::Vec(elem) => {
            let new_elem = substitute_ty_depth(_table, elem, type_map, self_ty, depth + 1);
            if new_elem != elem {
                TypeId::vec_of(new_elem)
            } else {
                ty
            }
        }
        TypeKind::Map(k, v) => {
            let nk = substitute_ty_depth(_table, k, type_map, self_ty, depth + 1);
            let nv = substitute_ty_depth(_table, v, type_map, self_ty, depth + 1);
            if nk != k || nv != v {
                TypeId::map_of(nk, nv)
            } else {
                ty
            }
        }
        TypeKind::Array(elem, len) => {
            let ne = substitute_ty_depth(_table, elem, type_map, self_ty, depth + 1);
            if ne != elem {
                TypeId::array_of(ne, len as u32)
            } else {
                ty
            }
        }
        _ => ty,
    }
}

pub(super) fn substitute_bound(
    table: &AstTable,
    bound: &TraitBoundSpec,
    type_map: &HashMap<TypeId, TypeId>,
    self_ty: Option<TypeId>,
) -> TraitBoundSpec {
    let mut cloned = bound.clone();
    for targ in &mut cloned.type_args {
        *targ = substitute_ty(table, *targ, type_map, self_ty);
    }
    for ab in &mut cloned.assoc_bindings {
        ab.ty = substitute_ty(table, ab.ty, type_map, self_ty);
    }
    cloned
}

/// Formats a `TypeId` cleanly for diagnostic output inside `trait_sys`.
pub(super) fn format_ty(table: &AstTable, ty: TypeId) -> String {
    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        let base = format_ty(table, ap.self_ty);
        let assoc = table.symbols.resolve(ap.assoc_name);
        let gat_suffix = if ap.gat_args.is_empty() {
            String::new()
        } else {
            let args: Vec<String> = ap.gat_args.iter().map(|&a| format_ty(table, a)).collect();
            format!("<{}>", args.join(", "))
        };
        if let Some(tr) = ap.trait_name {
            return format!("<{} as {}>::{}{}", base, table.symbols.resolve(tr), assoc, gat_suffix);
        }
        return format!("{}::{}{}", base, assoc, gat_suffix);
    }
    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        let parts: Vec<String> = tmeta.elem_types.iter().map(|&e| format_ty(table, e)).collect();
        return format!("({})", parts.join(", "));
    }
    if let Some(sig) = ty.fn_ptr_idx().and_then(|i| table.cold.fn_ptr_sig(i)) {
        let params: Vec<String> = sig.param_types.iter().map(|&p| format_ty(table, p)).collect();
        let pfx = if sig.is_unsafe { "unsafe fn" } else { "fn" };
        if sig.return_ty == TypeId::UNIT {
            return format!("{}({})", pfx, params.join(", "));
        }
        return format!("{}({}) -> {}", pfx, params.join(", "), format_ty(table, sig.return_ty));
    }
    if let Some(cidx) = ty.closure_idx() {
        return format!("[closure@{}]", cidx);
    }
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return format!("Pin<{}>", format_ty(table, pin_inner));
    }
    if let Some(m_idx) = ty.future_sm_idx() {
        if let Some(meta) = table.cold.pools().async_machines.get(m_idx as usize) {
            return format!("impl Future<Output = {}>", format_ty(table, meta.output_ty));
        }
        return format!("[async_future@{}]", m_idx);
    }
    if let Some(didx) = ty.dyn_trait_idx() {
        if let Some(spec) = table.cold.pools().dyn_traits.get(didx as usize) {
            return format_dyn_trait_spec(table, spec);
        }
    }
    table.format_type(ty)
}

pub(in crate::sema) fn format_dyn_trait_spec(
    table: &AstTable,
    spec: &crate::core::cold_meta::DynTraitSpec,
) -> String {
    let mut out = format!("dyn {}", table.symbols.resolve(spec.trait_name));
    if !spec.trait_args.is_empty() || !spec.assoc_bindings.is_empty() {
        out.push('<');
        let mut parts: Vec<String> = spec.trait_args.iter().map(|&t| format_ty(table, t)).collect();
        for ab in &spec.assoc_bindings {
            parts.push(format!(
                "{} = {}",
                table.symbols.resolve(ab.name),
                format_ty(table, ab.ty)
            ));
        }
        out.push_str(&parts.join(", "));
        out.push('>');
    }
    for &ab in &spec.auto_bounds {
        out.push_str(" + ");
        out.push_str(table.symbols.resolve(ab));
    }
    if let Some(lt) = spec.lifetime_bound {
        out.push_str(" + ");
        out.push_str(table.symbols.resolve(lt));
    }
    out
}

/// Verifies trait impl completeness (`E0046`), coherence (`E0117`/`E0210`/`E0119`),
/// `Drop` + `Copy` conflicts (`E0184`), and module-level bounds/projections (`E0275`/`E0277`).
pub fn verify_trait_impls(table: &AstTable) -> Vec<SemaDiagnostic> {
    let mut diags = Vec::new();
    let impls = collect_normalized_impls(table);
    verify_impl_completeness(table, &impls, &mut diags);
    coherence::check_coherence(table, &impls, &mut diags);
    auto_traits::check_copy_drop_conflicts(table, &impls, &mut diags);
    verify_module_bounds_and_projections(table, &impls, &mut diags);
    object_safety::verify_module_dyn_traits(table, &mut diags);
    diags
}

fn verify_impl_completeness(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    for imp in impls {
        if imp.is_negative || imp.is_imported_from_extern {
            continue;
        }
        let tname = table.symbols.resolve(imp.trait_name);
        let target_label = if imp.target_name != SymbolId::NONE {
            table.symbols.resolve(imp.target_name).to_string()
        } else {
            format_ty(table, imp.target_ty)
        };

        let trait_def = table.traits.iter().find(|t| t.name == imp.trait_name);
        let trait_ext = table.cold.find_trait_ext(TraitExtKey::Name(imp.trait_name));

        let mut missing_items: Vec<String> = Vec::new();
        let mut trait_span = trait_def.map(|t| t.name_span).or_else(|| trait_ext.map(|t| t.span));

        if let Some(ext) = trait_ext {
            trait_span = Some(ext.span);
            if !ext.methods.is_empty() {
                for m in &ext.methods {
                    if m.default_body_tokens.is_none()
                        && !imp.implemented_methods.contains(&m.name)
                    {
                        missing_items.push(table.symbols.resolve(m.name).to_string());
                    }
                }
            } else if let Some(tdef) = trait_def {
                for &req in &tdef.required_methods {
                    if !imp.implemented_methods.contains(&req) {
                        missing_items.push(table.symbols.resolve(req).to_string());
                    }
                }
            }
            for assoc in &ext.assoc_types {
                let provided = imp
                    .assoc_types
                    .iter()
                    .any(|a| a.name == assoc.name && a.assigned_ty.is_some());
                if !provided && assoc.default_ty.is_none() {
                    missing_items.push(format!("type {}", table.symbols.resolve(assoc.name)));
                }
            }
        } else if let Some(tdef) = trait_def {
            for &req in &tdef.required_methods {
                if !imp.implemented_methods.contains(&req) {
                    missing_items.push(table.symbols.resolve(req).to_string());
                }
            }
        }

        if !missing_items.is_empty() {
            let joined = missing_items.join("`, `");
            let mut labels = Vec::new();
            if let Some(tsp) = trait_span {
                labels.push(DiagnosticLabel {
                    span: tsp,
                    message: format!("trait `{}` requires `{}`", tname, joined),
                });
            }
            diags.push(SemaDiagnostic {
                code: "E0046",
                message: format!(
                    "Not all trait items implemented in `impl {} for {}`, missing: `{}`",
                    tname, target_label, joined
                ),
                span: imp.span,
                labels,
                help: Some(format!(
                    "implement missing item(s) `{}` inside `impl {} for {}`",
                    joined, tname, target_label
                )),
                fix: None,
            });
        }
    }
}

fn verify_module_bounds_and_projections(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    let mut solver = solver::TraitSolver::new(table, impls);

    // 0. Validate GAT arity/where obligations and HRTB Skolemized bounds across the module.
    gat::verify_module_gat_impls(
        &mut solver,
        impls,
        diags,
        &mut projection::normalize_type_with_solver,
    );
    hrtb::verify_module_hrtb_bounds(table, impls, &mut solver, diags);

    // 1. Validate concrete `where` obligations on functions and generic impl blocks.
    let fn_bound_limit = table.functions.len().max(64);
    for fn_idx in 0..fn_bound_limit {
        let Some(fb) = table.cold.fn_trait_bounds(fn_idx) else {
            continue;
        };
        let env = ParamEnv::from_fn_bounds(table, fb);
        for wp in &fb.where_clauses {
            if wp.target_ty != TypeId::UNKNOWN
                && !env.is_generic_param(table, wp.target_ty)
                && !wp.target_ty.is_self_type()
            {
                let norm_target = projection::normalize_type_with_solver(&mut solver, &env, wp.target_ty);
                for bound in &wp.bounds {
                    if let Some(diag) = solver.require_bound(&env, norm_target, bound, wp.span) {
                        diags.push(diag);
                    }
                }
            }
        }
    }

    // 2. Validate supertrait requirements and associated type bounds on TraitImplExt.
    for imp in impls {
        if imp.is_negative || imp.is_imported_from_extern {
            continue;
        }
        let env = ParamEnv::from_generic_and_where(table, imp.generic_params, imp.where_clauses);
        if let Some(tdef) = table.cold.find_trait_ext(TraitExtKey::Name(imp.trait_name)) {
            if !tdef.super_traits.is_empty()
                && imp.target_ty != TypeId::UNKNOWN
                && !imp.target_ty.is_self_type()
            {
                let norm_target = projection::normalize_type_with_solver(&mut solver, &env, imp.target_ty);
                for sup in &tdef.super_traits {
                    if sup.is_maybe {
                        continue;
                    }
                    if let Some(diag) = solver.require_bound(&env, norm_target, sup, imp.span) {
                        diags.push(diag);
                    }
                }
            }
            for assoc_decl in &tdef.assoc_types {
                if assoc_decl.bounds.is_empty() {
                    continue;
                }
                let assigned = imp
                    .assoc_types
                    .iter()
                    .find(|a| a.name == assoc_decl.name)
                    .and_then(|a| a.assigned_ty)
                    .or(assoc_decl.default_ty);
                let Some(actual_ty) = assigned else {
                    continue;
                };
                let norm_ty = projection::normalize_type_with_solver(&mut solver, &env, actual_ty);
                for bound in &assoc_decl.bounds {
                    if let Some(diag) = solver.require_bound(&env, norm_ty, bound, imp.span) {
                        diags.push(diag);
                    }
                }
            }
        }
    }

    // 3. Validate any interned `AssocProjMeta` entries that refer to concrete receiver types.
    let mut ap_idx = 0u32;
    while let Some(ap) = table.cold.find_assoc_proj_by_type(TypeId::assoc_proj(ap_idx)) {
        ap_idx += 1;
        if ap.self_ty == TypeId::UNKNOWN
            || ap.self_ty == TypeId::GENERIC_T
            || ap.self_ty.is_self_type()
        {
            continue;
        }
        let empty_env = ParamEnv::empty();
        if let Err(diag) = projection::resolve_assoc_proj_meta(&mut solver, &empty_env, ap) {
            diags.push(diag);
        }
    }

    // 4. Validate resolved concrete types of return-position `impl Trait` signatures.
    let mut it_idx = 0u32;
    while let Some(it) = table.cold.find_impl_trait_by_type(TypeId::impl_trait(it_idx)) {
        it_idx += 1;
        if !it.is_return_position {
            continue;
        }
        let Some(resolved_ty) = it.resolved_ty else {
            continue;
        };
        if resolved_ty == TypeId::UNKNOWN
            || resolved_ty == TypeId::GENERIC_T
            || resolved_ty.is_self_type()
            || resolved_ty.is_impl_trait()
        {
            continue;
        }
        let empty_env = ParamEnv::empty();
        let norm = projection::normalize_type_with_solver(&mut solver, &empty_env, resolved_ty);
        for bound in &it.bounds {
            if let Some(diag) = solver.require_bound(&empty_env, norm, bound, it.span) {
                diags.push(diag);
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
