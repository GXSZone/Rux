//! Trait coherence checking: RFC 2451 orphan rules (`E0117` / `E0210`),
//! conflicting implementation unification (`E0119`), and shared type unification.

use crate::core::cold_meta::{TraitExtKey};
use super::super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use super::{format_ty, strip_trait_path, NormalizedImpl};
use crate::core::cold_meta::{GenericParamKind, GenericParamSpec};
use crate::core::pod_ast::AstTable;
use crate::core::{SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Side tag isolating type variables between two unifying items (Alpha-renaming).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum UnifySide {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Term {
    Var(UnifySide, u32),
    Concrete(TypeId),
    Named(SymbolId),
}

/// Alpha-isolated structural type unifier with occurs check.
#[derive(Debug, Default)]
pub(super) struct TypeUnifier {
    bindings: HashMap<(UnifySide, u32), Term>,
}

impl TypeUnifier {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn resolve_left_subst(
        &self,
        table: &AstTable,
        generic_params: &[GenericParamSpec],
    ) -> HashMap<TypeId, TypeId> {
        let mut out = HashMap::new();
        for (idx, gp) in generic_params.iter().enumerate() {
            if gp.kind != GenericParamKind::Type {
                continue;
            }
            if let Some(ty) = self.extract_concrete_for_var(table, UnifySide::Left, idx as u32) {
                if idx == 0 {
                    out.insert(TypeId::GENERIC_T, ty);
                }
            }
        }
        if !out.contains_key(&TypeId::GENERIC_T) {
            if let Some(ty) = self.extract_concrete_for_var(table, UnifySide::Left, 0) {
                out.insert(TypeId::GENERIC_T, ty);
            }
        }
        out
    }

    fn extract_concrete_for_var(
        &self,
        table: &AstTable,
        side: UnifySide,
        var_id: u32,
    ) -> Option<TypeId> {
        let mut cur = Term::Var(side, var_id);
        for _ in 0..128 {
            match cur {
                Term::Var(s, id) => {
                    if let Some(&next) = self.bindings.get(&(s, id)) {
                        if next == cur {
                            return None;
                        }
                        cur = next;
                    } else {
                        return None;
                    }
                }
                Term::Concrete(ty) => return Some(self.instantiate_ty(table, ty, side, 0)),
                Term::Named(sym) => return Some(super::resolve_named_type(table, sym)),
            }
        }
        None
    }

    fn instantiate_ty(&self, table: &AstTable, ty: TypeId, side: UnifySide, depth: usize) -> TypeId {
        if depth >= 128 {
            return ty;
        }
        if ty == TypeId::GENERIC_T {
            if let Some(bound) = self.extract_concrete_for_var(table, side, 0) {
                return bound;
            }
            return ty;
        }
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            if inner != ty {
                let ni = self.instantiate_ty(table, inner, side, depth + 1);
                return TypeId::ref_of_elem(ni, bk);
            }
            return ty;
        }
        match ty.classify() {
            TypeKind::RawPtr { inner, mutable } => {
                TypeId::raw_ptr_of(self.instantiate_ty(table, inner, side, depth + 1), mutable)
            }
            TypeKind::Vec(e) => TypeId::vec_of(self.instantiate_ty(table, e, side, depth + 1)),
            TypeKind::Map(k, v) => TypeId::map_of(
                self.instantiate_ty(table, k, side, depth + 1),
                self.instantiate_ty(table, v, side, depth + 1),
            ),
            TypeKind::Array(e, len) => {
                TypeId::array_of(self.instantiate_ty(table, e, side, depth + 1), len as u32)
            }
            _ => ty,
        }
    }

    fn to_term(
        &self,
        table: &AstTable,
        ty: TypeId,
        name: SymbolId,
        side: UnifySide,
        has_generics: bool,
    ) -> Term {
        if ty == TypeId::GENERIC_T {
            return self.walk(Term::Var(side, 0));
        }
        if ty == TypeId::UNKNOWN && name != SymbolId::NONE {
            let s = table.symbols.resolve(name);
            let base = s.split('<').next().unwrap_or(s).trim();
            let is_nominal = s.contains('<')
                || base.contains("::")
                || crate::core::rmeta::is_implicit_std_item_name(base)
                || super::std_traits::classify_std_type_name(base).is_some()
                || table.structs.iter().any(|st| {
                    let sn = table.symbols.resolve(st.name);
                    sn == base || sn.rsplit("::").next() == Some(base)
                })
                || table.enums.iter().any(|en| {
                    let en_s = table.symbols.resolve(en.name);
                    en_s == base || en_s.rsplit("::").next() == Some(base)
                })
                || table.cold.pools().generic_templates.iter().any(|gt| {
                    gt.name == base || gt.name.rsplit("::").next() == Some(base)
                })
                || table.cold.pools().unions.iter().any(|u| {
                    let us = table.symbols.resolve(u.name);
                    us == base || us.rsplit("::").next() == Some(base)
                });
            if has_generics && !is_nominal {
                return self.walk(Term::Var(side, 0));
            }
            return Term::Named(name);
        }
        self.walk(Term::Concrete(ty))
    }

    fn walk(&self, mut term: Term) -> Term {
        for _ in 0..128 {
            if let Term::Var(s, id) = term {
                if let Some(&next) = self.bindings.get(&(s, id)) {
                    if next != term {
                        term = next;
                        continue;
                    }
                }
            }
            break;
        }
        term
    }

    fn occurs_in(
        &self,
        table: &AstTable,
        target_var: (UnifySide, u32),
        ty: TypeId,
        side: UnifySide,
        depth: usize,
    ) -> bool {
        if depth >= 128 {
            return true;
        }
        if ty == TypeId::GENERIC_T {
            return match self.walk(Term::Var(side, 0)) {
                Term::Var(s, id) => (s, id) == target_var,
                Term::Concrete(bound) => self.occurs_in(table, target_var, bound, side, depth + 1),
                Term::Named(_) => false,
            };
        }
        if let Some(_) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            if inner != ty {
                return self.occurs_in(table, target_var, inner, side, depth + 1);
            }
            return false;
        }
        if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
            return tmeta
                .elem_types
                .iter()
                .any(|&e| self.occurs_in(table, target_var, e, side, depth + 1));
        }
        match ty.classify() {
            TypeKind::RawPtr { inner, .. }
            | TypeKind::Vec(inner)
            | TypeKind::Array(inner, _) => {
                self.occurs_in(table, target_var, inner, side, depth + 1)
            }
            TypeKind::Map(k, v) => {
                self.occurs_in(table, target_var, k, side, depth + 1)
                    || self.occurs_in(table, target_var, v, side, depth + 1)
            }
            _ => false,
        }
    }

    pub(super) fn unify_types(
        &mut self,
        table: &AstTable,
        lhs: TypeId,
        lhs_name: SymbolId,
        lhs_has_generics: bool,
        rhs: TypeId,
        rhs_name: SymbolId,
        rhs_has_generics: bool,
    ) -> bool {
        let t1 = self.to_term(table, lhs, lhs_name, UnifySide::Left, lhs_has_generics);
        let t2 = self.to_term(table, rhs, rhs_name, UnifySide::Right, rhs_has_generics);
        self.unify_terms(table, t1, UnifySide::Left, t2, UnifySide::Right, 0)
    }

    fn unify_concrete_pair(
        &mut self,
        table: &AstTable,
        a: TypeId,
        side_a: UnifySide,
        b: TypeId,
        side_b: UnifySide,
        depth: usize,
    ) -> bool {
        if depth >= 128 {
            return false;
        }
        let ta = self.walk(if a == TypeId::GENERIC_T {
            Term::Var(side_a, 0)
        } else {
            Term::Concrete(a)
        });
        let tb = self.walk(if b == TypeId::GENERIC_T {
            Term::Var(side_b, 0)
        } else {
            Term::Concrete(b)
        });
        self.unify_terms(table, ta, side_a, tb, side_b, depth + 1)
    }

    fn unify_terms(
        &mut self,
        table: &AstTable,
        t1: Term,
        side1: UnifySide,
        t2: Term,
        side2: UnifySide,
        depth: usize,
    ) -> bool {
        if depth >= 128 {
            return false;
        }
        let t1 = self.walk(t1);
        let t2 = self.walk(t2);
        match (t1, t2) {
            (Term::Var(s1, id1), Term::Var(s2, id2)) if s1 == s2 && id1 == id2 => true,
            (Term::Var(s, id), other) => {
                if let Term::Var(os, oid) = other {
                    self.bindings.insert((s, id), Term::Var(os, oid));
                    return true;
                }
                if let Term::Concrete(ty) = other {
                    if self.occurs_in(table, (s, id), ty, side2, 0) {
                        return false;
                    }
                }
                self.bindings.insert((s, id), other);
                true
            }
            (other, Term::Var(s, id)) => {
                if let Term::Concrete(ty) = other {
                    if self.occurs_in(table, (s, id), ty, side1, 0) {
                        return false;
                    }
                }
                self.bindings.insert((s, id), other);
                true
            }
            (Term::Named(n1), Term::Named(n2)) => {
                n1 == n2
                    || nominal_names_match(table.symbols.resolve(n1), table.symbols.resolve(n2))
            }
            (Term::Named(n), Term::Concrete(ty)) | (Term::Concrete(ty), Term::Named(n)) => {
                nominal_names_match(table.symbols.resolve(n), &format_ty(table, ty))
            }
            (Term::Concrete(a), Term::Concrete(b)) => {
                if a == b {
                    return true;
                }
                if a == TypeId::UNKNOWN || b == TypeId::UNKNOWN {
                    return a == b;
                }
                // Explicit reference unification (`&T` vs `&U`, `&mut T` vs `&mut U`).
                if let (Some(bk1), Some(bk2)) = (a.borrow_kind(), b.borrow_kind()) {
                    let i1 = a.strip_one_ref();
                    let i2 = b.strip_one_ref();
                    if i1 != a && i2 != b {
                        return bk1 == bk2
                            && self.unify_concrete_pair(table, i1, side1, i2, side2, depth + 1);
                    }
                }
                if let (Some(p1), Some(p2)) = (a.pin_inner_ty(), b.pin_inner_ty()) {
                    return self.unify_concrete_pair(table, p1, side1, p2, side2, depth + 1);
                }
                if let (Some(ta), Some(tb)) = (
                    a.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
                    b.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
                ) {
                    return ta.elem_types.len() == tb.elem_types.len()
                        && ta.elem_types.iter().zip(tb.elem_types.iter()).all(|(&e1, &e2)| {
                            self.unify_concrete_pair(table, e1, side1, e2, side2, depth + 1)
                        });
                }
                if let (Some(fa), Some(fb)) = (
                    a.fn_ptr_idx().and_then(|i| table.cold.fn_ptr_sig(i)),
                    b.fn_ptr_idx().and_then(|i| table.cold.fn_ptr_sig(i)),
                ) {
                    return fa.is_unsafe == fb.is_unsafe
                        && fa.param_types.len() == fb.param_types.len()
                        && fa.param_types.iter().zip(fb.param_types.iter()).all(|(&p1, &p2)| {
                            self.unify_concrete_pair(table, p1, side1, p2, side2, depth + 1)
                        })
                        && self.unify_concrete_pair(
                            table,
                            fa.return_ty,
                            side1,
                            fb.return_ty,
                            side2,
                            depth + 1,
                        );
                }
                match (a.classify(), b.classify()) {
                    (TypeKind::Vec(e1), TypeKind::Vec(e2)) => {
                        self.unify_concrete_pair(table, e1, side1, e2, side2, depth + 1)
                    }
                    (TypeKind::Map(k1, v1), TypeKind::Map(k2, v2)) => {
                        self.unify_concrete_pair(table, k1, side1, k2, side2, depth + 1)
                            && self.unify_concrete_pair(table, v1, side1, v2, side2, depth + 1)
                    }
                    (
                        TypeKind::RawPtr {
                            inner: i1,
                            mutable: m1,
                        },
                        TypeKind::RawPtr {
                            inner: i2,
                            mutable: m2,
                        },
                    ) => m1 == m2 && self.unify_concrete_pair(table, i1, side1, i2, side2, depth + 1),
                    (TypeKind::Array(e1, n1), TypeKind::Array(e2, n2)) => {
                        n1 == n2 && self.unify_concrete_pair(table, e1, side1, e2, side2, depth + 1)
                    }
                    (TypeKind::ArrayI32(n1), TypeKind::Array(e2, n2)) => {
                        n1 == n2
                            && self.unify_concrete_pair(
                                table,
                                TypeId::I32,
                                side1,
                                e2,
                                side2,
                                depth + 1,
                            )
                    }
                    (TypeKind::Array(e1, n1), TypeKind::ArrayI32(n2)) => {
                        n1 == n2
                            && self.unify_concrete_pair(
                                table,
                                e1,
                                side1,
                                TypeId::I32,
                                side2,
                                depth + 1,
                            )
                    }
                    (TypeKind::ArrayI32(n1), TypeKind::ArrayI32(n2)) => n1 == n2,
                    _ => false,
                }
            }
        }
    }
}

/// Runs orphan rule checks (`E0117` / `E0210`) and overlapping impl unification checks (`E0119`).
pub(super) fn check_coherence(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    check_orphan_rules(table, impls, diags);
    check_overlapping_impls(table, impls, diags);
}

/// Returns `true` if `trait_name` is declared in the current crate rather than imported/built-in.
pub fn is_local_trait(table: &AstTable, trait_name: SymbolId) -> bool {
    let is_imported = table
        .imports
        .iter()
        .any(|imp| imp.item_name == Some(trait_name));
    if is_imported {
        return false;
    }
    let target = table.symbols.resolve(trait_name);
    table
        .traits
        .iter()
        .any(|t| t.name == trait_name || nominal_names_match(table.symbols.resolve(t.name), target))
        || table.cold.find_trait_ext(TraitExtKey::Name(trait_name)).is_some()
}

fn is_builtin_or_foreign_type_name(name: &str) -> bool {
    matches!(
        name,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "char"
            | "str"
            | "&str"
            | "&[u8]"
            | "String"
            | "Vec"
            | "HashMap"
            | "Option"
            | "Result"
            | "AtomicBool"
            | "AtomicI32"
            | "AtomicU32"
            | "AtomicI64"
            | "AtomicU64"
            | "AtomicIsize"
            | "AtomicUsize"
            | "AtomicPtr"
            | "Ordering"
            | "Waker"
            | "()"
            | "!"
    ) || name.starts_with("__Option_")
        || name.starts_with("__Result_")
}

fn is_imported_symbol(table: &AstTable, sym: SymbolId) -> bool {
    sym != SymbolId::NONE && table.imports.iter().any(|imp| imp.item_name == Some(sym))
}

#[inline]
fn nominal_names_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.contains("::") && b.contains("::") {
        return false;
    }
    a.rsplit("::").next() == b.rsplit("::").next()
}

#[inline]
pub(super) fn impl_head_target_ty(imp: &NormalizedImpl<'_>) -> TypeId {
    if imp.target_ty == TypeId::UNKNOWN
        && imp.target_name != SymbolId::NONE
        && imp
            .generic_params
            .iter()
            .any(|g| g.kind == GenericParamKind::Type && g.name == imp.target_name)
    {
        return TypeId::GENERIC_T;
    }
    imp.target_ty
}

fn has_injected_std_nominal(table: &AstTable, name_str: &str) -> bool {
    if !super::std_traits::is_std_rt_enabled(table)
        || super::std_traits::classify_std_type_name(name_str).is_none()
    {
        return false;
    }
    let short = name_str.rsplit("::").next().unwrap_or(name_str);
    let mono_pfx = format!("__{}_", short);
    let has_std_fn = table
        .functions
        .iter()
        .any(|f| table.symbols.resolve(f.name).starts_with("std::"));
    has_std_fn
        || table.structs.iter().any(|st| {
            let sn = table.symbols.resolve(st.name);
            sn == name_str || sn.rsplit("::").next() == Some(short) || sn.starts_with(&mono_pfx)
        })
}

fn is_local_nominal_type(table: &AstTable, ty: TypeId, fallback_name: SymbolId) -> bool {
    if ty == TypeId::UNKNOWN {
        if fallback_name == SymbolId::NONE || is_imported_symbol(table, fallback_name) {
            return false;
        }
        let s = table.symbols.resolve(fallback_name);
        if has_injected_std_nominal(table, s) {
            return true;
        }
        if is_builtin_or_foreign_type_name(s) {
            return false;
        }
        let short = s.rsplit("::").next().unwrap_or(s);
        return table.structs.iter().any(|st| {
            let sn = table.symbols.resolve(st.name);
            st.name == fallback_name || sn.rsplit("::").next() == Some(short)
        }) || table.enums.iter().any(|en| {
            let en_s = table.symbols.resolve(en.name);
            en.name == fallback_name || en_s.rsplit("::").next() == Some(short)
        }) || table.cold.pools().generic_templates.iter().any(|gt| {
            gt.name == s || gt.name == short || gt.name.rsplit("::").next() == Some(short)
        }) || table
            .cold
            .pools()
            .unions
            .iter()
            .position(|u| u.name == fallback_name)
            .is_some();
    }

    match ty.classify() {
        TypeKind::Struct(sidx) => table.structs.get(sidx).is_some_and(|sd| {
            !is_imported_symbol(table, sd.name)
                && !is_builtin_or_foreign_type_name(table.symbols.resolve(sd.name))
        }),
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|ed| {
            !is_imported_symbol(table, ed.name)
                && !is_builtin_or_foreign_type_name(table.symbols.resolve(ed.name))
        }),
        TypeKind::Union(uidx) => table.cold.union_def(uidx).is_some_and(|ud| {
            !is_imported_symbol(table, ud.name)
                && !is_builtin_or_foreign_type_name(table.symbols.resolve(ud.name))
        }),
        _ => false,
    }
}

#[derive(Default)]
struct OrphanScanState {
    found_local: bool,
    uncovered_param_before_local: bool,
}

fn scan_orphan_type(
    table: &AstTable,
    ty: TypeId,
    fallback_name: SymbolId,
    generic_param_names: &HashSet<SymbolId>,
    state: &mut OrphanScanState,
    depth: usize,
) {
    if depth >= 32 {
        return;
    }

    // Fundamental reference types (`&T`, `&mut T`) unwrap transparently in orphan checks.
    if let Some(bk) = ty.borrow_kind() {
        let _ = bk;
        let inner = ty.strip_one_ref();
        if inner != ty {
            scan_orphan_type(
                table,
                inner,
                SymbolId::NONE,
                generic_param_names,
                state,
                depth + 1,
            );
            return;
        }
    }

    let is_param = ty == TypeId::GENERIC_T
        || (ty == TypeId::UNKNOWN
            && fallback_name != SymbolId::NONE
            && generic_param_names.contains(&fallback_name));
    if is_param {
        if !state.found_local {
            state.uncovered_param_before_local = true;
        }
        return;
    }

    if is_local_nominal_type(table, ty, fallback_name) {
        state.found_local = true;
        return;
    }

    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        for &elem in &tmeta.elem_types {
            scan_orphan_type(
                table,
                elem,
                SymbolId::NONE,
                generic_param_names,
                state,
                depth + 1,
            );
        }
        return;
    }

    match ty.classify() {
        TypeKind::Vec(elem) | TypeKind::Array(elem, _) | TypeKind::RawPtr { inner: elem, .. } => {
            scan_orphan_type(
                table,
                elem,
                SymbolId::NONE,
                generic_param_names,
                state,
                depth + 1,
            );
        }
        TypeKind::Map(k, v) => {
            scan_orphan_type(
                table,
                k,
                SymbolId::NONE,
                generic_param_names,
                state,
                depth + 1,
            );
            scan_orphan_type(
                table,
                v,
                SymbolId::NONE,
                generic_param_names,
                state,
                depth + 1,
            );
        }
        _ => {}
    }
}

fn check_orphan_rules(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    for imp in impls {
        if imp.is_imported_from_extern || is_local_trait(table, imp.trait_name) {
            continue;
        }
        let trait_str = table.symbols.resolve(imp.trait_name);
        if !imp.is_negative
            && matches!(trait_str, "Send" | "Sync")
            && imp.target_name != SymbolId::NONE
            && table.symbols.resolve(imp.target_name) == "Waker"
            && table.structs.iter().any(|s| s.name == imp.target_name)
            && table
                .cold
                .pools()
                .trait_impl_exts
                .iter()
                .any(|e| e.is_unsafe && e.target_name == imp.target_name && e.trait_name == imp.trait_name)
        {
            continue;
        }
        let generic_names: HashSet<SymbolId> = imp
            .generic_params
            .iter()
            .filter(|gp| gp.kind == GenericParamKind::Type)
            .map(|gp| gp.name)
            .collect();

        let mut scan = OrphanScanState::default();
        scan_orphan_type(
            table,
            imp.target_ty,
            imp.target_name,
            &generic_names,
            &mut scan,
            0,
        );
        for &arg_ty in &imp.trait_args {
            scan_orphan_type(
                table,
                arg_ty,
                SymbolId::NONE,
                &generic_names,
                &mut scan,
                0,
            );
        }

        let target_label = if imp.target_name != SymbolId::NONE {
            table.symbols.resolve(imp.target_name).to_string()
        } else {
            format_ty(table, imp.target_ty)
        };

        if scan.uncovered_param_before_local {
            let param_name = imp
                .generic_params
                .iter()
                .find(|gp| gp.kind == GenericParamKind::Type)
                .map(|gp| table.symbols.resolve(gp.name))
                .unwrap_or("T");
            diags.push(
                SemaDiagnostic::error(
                    "E0210",
                    format!(
                        "Type parameter `{}` must be used as the type parameter for some local type in `impl {} for {}`",
                        param_name, trait_str, target_label
                    ),
                    imp.span,
                )
                .with_help(Some(
                    "only traits defined in the current crate can be implemented for a type parameter (RFC 2451 orphan rule)"
                        .to_string(),
                )),
            );
        } else if !scan.found_local {
            diags.push(
                SemaDiagnostic::error(
                    "E0117",
                    format!(
                        "Only traits defined in the current crate can be implemented for types defined outside of the crate (`impl {} for {}`)",
                        trait_str, target_label
                    ),
                    imp.span,
                )
                .with_help(Some(format!(
                    "define and implement a trait or newtype wrapper in the current crate instead of `impl {} for {}`",
                    trait_str, target_label
                ))),
            );
        }
    }
}

fn check_overlapping_impls(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    let mut by_trait: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, imp) in impls.iter().enumerate() {
        let key = strip_trait_path(table.symbols.resolve(imp.trait_name)).to_string();
        by_trait.entry(key).or_default().push(idx);
    }

    for indices in by_trait.values() {
        for pos_a in 0..indices.len() {
            for pos_b in (pos_a + 1)..indices.len() {
                let imp_a = &impls[indices[pos_a]];
                let imp_b = &impls[indices[pos_b]];
                if impls_overlap(table, imp_a, imp_b) {
                    let tname = table.symbols.resolve(imp_b.trait_name);
                    let target_b = if imp_b.target_name != SymbolId::NONE {
                        table.symbols.resolve(imp_b.target_name).to_string()
                    } else {
                        format_ty(table, imp_b.target_ty)
                    };
                    diags.push(
                        SemaDiagnostic::error(
                            "E0119",
                            format!(
                                "Conflicting implementations of trait `{}` for type `{}`",
                                tname, target_b
                            ),
                            imp_b.span,
                        )
                        .with_labels(vec![DiagnosticLabel {
                            span: imp_a.span,
                            message: format!("first implementation of `{}` here", tname),
                        }])
                        .with_help(Some(format!(
                            "remove or specialize one of the overlapping `{}` implementations",
                            tname
                        ))),
                    );
                }
            }
        }
    }
}

fn impls_overlap(table: &AstTable, a: &NormalizedImpl<'_>, b: &NormalizedImpl<'_>) -> bool {
    if a.trait_args.len() != b.trait_args.len() {
        return false;
    }
    let a_has_gen = a
        .generic_params
        .iter()
        .any(|g| g.kind == GenericParamKind::Type);
    let b_has_gen = b
        .generic_params
        .iter()
        .any(|g| g.kind == GenericParamKind::Type);

    let mut unifier = TypeUnifier::new();
    if !unifier.unify_types(
        table,
        impl_head_target_ty(a),
        a.target_name,
        a_has_gen,
        impl_head_target_ty(b),
        b.target_name,
        b_has_gen,
    ) {
        return false;
    }
    for (&arg_a, &arg_b) in a.trait_args.iter().zip(b.trait_args.iter()) {
        if !unifier.unify_types(
            table,
            arg_a,
            SymbolId::NONE,
            a_has_gen,
            arg_b,
            SymbolId::NONE,
            b_has_gen,
        ) {
            return false;
        }
    }
    true
}
