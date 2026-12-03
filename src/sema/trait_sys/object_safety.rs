//! Object safety validation (`E0038`) for `dyn Trait` trait objects and dynamic dispatch.
//!
//! Enforces:
//! 1. Trait (and its supertraits) must not require `Self: Sized`.
//! 2. Every method without `where Self: Sized` must:
//!    - have no generic type parameters,
//!    - have a dispatchable receiver (`&self`, `&mut self`, `Pin<&mut Self>`, `Box<Self>` — not bare `self` or static methods),
//!    - not mention bare `Self` in argument or return types outside the receiver.
//! 3. No unbound associated types or non-concrete GATs unless explicitly bound in `dyn Trait<Item = Concrete>`.

use super::super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use super::{format_ty, strip_trait_path};
use crate::core::cold_meta::{
    AssocBindingSpec, DynTraitSpec, GenericParamKind, LangItem, TraitDefExt, TraitExtKey,
    TraitMethodSig, WherePredicateSpec,
};
use crate::core::pod_ast::AstTable;
use crate::core::{Span, SymbolId, TypeId, TypeKind};
use std::collections::HashSet;

/// Validates object safety (`E0038`) for every `DynTraitSpec` interned in `table.cold`.
pub(in crate::sema) fn verify_module_dyn_traits(
    table: &AstTable,
    diags: &mut Vec<SemaDiagnostic>,
) {
    for spec in table.cold.pools().dyn_traits {
        if let Some(diag) = check_dyn_trait_object_safety(table, spec) {
            diags.push(diag);
        }
    }
}

/// Checks whether `spec` (`dyn Trait<...>`) satisfies all `E0038` object-safety rules.
pub fn check_dyn_trait_object_safety(
    table: &AstTable,
    spec: &DynTraitSpec,
) -> Option<SemaDiagnostic> {
    check_trait_object_safe_by_name(table, spec.trait_name, &spec.assoc_bindings, spec.span)
}

/// Checks whether `trait_name` with `assoc_bindings` is object-safe (`E0038`) at `span`.
pub fn check_trait_object_safe_by_name(
    table: &AstTable,
    trait_name: SymbolId,
    assoc_bindings: &[AssocBindingSpec],
    span: Span,
) -> Option<SemaDiagnostic> {
    for ab in assoc_bindings {
        if is_non_concrete_ty(table, ab.ty) {
            let aname = table.symbols.resolve(ab.name);
            let tname = table.symbols.resolve(trait_name);
            return Some(make_e0038(
                tname,
                format!(
                    "associated type binding `{}` = `{}` in `dyn {}` is not concrete",
                    aname,
                    format_ty(table, ab.ty),
                    tname
                ),
                span,
                Some(ab.span),
                Some(format!("bind `{}` to a concrete type", aname)),
            ));
        }
    }

    let mut visited = HashSet::new();
    check_trait_recursive(
        table,
        trait_name,
        assoc_bindings,
        span,
        &mut visited,
    )
}

/// Checks whether a specific method on `trait_name` can be dynamically dispatched on `dyn Trait`.
pub fn check_dyn_method_dispatchable(
    table: &AstTable,
    trait_name: SymbolId,
    method_name: SymbolId,
    assoc_bindings: &[AssocBindingSpec],
    call_span: Span,
) -> Option<SemaDiagnostic> {
    let tname = table.symbols.resolve(trait_name);
    let mname = table.symbols.resolve(method_name);
    let m_short = strip_trait_path(mname);

    let tdef = find_trait_ext_by_sym(table, trait_name)?;
    let sig = tdef
        .methods
        .iter()
        .find(|m| m.name == method_name || strip_trait_path(table.symbols.resolve(m.name)) == m_short)?;

    if method_has_self_sized_bound(table, sig) {
        return Some(make_e0038(
            tname,
            format!(
                "the `{}` method cannot be invoked on a trait object `dyn {}` because it has a `where Self: Sized` bound",
                m_short, tname
            ),
            call_span,
            Some(sig.span),
            Some("remove the `Self: Sized` bound if this method should be object-safe, or call it on a concrete type".to_string()),
        ));
    }

    check_method_object_safety(table, tname, sig, assoc_bindings, call_span)
}

/// Returns `true` when `m` carries an explicit `where Self: Sized` constraint.
pub(in crate::sema) fn method_has_self_sized_bound(
    table: &AstTable,
    m: &TraitMethodSig,
) -> bool {
    where_clauses_require_self_sized(table, &m.where_clauses)
}

fn check_trait_recursive(
    table: &AstTable,
    trait_name: SymbolId,
    assoc_bindings: &[AssocBindingSpec],
    span: Span,
    visited: &mut HashSet<SymbolId>,
) -> Option<SemaDiagnostic> {
    if !visited.insert(trait_name) {
        return None;
    }

    let tname = table.symbols.resolve(trait_name);
    let canon = strip_trait_path(tname);

    let Some(tdef) = find_trait_ext_by_sym(table, trait_name) else {
        if let Some(reason) = builtin_non_object_safe_reason(canon) {
            return Some(make_e0038(tname, reason, span, None, None));
        }
        return None;
    };

    if let Some(diag) = check_trait_def_object_safety(table, tdef, assoc_bindings, span) {
        return Some(diag);
    }

    for sup in &tdef.super_traits {
        if sup.is_negative || sup.is_maybe {
            continue;
        }
        if is_sized_trait(table, sup.trait_name) {
            return Some(make_e0038(
                tname,
                format!("it requires `Self: Sized` via supertrait bound on `{}`", tname),
                span,
                Some(sup.span),
                Some("remove the `Sized` supertrait bound to make this trait object-safe".to_string()),
            ));
        }
        if let Some(diag) = check_trait_recursive(table, sup.trait_name, assoc_bindings, span, visited) {
            return Some(diag);
        }
    }

    None
}

fn check_trait_def_object_safety(
    table: &AstTable,
    tdef: &TraitDefExt,
    assoc_bindings: &[AssocBindingSpec],
    span: Span,
) -> Option<SemaDiagnostic> {
    let tname = table.symbols.resolve(tdef.name);

    // 1. Trait itself must not require `Self: Sized`.
    for sup in &tdef.super_traits {
        if !sup.is_negative && !sup.is_maybe && is_sized_trait(table, sup.trait_name) {
            return Some(make_e0038(
                tname,
                format!("trait `{}` requires `Self: Sized`", tname),
                span,
                Some(sup.span),
                Some("remove the `Sized` supertrait bound to make this trait object-safe".to_string()),
            ));
        }
    }
    if where_clauses_require_self_sized(table, &tdef.where_clauses) {
        return Some(make_e0038(
            tname,
            format!("trait `{}` requires `Self: Sized` in a `where` clause", tname),
            span,
            Some(tdef.span),
            Some("remove `where Self: Sized` from the trait definition".to_string()),
        ));
    }

    // 2. Associated types and GATs must be explicitly bound to concrete types in `dyn Trait<...>`.
    for assoc in &tdef.assoc_types {
        let aname = table.symbols.resolve(assoc.name);
        let binding = assoc_bindings.iter().find(|ab| {
            ab.name == assoc.name || table.symbols.resolve(ab.name) == aname
        });
        if !assoc.generic_params.is_empty() {
            let Some(ab) = binding else {
                return Some(make_e0038(
                    tname,
                    format!(
                        "generic associated type `{}::{}` cannot be used in `dyn {}` without concrete binding",
                        tname, aname, tname
                    ),
                    span,
                    Some(assoc.span),
                    Some(format!("bind `{}` to a concrete type or remove generic parameters", aname)),
                ));
            };
            if is_non_concrete_ty(table, ab.ty) {
                return Some(make_e0038(
                    tname,
                    format!(
                        "generic associated type `{}::{}` is bound to non-concrete type `{}`",
                        tname,
                        aname,
                        format_ty(table, ab.ty)
                    ),
                    span,
                    Some(ab.span),
                    None,
                ));
            }
        } else {
            let Some(ab) = binding else {
                return Some(make_e0038(
                    tname,
                    format!(
                        "the value of the associated type `{}` in `{}` must be specified",
                        aname, tname
                    ),
                    span,
                    Some(assoc.span),
                    Some(format!("specify `{}` in the trait object type, e.g. `dyn {}<{} = Type>`", aname, tname, aname)),
                ));
            };
            if is_non_concrete_ty(table, ab.ty) {
                return Some(make_e0038(
                    tname,
                    format!(
                        "associated type `{}` in `dyn {}` must be bound to a concrete type, found `{}`",
                        aname,
                        tname,
                        format_ty(table, ab.ty)
                    ),
                    span,
                    Some(ab.span),
                    None,
                ));
            }
        }
    }

    // 3. Every method without `where Self: Sized` must satisfy all dispatchability rules.
    for m in &tdef.methods {
        if method_has_self_sized_bound(table, m) {
            continue;
        }
        if let Some(diag) = check_method_object_safety(table, tname, m, assoc_bindings, span) {
            return Some(diag);
        }
    }

    None
}

fn check_method_object_safety(
    table: &AstTable,
    tname: &str,
    m: &TraitMethodSig,
    assoc_bindings: &[AssocBindingSpec],
    span: Span,
) -> Option<SemaDiagnostic> {
    let mname = table.symbols.resolve(m.name);

    // 3a. Must NOT have generic type parameters.
    if let Some(gp) = m
        .generic_params
        .iter()
        .find(|gp| gp.kind == GenericParamKind::Type)
    {
        return Some(make_e0038(
            tname,
            format!(
                "method `{}` has generic type parameter `{}`",
                mname,
                table.symbols.resolve(gp.name)
            ),
            span,
            Some(m.span),
            Some("consider moving the generic parameter or adding `where Self: Sized` to this method".to_string()),
        ));
    }

    // 3b. Must have a dispatchable receiver (`&self`, `&mut self`, `Pin<&mut Self>`, `Box<Self>`).
    let (has_dispatchable, receiver_is_param0) = check_dispatchable_receiver(table, m);
    if !has_dispatchable {
        let reason = if m.takes_self_value {
            format!(
                "method `{}` receives `self` by value without a dispatchable pointer (`&self`, `&mut self`, `Pin<&mut Self>`, `Box<Self>`)",
                mname
            )
        } else {
            format!(
                "associated function `{}` has no `self` receiver (`&self`, `&mut self`, `Pin<&mut Self>`, or `Box<Self>`)",
                mname
            )
        };
        return Some(make_e0038(
            tname,
            reason,
            span,
            Some(m.span),
            Some("use `&self` or `&mut self`, or add `where Self: Sized` to exempt this method".to_string()),
        ));
    }

    // 3c. Must NOT mention bare `Self` in non-receiver parameter types or return type.
    let skip = usize::from(receiver_is_param0);
    for &pty in m.param_types.iter().skip(skip) {
        let mut visited_tys = HashSet::new();
        if type_mentions_bare_self(table, pty, assoc_bindings, &mut visited_tys, 0) {
            return Some(make_e0038(
                tname,
                format!(
                    "method `{}` references the `Self` type in its parameter `{}`",
                    mname,
                    format_ty(table, pty)
                ),
                span,
                Some(m.span),
                Some("avoid `Self` in parameter types or add `where Self: Sized`".to_string()),
            ));
        }
    }

    let mut visited_ret = HashSet::new();
    if type_mentions_bare_self(table, m.return_ty, assoc_bindings, &mut visited_ret, 0) {
        return Some(make_e0038(
            tname,
            format!(
                "method `{}` references the `Self` type in its return type `{}`",
                mname,
                format_ty(table, m.return_ty)
            ),
            span,
            Some(m.span),
            Some("avoid returning `Self` or add `where Self: Sized`".to_string()),
        ));
    }

    None
}

/// Returns `(is_dispatchable, receiver_stored_in_param0)`.
fn check_dispatchable_receiver(table: &AstTable, m: &TraitMethodSig) -> (bool, bool) {
    let param0_is_self = m
        .param_names
        .first()
        .is_some_and(|&sym| table.symbols.resolve(sym) == "self");

    if param0_is_self {
        if let Some(&rty) = m.param_types.first() {
            return (is_dispatchable_receiver_ty(table, rty), true);
        }
    }

    if m.receiver_borrow.is_some() && !m.takes_self_value {
        return (true, false);
    }

    (false, false)
}

fn is_dispatchable_receiver_ty(table: &AstTable, ty: TypeId) -> bool {
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return is_dispatchable_receiver_ty(table, pin_inner);
    }
    if ty.is_explicit_ref() {
        return ty.strip_one_ref().is_self_type();
    }
    if let TypeKind::Struct(sidx) = ty.classify() {
        if let Some(sdef) = table.structs.get(sidx) {
            let sname = strip_trait_path(table.symbols.resolve(sdef.name));
            let is_smart_ptr = sname == "Box"
                || sname == "Pin"
                || sname.starts_with("Box<")
                || sname.starts_with("Pin<")
                || sname.starts_with("Box__mono__")
                || sname.starts_with("Pin__mono__");
            if is_smart_ptr {
                if sname.contains("Self") {
                    return true;
                }
                let mut visited = HashSet::new();
                return sdef.fields.iter().any(|f| {
                    type_mentions_bare_self(table, f.ty, &[], &mut visited, 0)
                });
            }
        }
    }
    false
}

fn type_mentions_bare_self(
    table: &AstTable,
    ty: TypeId,
    assoc_bindings: &[AssocBindingSpec],
    visited: &mut HashSet<TypeId>,
    depth: usize,
) -> bool {
    if depth >= 24 || matches!(ty, TypeId::UNKNOWN | TypeId::NEVER) {
        return false;
    }
    if ty.is_self_type() {
        return true;
    }
    if !visited.insert(ty) {
        return false;
    }

    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        if ap.self_ty.is_self_type() {
            let aname = table.symbols.resolve(ap.assoc_name);
            if let Some(bound) = assoc_bindings.iter().find(|ab| {
                ab.name == ap.assoc_name || table.symbols.resolve(ab.name) == aname
            }) {
                return type_mentions_bare_self(table, bound.ty, assoc_bindings, visited, depth + 1);
            }
            return true;
        }
        return type_mentions_bare_self(table, ap.self_ty, assoc_bindings, visited, depth + 1)
            || ap
                .trait_args
                .iter()
                .chain(ap.gat_args.iter())
                .any(|&a| type_mentions_bare_self(table, a, assoc_bindings, visited, depth + 1));
    }

    if let Some(pin_inner) = ty.pin_inner_ty() {
        return type_mentions_bare_self(table, pin_inner, assoc_bindings, visited, depth + 1);
    }

    if ty.is_explicit_ref() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            return type_mentions_bare_self(table, inner, assoc_bindings, visited, depth + 1);
        }
    }

    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        return tmeta
            .elem_types
            .iter()
            .any(|&e| type_mentions_bare_self(table, e, assoc_bindings, visited, depth + 1));
    }

    if let Some(sig) = ty.fn_ptr_idx().and_then(|i| table.cold.fn_ptr_sig(i)) {
        return sig
            .param_types
            .iter()
            .any(|&p| type_mentions_bare_self(table, p, assoc_bindings, visited, depth + 1))
            || type_mentions_bare_self(table, sig.return_ty, assoc_bindings, visited, depth + 1);
    }

    if let Some(cmeta) = ty.closure_idx().and_then(|i| table.cold.closure_meta(i)) {
        return cmeta
            .param_types
            .iter()
            .any(|&p| type_mentions_bare_self(table, p, assoc_bindings, visited, depth + 1))
            || type_mentions_bare_self(table, cmeta.return_ty, assoc_bindings, visited, depth + 1);
    }

    match ty.classify() {
        TypeKind::RawPtr { inner, .. } | TypeKind::Vec(inner) | TypeKind::Array(inner, _) => {
            type_mentions_bare_self(table, inner, assoc_bindings, visited, depth + 1)
        }
        TypeKind::Map(k, v) => {
            type_mentions_bare_self(table, k, assoc_bindings, visited, depth + 1)
                || type_mentions_bare_self(table, v, assoc_bindings, visited, depth + 1)
        }
        TypeKind::Struct(sidx) => table.structs.get(sidx).is_some_and(|s| {
            let sname = table.symbols.resolve(s.name);
            sname.contains("Self")
                || s.fields.iter().any(|f| {
                    type_mentions_bare_self(table, f.ty, assoc_bindings, visited, depth + 1)
                })
        }),
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|e| {
            let ename = table.symbols.resolve(e.name);
            ename.contains("Self")
                || e.variants.iter().any(|v| {
                    v.payload_types.iter().any(|&pt| {
                        type_mentions_bare_self(table, pt, assoc_bindings, visited, depth + 1)
                    })
                })
        }),
        TypeKind::Union(uidx) => table.cold.union_def(uidx).is_some_and(|u| {
            u.fields.iter().any(|f| {
                type_mentions_bare_self(table, f.ty, assoc_bindings, visited, depth + 1)
            })
        }),
        _ => false,
    }
}

fn where_clauses_require_self_sized(table: &AstTable, clauses: &[WherePredicateSpec]) -> bool {
    clauses.iter().any(|wp| {
        let targets_self = wp.target_ty.is_self_type()
            || (wp.target_name != SymbolId::NONE
                && table.symbols.resolve(wp.target_name) == "Self");
        targets_self
            && wp
                .bounds
                .iter()
                .any(|b| !b.is_negative && !b.is_maybe && is_sized_trait(table, b.trait_name))
    })
}

fn is_sized_trait(table: &AstTable, trait_name: SymbolId) -> bool {
    table.cold.lang_item(LangItem::Sized) == Some(trait_name)
        || strip_trait_path(table.symbols.resolve(trait_name)) == "Sized"
}

fn is_non_concrete_ty(table: &AstTable, ty: TypeId) -> bool {
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return is_non_concrete_ty(table, pin_inner);
    }
    if matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T) || ty.is_self_type() {
        return true;
    }
    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        if let Some(resolved) = ap.resolved_ty {
            return is_non_concrete_ty(table, resolved);
        }
        return true;
    }
    if let Some(it) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = it.resolved_ty {
            return is_non_concrete_ty(table, resolved);
        }
        return true;
    }
    false
}

fn find_trait_ext_by_sym(table: &AstTable, trait_name: SymbolId) -> Option<&TraitDefExt> {
    if let Some(ext) = table.cold.find_trait_ext(TraitExtKey::Name(trait_name)) {
        return Some(ext);
    }
    let canon = strip_trait_path(table.symbols.resolve(trait_name));
    table
        .cold
        .pools()
        .trait_exts
        .iter()
        .find(|t| strip_trait_path(table.symbols.resolve(t.name)) == canon)
}

fn builtin_non_object_safe_reason(canon: &str) -> Option<String> {
    match canon {
        "Sized" => Some("trait `Sized` cannot be made into a trait object".to_string()),
        "Copy" | "Clone" => Some(format!(
            "trait `{}` cannot be made into a trait object because it requires `Self: Sized`",
            canon
        )),
        "PartialEq" | "Eq" | "PartialOrd" | "Ord" => Some(format!(
            "trait `{}` cannot be made into a trait object because its methods use `Self` as a parameter",
            canon
        )),
        "Default" => Some(
            "trait `Default` cannot be made into a trait object because `default()` has no `self` receiver and returns `Self`".to_string(),
        ),
        _ => None,
    }
}

fn make_e0038(
    trait_name: &str,
    reason: String,
    span: Span,
    label_span: Option<Span>,
    help: Option<String>,
) -> SemaDiagnostic {
    let mut labels = Vec::new();
    if let Some(lsp) = label_span {
        labels.push(DiagnosticLabel {
            span: lsp,
            message: reason.clone(),
        });
    }
    SemaDiagnostic {
        code: "E0038",
        message: format!(
            "The trait `{}` cannot be made into an object: {}",
            trait_name, reason
        ),
        span,
        labels,
        help,
        fix: None,
    }
}
