//! Auto-trait and core marker lattice derivation (`Sized`/`?Sized`, `Copy`, `Clone`, `Send`, `Sync`).
//!
//! Enforces built-in structural rules, negative impls (`impl !Send`, `impl !Sync`),
//! reference variance (`&T: Send => T: Sync`, `&mut T: Send => T: Send`), raw pointer
//! defaults (`*const T`/`*mut T` are `!Send + !Sync`), `Atomic*` guarantees (`Send + Sync`),
//! and `Drop` vs `Copy` mutual exclusion (`E0184`).

use super::super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use super::{
    collect_normalized_impls, format_ty, has_explicit_drop_impl, impl_list_has_drop,
    strip_trait_path, NormalizedImpl, ParamEnv, MAX_RECURSION_DEPTH,
};
use crate::core::cold_meta::LangItem;
use crate::core::pod_ast::AstTable;
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use std::collections::HashSet;

/// Built-in core marker traits derived via structural lattice rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AutoTraitKind {
    Sized,
    Copy,
    Clone,
    Send,
    Sync,
}

impl AutoTraitKind {
    /// Returns the canonical Rust trait name for diagnostics.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sized => "Sized",
            Self::Copy => "Copy",
            Self::Clone => "Clone",
            Self::Send => "Send",
            Self::Sync => "Sync",
        }
    }
}

/// Evaluation outcome for an auto-trait or marker-trait query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoTraitOutcome {
    Satisfied,
    Unsatisfied(String),
    RecursionLimit,
}

/// Classifies `trait_name` into one of the five built-in marker traits, if applicable.
pub fn classify_marker_trait(table: &AstTable, trait_name: SymbolId) -> Option<AutoTraitKind> {
    if table.cold.lang_item(LangItem::Sized) == Some(trait_name) {
        return Some(AutoTraitKind::Sized);
    }
    if table.cold.lang_item(LangItem::Copy) == Some(trait_name) {
        return Some(AutoTraitKind::Copy);
    }
    if table.cold.lang_item(LangItem::Clone) == Some(trait_name) {
        return Some(AutoTraitKind::Clone);
    }
    match strip_trait_path(table.symbols.resolve(trait_name)) {
        "Sized" => Some(AutoTraitKind::Sized),
        "Copy" => Some(AutoTraitKind::Copy),
        "Clone" => Some(AutoTraitKind::Clone),
        "Send" => Some(AutoTraitKind::Send),
        "Sync" => Some(AutoTraitKind::Sync),
        _ => None,
    }
}

/// Convenience check returning `true` when concrete `ty` satisfies `Copy` under empty assumptions.
pub fn is_type_copy_auto(table: &AstTable, ty: TypeId) -> bool {
    let impls = collect_normalized_impls(table);
    let mut visited = HashSet::new();
    matches!(
        eval_marker_inner(
            table,
            &impls,
            &ParamEnv::empty(),
            AutoTraitKind::Copy,
            ty,
            0,
            &mut visited,
        ),
        AutoTraitOutcome::Satisfied
    )
}

/// Convenience check returning `true` when `ty` satisfies `kind` under `env`.
pub fn satisfies_marker(
    table: &AstTable,
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
) -> AutoTraitOutcome {
    let impls = collect_normalized_impls(table);
    let mut visited = HashSet::new();
    eval_marker_inner(table, &impls, env, kind, ty, 0, &mut visited)
}

pub(super) fn eval_marker_with_impls(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    depth: usize,
) -> AutoTraitOutcome {
    let mut visited = HashSet::new();
    eval_marker_inner(table, impls, env, kind, ty, depth, &mut visited)
}

/// Checks `E0184` ("the trait `Copy` cannot be implemented for this type; the type has a destructor").
pub(super) fn check_copy_drop_conflicts(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    diags: &mut Vec<SemaDiagnostic>,
) {
    // 1. Explicit `impl Copy for Ty` where `Ty` implements `Drop` (either `struct_has_drop` or `impl Drop`).
    for imp in impls {
        if imp.is_negative {
            continue;
        }
        if classify_marker_trait(table, imp.trait_name) != Some(AutoTraitKind::Copy) {
            continue;
        }
        let has_drop = impl_list_has_drop(table, impls, imp.target_ty)
            || has_drop_by_name(table, impls, imp.target_name);
        if has_drop {
            let tname = if imp.target_name != SymbolId::NONE {
                table.symbols.resolve(imp.target_name).to_string()
            } else {
                format_ty(table, imp.target_ty)
            };
            diags.push(copy_drop_e0184(table, impls, &tname, imp.target_ty, imp.target_name, imp.span));
        }
    }

    // 2. Struct marked `is_copy: true` (e.g. `#[derive(Copy)]`) that also has an explicit `impl Drop`.
    for (sidx, sdef) in table.structs.iter().enumerate() {
        if !sdef.is_copy {
            continue;
        }
        let sty = TypeId::struct_type(sidx as u32);
        if has_explicit_drop_impl(table, impls, sty) || has_drop_by_name(table, impls, sdef.name) {
            let sname = table.symbols.resolve(sdef.name);
            diags.push(copy_drop_e0184(table, impls, sname, sty, sdef.name, sdef.span));
        }
    }
}

fn has_drop_by_name(table: &AstTable, impls: &[NormalizedImpl<'_>], sym: SymbolId) -> bool {
    if sym == SymbolId::NONE {
        return false;
    }
    impls.iter().any(|imp| {
        !imp.is_negative
            && strip_trait_path(table.symbols.resolve(imp.trait_name)) == "Drop"
            && imp.target_name == sym
    })
}

fn copy_drop_e0184(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    type_label: &str,
    ty: TypeId,
    name: SymbolId,
    primary_span: Span,
) -> SemaDiagnostic {
    let drop_span = impls.iter().find_map(|imp| {
        if !imp.is_negative
            && strip_trait_path(table.symbols.resolve(imp.trait_name)) == "Drop"
            && (imp.target_ty == ty || (name != SymbolId::NONE && imp.target_name == name))
        {
            Some(imp.span)
        } else {
            None
        }
    });
    let mut labels = Vec::new();
    if let Some(dsp) = drop_span {
        labels.push(DiagnosticLabel {
            span: dsp,
            message: format!("`Drop` implementation for `{}` defined here", type_label),
        });
    }
    SemaDiagnostic::error(
        "E0184",
        format!(
            "The trait `Copy` cannot be implemented for `{}`; the type has a destructor (`Drop`)",
            type_label
        ),
        primary_span,
    )
    .with_labels(labels)
    .with_help(Some(format!(
        "remove either `Copy` or the `Drop` implementation on `{}`",
        type_label
    )))
}

fn eval_marker_inner(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    if depth >= MAX_RECURSION_DEPTH {
        return AutoTraitOutcome::RecursionLimit;
    }
    if matches!(ty, TypeId::UNKNOWN) {
        return match kind {
            AutoTraitKind::Sized => AutoTraitOutcome::Unsatisfied("unknown type size".to_string()),
            _ => AutoTraitOutcome::Satisfied,
        };
    }

    // 1. Check coinductive / structural cycle guard.
    if !visited.insert((kind, ty)) {
        return match kind {
            AutoTraitKind::Send | AutoTraitKind::Sync => AutoTraitOutcome::Satisfied,
            _ => AutoTraitOutcome::Unsatisfied(format!(
                "recursive cycle checking `{}` for `{}`",
                kind.as_str(),
                format_ty(table, ty)
            )),
        };
    }

    let res = eval_marker_step(table, impls, env, kind, ty, depth, visited);
    visited.remove(&(kind, ty));
    res
}

fn eval_marker_step(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    // 1. Generic parameter & opaque `impl Trait` handling from ParamEnv.
    if env.is_generic_param(table, ty) {
        if kind == AutoTraitKind::Sized {
            if env.is_maybe_unsized(table, ty) {
                return AutoTraitOutcome::Unsatisfied(format!(
                    "type parameter `{}` may not be `Sized` due to `?Sized` bound",
                    format_ty(table, ty)
                ));
            }
            return AutoTraitOutcome::Satisfied;
        }
        if env_assumes_marker(table, env, kind, ty) {
            return AutoTraitOutcome::Satisfied;
        }
        return AutoTraitOutcome::Unsatisfied(format!(
            "the trait bound `{}: {}` is not satisfied",
            format_ty(table, ty),
            kind.as_str()
        ));
    }

    if let Some(it_meta) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = it_meta.resolved_ty {
            return eval_marker_inner(table, impls, env, kind, resolved, depth + 1, visited);
        }
        if kind == AutoTraitKind::Sized {
            let has_maybe_unsized = it_meta.bounds.iter().any(|b| {
                b.is_maybe && strip_trait_path(table.symbols.resolve(b.trait_name)) == "Sized"
            });
            return if has_maybe_unsized {
                AutoTraitOutcome::Unsatisfied("opaque `impl ?Sized` is not `Sized`".to_string())
            } else {
                AutoTraitOutcome::Satisfied
            };
        }
        let explicitly_bounded = it_meta.bounds.iter().any(|b| {
            !b.is_negative && !b.is_maybe && bound_implies_marker(table, b.trait_name, kind)
        });
        return if explicitly_bounded {
            AutoTraitOutcome::Satisfied
        } else {
            AutoTraitOutcome::Unsatisfied(format!(
                "opaque type `{}` does not declare `{}`",
                format_ty(table, ty),
                kind.as_str()
            ))
        };
    }

    // 2. Explicit negative impl (`impl !Send for T`, `impl !Sync for T`, etc.) overrides structural lattice.
    if has_explicit_marker_impl(table, impls, kind, ty, true) {
        return AutoTraitOutcome::Unsatisfied(format!(
            "negative implementation `!{}` exists for `{}`",
            kind.as_str(),
            format_ty(table, ty)
        ));
    }

    // 3. Explicit positive impl (`unsafe impl Send for MyPtr`, `impl Clone for Foo`, etc.).
    if has_explicit_marker_impl(table, impls, kind, ty, false) {
        if kind == AutoTraitKind::Copy && impl_list_has_drop(table, impls, ty) {
            return AutoTraitOutcome::Unsatisfied(format!(
                "`{}` implements `Drop` and cannot implement `Copy`",
                format_ty(table, ty)
            ));
        }
        return AutoTraitOutcome::Satisfied;
    }

    // 3b. Dynamic trait objects (`dyn Trait + AutoBounds`): `!Sized`, `!Copy`, `!Clone`,
    // and `Send`/`Sync` only when explicitly listed in `auto_bounds` (or implied by trait supertraits).
    if let Some(dyn_idx) = ty.dyn_trait_idx() {
        return eval_dyn_trait_marker(table, kind, ty, dyn_idx);
    }

    // 3c. Transparent `Pin<P>` delegates all marker traits directly to inner pointer `P`.
    if let Some(inner_ptr) = ty.pin_inner_ty() {
        return eval_marker_inner(table, impls, env, kind, inner_ptr, depth + 1, visited);
    }

    // 3d. Stackless async `FutureStateMachine`: `Sized`, `!Copy`, `!Clone`, and
    // `Send`/`Sync` iff every variable live across `.await` implements `Send`/`Sync`.
    if let Some(machine_idx) = ty.future_sm_idx() {
        return eval_future_sm_marker(table, impls, env, kind, machine_idx, depth, visited);
    }

    // 4. Built-in lattice rules for references, raw pointers, atomics, primitives, and containers.
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        // `TypeId::STR` (`&str`) and `TypeId::BYTES` (`&[u8]`) have `inner == ty`.
        if inner == ty {
            return AutoTraitOutcome::Satisfied;
        }
        return match kind {
            AutoTraitKind::Sized => AutoTraitOutcome::Satisfied,
            AutoTraitKind::Copy | AutoTraitKind::Clone => match bk {
                BorrowKind::Shared => AutoTraitOutcome::Satisfied,
                BorrowKind::Mutable => AutoTraitOutcome::Unsatisfied(format!(
                    "mutable reference `{}` does not implement `{}`",
                    format_ty(table, ty),
                    kind.as_str()
                )),
            },
            AutoTraitKind::Send => match bk {
                BorrowKind::Shared => {
                    eval_marker_inner(table, impls, env, AutoTraitKind::Sync, inner, depth + 1, visited)
                }
                BorrowKind::Mutable => {
                    eval_marker_inner(table, impls, env, AutoTraitKind::Send, inner, depth + 1, visited)
                }
            },
            AutoTraitKind::Sync => {
                eval_marker_inner(table, impls, env, AutoTraitKind::Sync, inner, depth + 1, visited)
            }
        };
    }

    if ty.is_atomic() {
        return match kind {
            AutoTraitKind::Sized | AutoTraitKind::Send | AutoTraitKind::Sync => {
                AutoTraitOutcome::Satisfied
            }
            AutoTraitKind::Copy | AutoTraitKind::Clone => AutoTraitOutcome::Unsatisfied(format!(
                "atomic type `{}` does not implement `{}`",
                format_ty(table, ty),
                kind.as_str()
            )),
        };
    }

    if ty.is_integer()
        || ty.is_float()
        || matches!(
            ty,
            TypeId::BOOL | TypeId::CHAR | TypeId::UNIT | TypeId::NEVER | TypeId::ORDERING
        )
    {
        return AutoTraitOutcome::Satisfied;
    }

    if ty.is_fn_ptr() {
        return AutoTraitOutcome::Satisfied;
    }

    if let Some(tmeta) = ty.tuple_idx().and_then(|idx| table.cold.tuple_meta(idx)) {
        if kind == AutoTraitKind::Copy && !tmeta.is_copy {
            return AutoTraitOutcome::Unsatisfied("tuple contains non-Copy element".to_string());
        }
        for &elem in &tmeta.elem_types {
            let sub = eval_marker_inner(table, impls, env, kind, elem, depth + 1, visited);
            if sub != AutoTraitOutcome::Satisfied {
                return sub;
            }
        }
        return AutoTraitOutcome::Satisfied;
    }

    if let Some(cmeta) = ty.closure_idx().and_then(|idx| table.cold.closure_meta(idx)) {
        if kind == AutoTraitKind::Sized {
            return AutoTraitOutcome::Satisfied;
        }
        if matches!(kind, AutoTraitKind::Copy | AutoTraitKind::Clone) {
            let has_mut_ref = cmeta
                .captures
                .iter()
                .any(|c| c.mode == crate::core::cold_meta::CaptureMode::ByMutRef);
            if has_mut_ref || (kind == AutoTraitKind::Copy && !cmeta.is_copy) {
                return AutoTraitOutcome::Unsatisfied(format!(
                    "closure cannot implement `{}` due to captured environment",
                    kind.as_str()
                ));
            }
        }
        for cap in &cmeta.captures {
            let inner_ty = cap.ty.strip_one_ref();
            let req_kind = match (kind, cap.mode) {
                (AutoTraitKind::Send, crate::core::cold_meta::CaptureMode::ByRef) => {
                    AutoTraitKind::Sync
                }
                (AutoTraitKind::Copy, crate::core::cold_meta::CaptureMode::ByRef) => continue,
                (AutoTraitKind::Clone, crate::core::cold_meta::CaptureMode::ByRef) => continue,
                _ => kind,
            };
            let sub = eval_marker_inner(table, impls, env, req_kind, inner_ty, depth + 1, visited);
            if sub != AutoTraitOutcome::Satisfied {
                return sub;
            }
        }
        return AutoTraitOutcome::Satisfied;
    }

    if matches!(ty, TypeId::STRING | TypeId::WAKER) {
        return match kind {
            AutoTraitKind::Copy => AutoTraitOutcome::Unsatisfied(format!(
                "`{}` does not implement `Copy`",
                format_ty(table, ty)
            )),
            AutoTraitKind::Sized
            | AutoTraitKind::Clone
            | AutoTraitKind::Send
            | AutoTraitKind::Sync => AutoTraitOutcome::Satisfied,
        };
    }

    let std_kind = match kind {
        AutoTraitKind::Sized => super::std_traits::StdMarkerKind::Sized,
        AutoTraitKind::Copy => super::std_traits::StdMarkerKind::Copy,
        AutoTraitKind::Clone => super::std_traits::StdMarkerKind::Clone,
        AutoTraitKind::Send => super::std_traits::StdMarkerKind::Send,
        AutoTraitKind::Sync => super::std_traits::StdMarkerKind::Sync,
    };
    if let Some(decision) = super::std_traits::eval_std_marker_trait(table, std_kind, ty)
        .or_else(|| super::dyn_coerce::eval_d4_std_marker(table, std_kind, ty))
    {
        return match decision {
            super::std_traits::StdMarkerDecision::Satisfied => AutoTraitOutcome::Satisfied,
            super::std_traits::StdMarkerDecision::Unsatisfied(reason) => {
                AutoTraitOutcome::Unsatisfied(reason)
            }
            super::std_traits::StdMarkerDecision::CheckSame(inner_ty) => {
                eval_marker_inner(table, impls, env, kind, inner_ty, depth + 1, visited)
            }
            super::std_traits::StdMarkerDecision::CheckSend(inner_ty) => eval_marker_inner(
                table,
                impls,
                env,
                AutoTraitKind::Send,
                inner_ty,
                depth + 1,
                visited,
            ),
            super::std_traits::StdMarkerDecision::CheckSync(inner_ty) => eval_marker_inner(
                table,
                impls,
                env,
                AutoTraitKind::Sync,
                inner_ty,
                depth + 1,
                visited,
            ),
            super::std_traits::StdMarkerDecision::CheckSendAndSync(inner_ty) => {
                let s = eval_marker_inner(
                    table,
                    impls,
                    env,
                    AutoTraitKind::Send,
                    inner_ty,
                    depth + 1,
                    visited,
                );
                if s != AutoTraitOutcome::Satisfied {
                    s
                } else {
                    eval_marker_inner(
                        table,
                        impls,
                        env,
                        AutoTraitKind::Sync,
                        inner_ty,
                        depth + 1,
                        visited,
                    )
                }
            }
        };
    }

    match ty.classify() {
        TypeKind::RawPtr { .. } => match kind {
            AutoTraitKind::Sized | AutoTraitKind::Copy | AutoTraitKind::Clone => {
                AutoTraitOutcome::Satisfied
            }
            AutoTraitKind::Send | AutoTraitKind::Sync => AutoTraitOutcome::Unsatisfied(format!(
                "raw pointer `{}` cannot be sent or shared across threads safely (`!{}`)",
                format_ty(table, ty),
                kind.as_str()
            )),
        },
        TypeKind::ArrayI32(_) => AutoTraitOutcome::Satisfied,
        TypeKind::Array(elem, _) => {
            eval_marker_inner(table, impls, env, kind, elem, depth + 1, visited)
        }
        TypeKind::Vec(elem) => match kind {
            AutoTraitKind::Sized => AutoTraitOutcome::Satisfied,
            AutoTraitKind::Copy => AutoTraitOutcome::Unsatisfied(format!(
                "`{}` does not implement `Copy`",
                format_ty(table, ty)
            )),
            AutoTraitKind::Clone | AutoTraitKind::Send | AutoTraitKind::Sync => {
                eval_marker_inner(table, impls, env, kind, elem, depth + 1, visited)
            }
        },
        TypeKind::Map(k, v) => match kind {
            AutoTraitKind::Sized => AutoTraitOutcome::Satisfied,
            AutoTraitKind::Copy => AutoTraitOutcome::Unsatisfied(format!(
                "`{}` does not implement `Copy`",
                format_ty(table, ty)
            )),
            AutoTraitKind::Clone | AutoTraitKind::Send | AutoTraitKind::Sync => {
                let kr = eval_marker_inner(table, impls, env, kind, k, depth + 1, visited);
                if kr != AutoTraitOutcome::Satisfied {
                    return kr;
                }
                eval_marker_inner(table, impls, env, kind, v, depth + 1, visited)
            }
        },
        TypeKind::Struct(sidx) => eval_struct_marker(table, impls, env, kind, ty, sidx, depth, visited),
        TypeKind::Enum(eidx) => eval_enum_marker(table, impls, env, kind, ty, eidx, depth, visited),
        TypeKind::Union(uidx) => eval_union_marker(table, impls, env, kind, ty, uidx, depth, visited),
        TypeKind::Primitive(lbl) => eval_primitive_label_marker(kind, lbl),
    }
}

fn eval_struct_marker(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    sidx: usize,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    let Some(sdef) = table.structs.get(sidx) else {
        return AutoTraitOutcome::Unsatisfied(format!("unknown struct#{}", sidx));
    };
    let sname = table.symbols.resolve(sdef.name);
    if kind == AutoTraitKind::Copy {
        if impl_list_has_drop(table, impls, ty) {
            return AutoTraitOutcome::Unsatisfied(format!(
                "struct `{}` implements `Drop` and cannot be `Copy`",
                sname
            ));
        }
        if !sdef.is_copy {
            return AutoTraitOutcome::Unsatisfied(format!(
                "struct `{}` does not implement `Copy`",
                sname
            ));
        }
    }
    if kind == AutoTraitKind::Clone && !sdef.is_copy {
        return AutoTraitOutcome::Unsatisfied(format!(
            "struct `{}` does not implement `Clone`",
            sname
        ));
    }
    for field in &sdef.fields {
        let sub = eval_marker_inner(table, impls, env, kind, field.ty, depth + 1, visited);
        if sub != AutoTraitOutcome::Satisfied {
            return sub;
        }
    }
    AutoTraitOutcome::Satisfied
}

fn eval_enum_marker(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    eidx: usize,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    let Some(edef) = table.enums.get(eidx) else {
        return AutoTraitOutcome::Unsatisfied(format!("unknown enum#{}", eidx));
    };
    if kind == AutoTraitKind::Copy && impl_list_has_drop(table, impls, ty) {
        return AutoTraitOutcome::Unsatisfied(format!(
            "enum `{}` implements `Drop` and cannot be `Copy`",
            table.symbols.resolve(edef.name)
        ));
    }
    for v in &edef.variants {
        for &pty in &v.payload_types {
            let sub = eval_marker_inner(table, impls, env, kind, pty, depth + 1, visited);
            if sub != AutoTraitOutcome::Satisfied {
                return sub;
            }
        }
    }
    AutoTraitOutcome::Satisfied
}

fn eval_union_marker(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
    uidx: usize,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    let Some(udef) = table.cold.union_def(uidx) else {
        return AutoTraitOutcome::Unsatisfied(format!("unknown union#{}", uidx));
    };
    if kind == AutoTraitKind::Copy && impl_list_has_drop(table, impls, ty) {
        return AutoTraitOutcome::Unsatisfied(format!(
            "union `{}` implements `Drop` and cannot be `Copy`",
            table.symbols.resolve(udef.name)
        ));
    }
    for field in &udef.fields {
        let sub = eval_marker_inner(table, impls, env, kind, field.ty, depth + 1, visited);
        if sub != AutoTraitOutcome::Satisfied {
            return sub;
        }
    }
    AutoTraitOutcome::Satisfied
}

fn eval_primitive_label_marker(kind: AutoTraitKind, lbl: &str) -> AutoTraitOutcome {
    match kind {
        AutoTraitKind::Sized => {
            if matches!(lbl, "str" | "DynTrait" | "AssocProj" | "Self" | "?") {
                AutoTraitOutcome::Unsatisfied(format!("`{}` does not have a known size at compile time", lbl))
            } else {
                AutoTraitOutcome::Satisfied
            }
        }
        AutoTraitKind::Copy => {
            if matches!(lbl, "str" | "DynTrait" | "String" | "AtomicPtr" | "AssocProj" | "ImplTrait" | "Self") {
                AutoTraitOutcome::Unsatisfied(format!("`{}` does not implement `Copy`", lbl))
            } else {
                AutoTraitOutcome::Satisfied
            }
        }
        AutoTraitKind::Clone => {
            if matches!(lbl, "str" | "DynTrait" | "AtomicPtr" | "AssocProj" | "ImplTrait" | "Self") {
                AutoTraitOutcome::Unsatisfied(format!("`{}` does not implement `Clone`", lbl))
            } else {
                AutoTraitOutcome::Satisfied
            }
        }
        AutoTraitKind::Send | AutoTraitKind::Sync => {
            if lbl == "DynTrait" {
                AutoTraitOutcome::Unsatisfied(format!(
                    "trait object does not declare `{}`",
                    kind.as_str()
                ))
            } else {
                AutoTraitOutcome::Satisfied
            }
        }
    }
}

fn eval_dyn_trait_marker(
    table: &AstTable,
    kind: AutoTraitKind,
    ty: TypeId,
    dyn_idx: u32,
) -> AutoTraitOutcome {
    match kind {
        AutoTraitKind::Sized => AutoTraitOutcome::Unsatisfied(format!(
            "`{}` does not have a known size at compile time",
            format_ty(table, ty)
        )),
        AutoTraitKind::Copy | AutoTraitKind::Clone => AutoTraitOutcome::Unsatisfied(format!(
            "`{}` does not implement `{}`",
            format_ty(table, ty),
            kind.as_str()
        )),
        AutoTraitKind::Send | AutoTraitKind::Sync => {
            let Some(spec) = table.cold.pools().dyn_traits.get(dyn_idx as usize) else {
                return AutoTraitOutcome::Unsatisfied(format!(
                    "`{}` does not declare `{}`",
                    format_ty(table, ty),
                    kind.as_str()
                ));
            };
            let listed = spec
                .auto_bounds
                .iter()
                .any(|&b| bound_implies_marker(table, b, kind));
            let implied = bound_implies_marker(table, spec.trait_name, kind);
            if listed || implied {
                AutoTraitOutcome::Satisfied
            } else {
                AutoTraitOutcome::Unsatisfied(format!(
                    "`{}` cannot be {} between threads safely (`!{}`)",
                    format_ty(table, ty),
                    if kind == AutoTraitKind::Send { "sent" } else { "shared" },
                    kind.as_str()
                ))
            }
        }
    }
}

fn eval_future_sm_marker(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    env: &ParamEnv,
    kind: AutoTraitKind,
    machine_idx: u32,
    depth: usize,
    visited: &mut HashSet<(AutoTraitKind, TypeId)>,
) -> AutoTraitOutcome {
    match kind {
        AutoTraitKind::Sized => AutoTraitOutcome::Satisfied,
        AutoTraitKind::Copy | AutoTraitKind::Clone => AutoTraitOutcome::Unsatisfied(format!(
            "`Future` state machine `{}` does not implement `{}`",
            format_ty(table, TypeId::future_sm(machine_idx)),
            kind.as_str()
        )),
        AutoTraitKind::Send | AutoTraitKind::Sync => {
            let Some(meta) = table.cold.pools().async_machines.get(machine_idx as usize) else {
                return AutoTraitOutcome::Satisfied;
            };
            for sv in &meta.suspend_vars {
                let sub = eval_marker_inner(table, impls, env, kind, sv.ty, depth + 1, visited);
                if sub != AutoTraitOutcome::Satisfied {
                    let vname = if sv.name != SymbolId::NONE {
                        table.symbols.resolve(sv.name)
                    } else {
                        "<captured>"
                    };
                    return match sub {
                        AutoTraitOutcome::RecursionLimit => AutoTraitOutcome::RecursionLimit,
                        AutoTraitOutcome::Unsatisfied(reason) => AutoTraitOutcome::Unsatisfied(format!(
                            "future cannot be {} between threads safely because `{}` of type `{}` is live across `.await` ({})",
                            if kind == AutoTraitKind::Send { "sent" } else { "shared" },
                            vname,
                            format_ty(table, sv.ty),
                            reason
                        )),
                        AutoTraitOutcome::Satisfied => unreachable!(),
                    };
                }
            }
            if meta.suspend_vars.is_empty() && meta.suspend_count == 0 {
                if let Some(sidx) = meta.state_struct_idx {
                    if let Some(sdef) = table.structs.get(sidx) {
                        for field in &sdef.fields {
                            let fname = table.symbols.resolve(field.name);
                            if fname == "__state"
                                || fname.starts_with("__await_fut_")
                                || fname.starts_with("__live_slot_")
                            {
                                continue;
                            }
                            let sub = eval_marker_inner(
                                table,
                                impls,
                                env,
                                kind,
                                field.ty,
                                depth + 1,
                                visited,
                            );
                            if sub != AutoTraitOutcome::Satisfied {
                                return match sub {
                                    AutoTraitOutcome::RecursionLimit => {
                                        AutoTraitOutcome::RecursionLimit
                                    }
                                    AutoTraitOutcome::Unsatisfied(reason) => {
                                        AutoTraitOutcome::Unsatisfied(format!(
                                            "future cannot be {} between threads safely because captured `{}` of type `{}` is not `{}` ({})",
                                            if kind == AutoTraitKind::Send { "sent" } else { "shared" },
                                            fname,
                                            format_ty(table, field.ty),
                                            kind.as_str(),
                                            reason
                                        ))
                                    }
                                    AutoTraitOutcome::Satisfied => unreachable!(),
                                };
                            }
                        }
                    }
                }
            }
            AutoTraitOutcome::Satisfied
        }
    }
}

fn env_assumes_marker(
    table: &AstTable,
    env: &ParamEnv,
    kind: AutoTraitKind,
    ty: TypeId,
) -> bool {
    env.assumed_bounds_for(table, ty).into_iter().any(|b| {
        !b.is_negative && !b.is_maybe && bound_implies_marker(table, b.trait_name, kind)
    })
}

fn bound_implies_marker(table: &AstTable, trait_name: SymbolId, kind: AutoTraitKind) -> bool {
    if classify_marker_trait(table, trait_name) == Some(kind) {
        return true;
    }
    if kind == AutoTraitKind::Clone
        && classify_marker_trait(table, trait_name) == Some(AutoTraitKind::Copy)
    {
        return true;
    }
    if let Some(tdef) = table.cold.find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(trait_name)) {
        return tdef.super_traits.iter().any(|sup| {
            !sup.is_negative && !sup.is_maybe && bound_implies_marker(table, sup.trait_name, kind)
        });
    }
    false
}

fn has_explicit_marker_impl(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    kind: AutoTraitKind,
    ty: TypeId,
    negative: bool,
) -> bool {
    impls.iter().any(|imp| {
        imp.is_negative == negative
            && classify_marker_trait(table, imp.trait_name) == Some(kind)
            && (imp.target_ty == ty
                || (imp.target_ty == TypeId::UNKNOWN
                    && imp.target_name != SymbolId::NONE
                    && table.symbols.resolve(imp.target_name) == format_ty(table, ty)))
    })
}
