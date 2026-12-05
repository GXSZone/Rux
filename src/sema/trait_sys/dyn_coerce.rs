//! `Box<dyn Trait>` / `&dyn Trait` unsized coercion, enhanced `where` clause resolution,
//! and Wave D4 real-world `std` type/method/iterator signature verification.
//!
//! Boundary invariant: strictly downward-only on `super`, `super::super::diag`,
//! and `crate::core`.

use super::super::diag::SemaDiagnostic;
use super::std_traits::{is_std_rt_enabled, StdMarkerDecision, StdMarkerKind, StdTraitOutcome};
use super::{format_ty, strip_trait_path, substitute_bound, substitute_ty, NormalizedImpl};
use crate::core::cold_meta::{AssocBindingSpec, ClosureFnKind, TraitBoundSpec, WherePredicateSpec};
use crate::core::pod_ast::AstTable;
use crate::core::{ExprId, Span, TypeId, TypeKind};
use std::collections::HashMap;

/// Wave D4 extended `std` type families recognized by `sema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::sema) enum D4StdTypeKind {
    BTreeMap,
    BTreeSet,
    VecDeque,
    Path,
    PathBuf,
    DirEntry,
    OsString,
    Metadata,
    Vars,
    VarError,
    IterAdapter,
}

#[inline]
pub(in crate::sema) fn strip_std_prefix(cname: &str) -> &str {
    cname
        .strip_prefix("std::")
        .or_else(|| cname.strip_prefix("core::"))
        .or_else(|| cname.strip_prefix("alloc::"))
        .unwrap_or(cname)
}

#[inline]
pub(in crate::sema) fn strip_d4_submod(short: &str) -> &str {
    for pfx in [
        "collections::btree_map::",
        "collections::btree_set::",
        "collections::vec_deque::",
        "collections::",
        "path::",
        "ffi::",
        "process::",
        "iter::",
    ] {
        if let Some(rest) = short.strip_prefix(pfx) {
            return rest;
        }
    }
    short
}

/// Extracts `T` from a monomorphized `Box<T>` struct (`Box__T`, `Box<T>`, or `std::boxed::Box`).
pub(in crate::sema) fn unwrap_box_inner_ty(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    let TypeKind::Struct(sidx) = ty.strip_ref().classify() else {
        return None;
    };
    let sdef = table.structs.get(sidx)?;
    let sname = table.symbols.resolve(sdef.name);
    let short = sname.rsplit("::").next().unwrap_or(sname);
    let is_box = short == "Box"
        || short.starts_with("Box__")
        || short.starts_with("Box<")
        || short.starts_with("__Box_");
    if !is_box {
        return None;
    }
    for f in &sdef.fields {
        if let Some((pointee, _)) = f.ty.strip_one_raw_ptr() {
            return Some(pointee);
        }
    }
    None
}

/// Returns the inner `TypeId::dyn_trait` if `ty` is `Box<dyn Trait>` (or `&Box<dyn Trait>`).
#[inline]
pub(in crate::sema) fn unwrap_box_dyn_trait(table: &AstTable, ty: TypeId) -> Option<TypeId> {
    unwrap_box_inner_ty(table, ty).filter(|inner| inner.is_dyn_trait())
}

/// Recursive generic pattern matcher supporting tuples, `Box<T>`, references, slices, maps, and `Pin`.
pub(in crate::sema) fn match_generic_pattern_ext(
    table: &AstTable,
    pattern: TypeId,
    actual: TypeId,
    map: &mut HashMap<TypeId, TypeId>,
) {
    if pattern == TypeId::GENERIC_T {
        map.entry(TypeId::GENERIC_T).or_insert(actual);
        return;
    }
    if pattern.is_explicit_ref() && actual.is_explicit_ref() {
        match_generic_pattern_ext(table, pattern.strip_one_ref(), actual.strip_one_ref(), map);
        return;
    }
    if let (Some(pi), Some(ai)) = (pattern.pin_inner_ty(), actual.pin_inner_ty()) {
        match_generic_pattern_ext(table, pi, ai, map);
        return;
    }
    if let (Some(pb), Some(ab)) = (unwrap_box_inner_ty(table, pattern), unwrap_box_inner_ty(table, actual)) {
        match_generic_pattern_ext(table, pb, ab, map);
        return;
    }
    if let (Some(pt), Some(at)) = (
        pattern.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
        actual.tuple_idx().and_then(|i| table.cold.tuple_meta(i)),
    ) {
        for (&pe, &ae) in pt.elem_types.iter().zip(at.elem_types.iter()) {
            match_generic_pattern_ext(table, pe, ae, map);
        }
        return;
    }
    match (pattern.classify(), actual.classify()) {
        (TypeKind::Vec(pe), TypeKind::Vec(ae)) => match_generic_pattern_ext(table, pe, ae, map),
        (TypeKind::Array(pe, _), TypeKind::Array(ae, _)) => match_generic_pattern_ext(table, pe, ae, map),
        (TypeKind::Map(pk, pv), TypeKind::Map(ak, av)) => {
            match_generic_pattern_ext(table, pk, ak, map);
            match_generic_pattern_ext(table, pv, av, map);
        }
        (TypeKind::RawPtr { inner: pi, .. }, TypeKind::RawPtr { inner: ai, .. }) => {
            match_generic_pattern_ext(table, pi, ai, map);
        }
        _ => {}
    }
}

/// Resolves and verifies a slice of `WherePredicateSpec` clauses under `subst`, calling `check_bound`.
pub(in crate::sema) fn verify_where_clauses(
    table: &AstTable,
    where_clauses: &[WherePredicateSpec],
    subst: &HashMap<TypeId, TypeId>,
    check_bound: &mut dyn FnMut(TypeId, &TraitBoundSpec),
) {
    for wp in where_clauses {
        let mut target = substitute_ty(table, wp.target_ty, subst, None);
        if let Some(box_inner) = unwrap_box_inner_ty(table, target) {
            if box_inner == TypeId::GENERIC_T {
                if let Some(&conc_inner) = subst.get(&TypeId::GENERIC_T) {
                    if let Some(conc_box) = find_box_struct_for(table, conc_inner) {
                        target = conc_box;
                    } else {
                        target = conc_inner;
                    }
                }
            }
        }
        if matches!(target, TypeId::UNKNOWN | TypeId::GENERIC_T) || target.is_self_type() {
            continue;
        }
        for bound in &wp.bounds {
            let sb = substitute_bound(table, bound, subst, None);
            check_bound(target, &sb);
        }
    }
}

fn find_box_struct_for(table: &AstTable, inner_ty: TypeId) -> Option<TypeId> {
    table
        .structs
        .iter()
        .position(|sd| {
            let sn = table.symbols.resolve(sd.name);
            let short = sn.rsplit("::").next().unwrap_or(sn);
            (short == "Box" || short.starts_with("Box__") || short.starts_with("Box<"))
                && sd.fields.iter().any(|f| {
                    f.ty.strip_one_raw_ptr()
                        .is_some_and(|(pointee, _)| pointee == inner_ty)
                })
        })
        .map(|i| TypeId::struct_type(i as u32))
}

/// Classifies a type name into a Wave D4 `std` type family, if applicable.
pub(in crate::sema) fn classify_d4_std_type_name(raw_name: &str) -> Option<D4StdTypeKind> {
    let short = raw_name.rsplit("::").next().unwrap_or(raw_name);
    let base = if let Some(rest) = short.strip_prefix("__") {
        rest.split('_').next().unwrap_or(short)
    } else if let Some((prefix, _)) = short.split_once("__") {
        prefix
    } else {
        short
    };
    match base {
        "BTreeMap" => Some(D4StdTypeKind::BTreeMap),
        "BTreeSet" => Some(D4StdTypeKind::BTreeSet),
        "VecDeque" => Some(D4StdTypeKind::VecDeque),
        "Path" => Some(D4StdTypeKind::Path),
        "PathBuf" => Some(D4StdTypeKind::PathBuf),
        "DirEntry" => Some(D4StdTypeKind::DirEntry),
        "OsString" => Some(D4StdTypeKind::OsString),
        "Metadata" => Some(D4StdTypeKind::Metadata),
        "Vars" => Some(D4StdTypeKind::Vars),
        "VarError" => Some(D4StdTypeKind::VarError),
        "Enumerate" | "Zip" | "FilterMap" | "Map" | "Filter" | "Split" | "Windows" | "Chunks"
        | "Chars" | "Iter" | "IterMut" => Some(D4StdTypeKind::IterAdapter),
        _ => None,
    }
}

fn classify_d4_std_type(table: &AstTable, ty: TypeId) -> Option<(D4StdTypeKind, Option<usize>)> {
    match ty.classify() {
        TypeKind::Struct(sidx) => {
            let sd = table.structs.get(sidx)?;
            let kind = classify_d4_std_type_name(table.symbols.resolve(sd.name))?;
            Some((kind, Some(sidx)))
        }
        TypeKind::Enum(eidx) => {
            let ed = table.enums.get(eidx)?;
            let kind = classify_d4_std_type_name(table.symbols.resolve(ed.name))?;
            Some((kind, None))
        }
        _ => None,
    }
}

fn extract_d4_elem_types(table: &AstTable, sidx_opt: Option<usize>) -> Vec<TypeId> {
    let Some(sidx) = sidx_opt else {
        return Vec::new();
    };
    let Some(sdef) = table.structs.get(sidx) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for f in &sdef.fields {
        if let Some((pointee, _)) = f.ty.strip_one_raw_ptr() {
            if !matches!(pointee, TypeId::U8 | TypeId::UNIT | TypeId::UNKNOWN) {
                out.push(pointee);
            }
        }
    }
    out
}

/// Evaluates core marker traits (`Sized`, `Copy`, `Clone`, `Send`, `Sync`) for Wave D4 `std` types.
pub(super) fn eval_d4_std_marker(
    table: &AstTable,
    kind: StdMarkerKind,
    ty: TypeId,
) -> Option<StdMarkerDecision> {
    if !is_std_rt_enabled(table) {
        return None;
    }
    let (d4_kind, sidx_opt) = classify_d4_std_type(table, ty)?;
    let label = format_ty(table, ty);
    let elems = extract_d4_elem_types(table, sidx_opt);

    let decision = match d4_kind {
        D4StdTypeKind::BTreeMap | D4StdTypeKind::BTreeSet | D4StdTypeKind::VecDeque => match kind {
            StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Clone | StdMarkerKind::Send | StdMarkerKind::Sync => elems
                .first()
                .copied()
                .map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSame),
        },
        D4StdTypeKind::Path => match kind {
            StdMarkerKind::Sized => {
                StdMarkerDecision::Unsatisfied("`Path` does not have a known size at compile time (`!Sized`)".into())
            }
            StdMarkerKind::Copy | StdMarkerKind::Clone => {
                StdMarkerDecision::Unsatisfied(format!("`Path` does not implement `{}`", match kind {
                    StdMarkerKind::Copy => "Copy",
                    _ => "Clone",
                }))
            }
            StdMarkerKind::Send | StdMarkerKind::Sync => StdMarkerDecision::Satisfied,
        },
        D4StdTypeKind::PathBuf | D4StdTypeKind::OsString => match kind {
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            _ => StdMarkerDecision::Satisfied,
        },
        D4StdTypeKind::Metadata | D4StdTypeKind::VarError => match kind {
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            _ => StdMarkerDecision::Satisfied,
        },
        D4StdTypeKind::DirEntry | D4StdTypeKind::Vars | D4StdTypeKind::IterAdapter => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Send | StdMarkerKind::Sync => {
                StdMarkerDecision::Satisfied
            }
            StdMarkerKind::Copy | StdMarkerKind::Clone => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement that trait", label))
            }
        },
    };
    Some(decision)
}

/// Evaluates both Wave C2 and Wave D4 built-in `std` trait obligations.
pub(super) fn check_all_std_trait_goal(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    target_ty: TypeId,
    canon_trait: &str,
    assoc_bindings: &[AssocBindingSpec],
) -> Option<StdTraitOutcome> {
    super::std_traits::check_std_trait_goal(table, impls, target_ty, canon_trait, assoc_bindings)
        .or_else(|| check_d4_std_trait_goal(table, impls, target_ty, canon_trait, assoc_bindings))
}

/// Evaluates Wave D4 `std` trait goals (`Debug`, `Display`, `Clone`, `PartialEq`, `Eq`, `Ord`,
/// `Iterator`, `FromIterator`, `Drop`, `Default`, `Hash`).
pub(super) fn check_d4_std_trait_goal(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    target_ty: TypeId,
    canon_trait: &str,
    assoc_bindings: &[AssocBindingSpec],
) -> Option<StdTraitOutcome> {
    if !is_std_rt_enabled(table) {
        return None;
    }
    if canon_trait == "FromIterator" {
        if let Some((kind, _)) = classify_d4_std_type(table, target_ty) {
            if matches!(
                kind,
                D4StdTypeKind::BTreeMap | D4StdTypeKind::BTreeSet | D4StdTypeKind::VecDeque
            ) {
                return Some(StdTraitOutcome::Proven);
            }
        }
        if matches!(target_ty, TypeId::STRING) || matches!(target_ty.classify(), TypeKind::Vec(_)) {
            return Some(StdTraitOutcome::Proven);
        }
        if let TypeKind::Enum(eidx) = target_ty.classify() {
            if let Some(ed) = table.enums.get(eidx) {
                let en = table.symbols.resolve(ed.name);
                if en == "Result" || en.starts_with("__Result_") {
                    return Some(StdTraitOutcome::Proven);
                }
            }
        }
    }

    let (d4_kind, sidx_opt) = classify_d4_std_type(table, target_ty)?;
    let label = format_ty(table, target_ty);

    if canon_trait == "Drop" {
        if super::impl_list_has_drop(table, impls, target_ty) {
            return Some(StdTraitOutcome::Proven);
        }
        let drops = matches!(
            d4_kind,
            D4StdTypeKind::BTreeMap
                | D4StdTypeKind::BTreeSet
                | D4StdTypeKind::VecDeque
                | D4StdTypeKind::PathBuf
                | D4StdTypeKind::OsString
                | D4StdTypeKind::DirEntry
                | D4StdTypeKind::Vars
        );
        return drops.then_some(StdTraitOutcome::Proven);
    }

    if canon_trait == "Iterator" {
        if matches!(d4_kind, D4StdTypeKind::Vars | D4StdTypeKind::IterAdapter) {
            let _ = assoc_bindings;
            return Some(StdTraitOutcome::Proven);
        }
        return Some(StdTraitOutcome::Failed(format!(
            "`{}` does not implement `Iterator`",
            label
        )));
    }

    if canon_trait == "IntoIterator" {
        if matches!(
            d4_kind,
            D4StdTypeKind::BTreeMap
                | D4StdTypeKind::BTreeSet
                | D4StdTypeKind::VecDeque
                | D4StdTypeKind::Vars
                | D4StdTypeKind::IterAdapter
        ) {
            return Some(StdTraitOutcome::Proven);
        }
    }

    if !assoc_bindings.is_empty()
        || !matches!(
            canon_trait,
            "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Default" | "Debug" | "Display" | "Hash"
        )
    {
        return None;
    }

    match d4_kind {
        D4StdTypeKind::BTreeMap | D4StdTypeKind::BTreeSet | D4StdTypeKind::VecDeque => {
            if canon_trait == "Default" {
                return Some(StdTraitOutcome::Proven);
            }
            if canon_trait == "Display" {
                return Some(StdTraitOutcome::Failed(format!(
                    "`{}` does not implement `Display`",
                    label
                )));
            }
            let elems = extract_d4_elem_types(table, sidx_opt);
            Some(
                elems
                    .first()
                    .copied()
                    .map_or(StdTraitOutcome::Proven, StdTraitOutcome::CheckInner),
            )
        }
        D4StdTypeKind::PathBuf | D4StdTypeKind::Path | D4StdTypeKind::OsString => {
            let ok = canon_trait != "Display"
                && !(canon_trait == "Default" && d4_kind == D4StdTypeKind::Path);
            Some(if ok {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
        D4StdTypeKind::VarError => {
            let ok = matches!(canon_trait, "Debug" | "Display" | "PartialEq" | "Eq");
            Some(if ok {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
        D4StdTypeKind::DirEntry | D4StdTypeKind::Metadata | D4StdTypeKind::Vars | D4StdTypeKind::IterAdapter => {
            Some(if canon_trait == "Debug" {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
    }
}

fn canonical_d4_type_prefix(prefix: &str) -> &str {
    if let Some(rest) = prefix.strip_prefix("__") {
        rest.split('_').next().unwrap_or(prefix)
    } else if let Some((left, _)) = prefix.split_once("__") {
        left
    } else {
        prefix
    }
}

/// Returns `true` when `cname` is a Wave D4 `std` container, filesystem/env/process, slice, str, or Iterator method.
pub(in crate::sema) fn is_d4_std_callee(cname: &str) -> bool {
    let short = strip_std_prefix(cname);
    let canon = strip_d4_submod(short);
    if matches!(
        canon,
        "fs::read_dir"
            | "read_dir"
            | "env::var"
            | "var"
            | "env::vars"
            | "vars"
            | "slice::sort"
            | "slice::sort_by"
            | "slice::sort_by_key"
            | "slice::sort_unstable"
            | "slice::split"
            | "slice::rsplit"
            | "slice::windows"
            | "slice::chunks"
            | "slice::chunks_exact"
            | "slice::binary_search"
            | "slice::binary_search_by"
            | "slice::binary_search_by_key"
            | "slice::contains"
            | "slice::starts_with"
            | "slice::ends_with"
            | "slice::reverse"
            | "slice::swap"
            | "slice::iter"
            | "slice::iter_mut"
            | "str::lines"
            | "str::split"
            | "str::rsplit"
            | "str::strip_prefix"
            | "str::strip_suffix"
            | "str::contains"
            | "str::replace"
            | "str::chars"
            | "str::bytes"
            | "str::trim"
            | "str::starts_with"
            | "str::ends_with"
            | "str::parse"
            | "str::len"
            | "str::is_empty"
    ) {
        return true;
    }

    let raw_prefix = canon.split("::").next().unwrap_or(canon);
    let prefix = canonical_d4_type_prefix(raw_prefix);
    let method = canon.rsplit("::").next().unwrap_or("");
    if matches!(
        prefix,
        "BTreeMap"
            | "BTreeSet"
            | "VecDeque"
            | "Path"
            | "PathBuf"
            | "DirEntry"
            | "OsString"
            | "Metadata"
            | "ReadDir"
            | "Vars"
            | "Iterator"
            | "Enumerate"
            | "Zip"
            | "FilterMap"
            | "Map"
            | "Filter"
            | "Lines"
            | "Chars"
            | "Split"
            | "Windows"
            | "Chunks"
            | "Slice"
    ) {
        return true;
    }

    matches!(
        (prefix, method),
        (
            "Vec" | "Array",
            "sort"
                | "sort_by"
                | "sort_by_key"
                | "sort_unstable"
                | "split"
                | "windows"
                | "chunks"
                | "binary_search"
                | "contains"
                | "reverse"
                | "swap"
                | "iter"
                | "iter_mut"
                | "first"
                | "last"
                | "get"
                | "clone"
        ) | (
            "String",
            "lines"
                | "split"
                | "strip_prefix"
                | "strip_suffix"
                | "contains"
                | "replace"
                | "chars"
                | "bytes"
                | "trim"
                | "starts_with"
                | "ends_with"
                | "parse"
                | "clone"
        ) | (
            "HashMap",
            "keys" | "values" | "iter" | "iter_mut" | "clone"
        ) | (
            "Option",
            "is_some"
                | "is_none"
                | "unwrap"
                | "unwrap_or"
                | "unwrap_or_default"
                | "copied"
                | "cloned"
                | "map"
                | "and_then"
                | "ok_or"
                | "as_ref"
                | "clone"
        ) | (
            "Result",
            "is_ok"
                | "is_err"
                | "unwrap"
                | "unwrap_or"
                | "unwrap_or_default"
                | "map"
                | "map_err"
                | "ok"
                | "err"
                | "clone"
        ) | (
            "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize",
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                | "clone"
        ) | (
            _,
            "enumerate"
                | "zip"
                | "any"
                | "all"
                | "filter_map"
                | "collect"
        )
    )
}

/// Returns `true` when `cname` mutates the receiver in-place (`&mut self`).
pub(in crate::sema) fn is_d4_mutating_callee(cname: &str) -> bool {
    let short = strip_std_prefix(cname);
    let canon = strip_d4_submod(short);
    let (raw_pfx, method) = canon.split_once("::").unwrap_or((canon, ""));
    let base_pfx = canonical_d4_type_prefix(raw_pfx);
    matches!(
        (base_pfx, method),
        (
            "BTreeMap",
            "insert" | "remove" | "clear" | "get_mut"
        ) | (
            "BTreeSet",
            "insert" | "remove" | "clear"
        ) | (
            "VecDeque",
            "push_back"
                | "push_front"
                | "pop_back"
                | "pop_front"
                | "clear"
                | "front_mut"
                | "back_mut"
                | "make_contiguous"
        ) | (
            "PathBuf",
            "push" | "pop" | "set_extension"
        ) | (
            "slice" | "Slice" | "Vec" | "Array",
            "sort" | "sort_by" | "sort_by_key" | "sort_unstable" | "reverse" | "swap"
        ) | (
            "Command",
            "arg" | "args" | "env" | "envs" | "current_dir" | "stdin" | "stdout" | "stderr"
                | "output" | "status" | "spawn"
        ) | (
            "Child",
            "wait" | "kill" | "wait_with_output"
        ) | (
            "ReadDir" | "Vars" | "Iterator",
            "next"
        )
    )
}

/// Returns `true` when `cname` produces a shared reference/view tied to the receiver's borrow.
pub(in crate::sema) fn is_d4_shared_borrow_callee(cname: &str) -> bool {
    let short = strip_std_prefix(cname);
    let canon = strip_d4_submod(short);
    let (raw_pfx, method) = canon.split_once("::").unwrap_or((canon, ""));
    let base_pfx = canonical_d4_type_prefix(raw_pfx);
    matches!(
        (base_pfx, method),
        (
            "BTreeMap",
            "get" | "iter" | "keys" | "values"
        ) | (
            "BTreeSet",
            "iter"
        ) | (
            "HashMap",
            "get" | "iter" | "keys" | "values"
        ) | (
            "Vec",
            "get" | "first" | "last" | "iter"
        ) | (
            "VecDeque",
            "front" | "back" | "get" | "iter"
        ) | (
            "PathBuf",
            "as_path" | "to_str" | "file_name" | "extension" | "parent"
        ) | (
            "Path",
            "as_str" | "file_name" | "extension" | "parent" | "to_str"
        ) | (
            "slice",
            "first" | "last" | "get" | "windows" | "chunks" | "split" | "iter"
        ) | (
            "str" | "String",
            "lines" | "split" | "strip_prefix" | "strip_suffix" | "chars" | "trim" | "as_str"
                | "as_bytes"
        )
    )
}

fn find_struct_like(table: &AstTable, name: &str) -> Option<TypeId> {
    table
        .structs
        .iter()
        .position(|s| {
            let sn = table.symbols.resolve(s.name);
            sn == name || sn.rsplit("::").next() == Some(name) || sn.starts_with(&format!("{}__", name))
        })
        .map(|i| TypeId::struct_type(i as u32))
}

fn find_enum_like(table: &AstTable, name: &str) -> Option<TypeId> {
    table
        .enums
        .iter()
        .position(|e| {
            let en = table.symbols.resolve(e.name);
            en == name || en.starts_with(&format!("__{}_", name))
        })
        .map(|i| TypeId::enum_type(i as u32))
}

/// Resolves monomorphized `Box::new(val)` / `Box::from_raw(ptr)` return types when a matching `Box__T` struct exists.
pub(super) fn infer_box_new_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<Option<TypeId>> {
    let short = strip_std_prefix(cname);
    let canon = short.strip_prefix("boxed::").unwrap_or(short);
    if !matches!(canon, "Box::new" | "Box::from_raw") {
        return None;
    }
    let &first = args.first()?;
    let arg_ty = infer_arg(first)?;
    let inner = if canon == "Box::from_raw" {
        arg_ty.strip_one_raw_ptr().map(|(p, _)| p).unwrap_or(arg_ty)
    } else {
        arg_ty
    };
    find_box_struct_for(table, inner).map(Some)
}

/// Infers return types for Wave D4 `std` containers, `Path`/`PathBuf`, `fs::read_dir`, `env::var`,
/// `process::Command`, `slice::*`, `str::*`, and `Iterator::*` calls.
pub(in crate::sema) fn infer_d4_std_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    _infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<Option<TypeId>> {
    if !is_std_rt_enabled(table) {
        return None;
    }
    let short = strip_std_prefix(cname);
    let canon = strip_d4_submod(short);
    let method = canon.rsplit("::").next().unwrap_or("");

    let res = match canon {
        "BTreeMap::new" => find_struct_like(table, "BTreeMap"),
        "BTreeSet::new" => find_struct_like(table, "BTreeSet"),
        "VecDeque::new" | "VecDeque::with_capacity" => find_struct_like(table, "VecDeque"),
        "BTreeMap::len" | "BTreeSet::len" | "VecDeque::len" | "VecDeque::capacity" | "str::len"
        | "slice::len" | "Metadata::len" | "Iterator::count" => Some(TypeId::USIZE),
        "BTreeMap::is_empty"
        | "BTreeMap::contains_key"
        | "BTreeSet::is_empty"
        | "BTreeSet::contains"
        | "BTreeSet::insert"
        | "BTreeSet::remove"
        | "VecDeque::is_empty"
        | "Path::exists"
        | "Path::is_file"
        | "Path::is_dir"
        | "Path::starts_with"
        | "Path::ends_with"
        | "PathBuf::exists"
        | "PathBuf::is_file"
        | "PathBuf::is_dir"
        | "PathBuf::pop"
        | "PathBuf::set_extension"
        | "Metadata::is_dir"
        | "Metadata::is_file"
        | "slice::contains"
        | "slice::starts_with"
        | "slice::ends_with"
        | "str::contains"
        | "str::starts_with"
        | "str::ends_with"
        | "str::is_empty"
        | "String::contains"
        | "Iterator::any"
        | "Iterator::all" => Some(TypeId::BOOL),
        "BTreeMap::clear"
        | "BTreeSet::clear"
        | "VecDeque::push_back"
        | "VecDeque::push_front"
        | "VecDeque::clear"
        | "PathBuf::push"
        | "slice::sort"
        | "slice::sort_by"
        | "slice::sort_by_key"
        | "slice::sort_unstable"
        | "slice::reverse"
        | "slice::swap"
        | "Vec::sort"
        | "Vec::sort_by"
        | "Vec::sort_by_key"
        | "Vec::reverse"
        | "Iterator::for_each" => Some(TypeId::UNIT),
        "BTreeMap::insert"
        | "BTreeMap::get"
        | "BTreeMap::get_mut"
        | "BTreeMap::remove"
        | "VecDeque::pop_back"
        | "VecDeque::pop_front"
        | "VecDeque::front"
        | "VecDeque::back"
        | "VecDeque::get"
        | "Path::to_str"
        | "Path::file_name"
        | "Path::extension"
        | "Path::parent"
        | "PathBuf::to_str"
        | "PathBuf::file_name"
        | "PathBuf::extension"
        | "PathBuf::parent"
        | "str::strip_prefix"
        | "str::strip_suffix"
        | "String::strip_prefix"
        | "String::strip_suffix"
        | "slice::first"
        | "slice::last"
        | "slice::get"
        | "ReadDir::next"
        | "Vars::next"
        | "Iterator::next"
        | "Iterator::find"
        | "Iterator::position" => find_enum_like(table, "Option"),
        "Path::new" | "PathBuf::as_path" => find_struct_like(table, "Path").or(Some(TypeId::STR)),
        "PathBuf::new" | "PathBuf::from" | "Path::join" | "Path::with_extension"
        | "PathBuf::join" => find_struct_like(table, "PathBuf").or(Some(TypeId::STRING)),
        "Path::as_str" | "str::trim" => Some(TypeId::STR),
        "Path::to_string_lossy"
        | "PathBuf::to_string_lossy"
        | "DirEntry::path"
        | "str::replace"
        | "String::replace" => Some(TypeId::STRING),
        "DirEntry::file_name" | "PathBuf::into_os_string" => {
            find_struct_like(table, "OsString").or(Some(TypeId::STRING))
        }
        "fs::read_dir" | "read_dir" => find_struct_like(table, "ReadDir")
            .and_then(|_| find_enum_like(table, "Result"))
            .or_else(|| find_enum_like(table, "Result")),
        "env::var"
        | "var"
        | "OsString::into_string"
        | "DirEntry::metadata"
        | "slice::binary_search"
        | "slice::binary_search_by"
        | "slice::binary_search_by_key"
        | "Vec::binary_search"
        | "str::parse"
        | "String::parse" => find_enum_like(table, "Result"),
        "env::vars" | "vars" => find_struct_like(table, "Vars"),
        "Command::envs" => find_struct_like(table, "Command"),
        "str::lines" | "String::lines" => find_struct_like(table, "Lines"),
        "str::chars" | "String::chars" => find_struct_like(table, "Chars"),
        "str::split" | "String::split" | "slice::split" | "Vec::split" => {
            find_struct_like(table, "Split")
        }
        "slice::windows" | "Vec::windows" => find_struct_like(table, "Windows"),
        "slice::chunks" | "slice::chunks_exact" | "Vec::chunks" => {
            find_struct_like(table, "Chunks")
        }
        "Iterator::enumerate" => find_struct_like(table, "Enumerate"),
        "Iterator::zip" => find_struct_like(table, "Zip"),
        "Iterator::filter_map" => find_struct_like(table, "FilterMap"),
        _ => match method {
            "enumerate" => find_struct_like(table, "Enumerate"),
            "zip" => find_struct_like(table, "Zip"),
            "filter_map" => find_struct_like(table, "FilterMap"),
            "any" | "all" => Some(TypeId::BOOL),
            "sort" | "sort_by" | "sort_by_key" | "sort_unstable" => Some(TypeId::UNIT),
            "binary_search" => find_enum_like(table, "Result"),
            "strip_prefix" | "strip_suffix" => find_enum_like(table, "Option"),
            "replace" if args.len() >= 2 => Some(TypeId::STRING),
            _ => return None,
        },
    };
    Some(res)
}

/// Verifies closure bounds (`FnMut`, `bool` predicate, `Ord` key) for Wave D4 higher-order
/// `Iterator` and `slice` methods.
pub(in crate::sema) fn verify_d4_higher_order_call(
    table: &AstTable,
    cname: &str,
    arg_tys: &[Option<TypeId>],
    call_span: Span,
    diags: &mut Vec<SemaDiagnostic>,
    check_trait_bound: &mut dyn FnMut(TypeId, &TraitBoundSpec) -> Option<SemaDiagnostic>,
) {
    if !is_std_rt_enabled(table) {
        return;
    }
    let method = cname.rsplit("::").next().unwrap_or(cname);
    if !matches!(
        method,
        "any" | "all" | "filter_map" | "sort_by_key" | "sort_by" | "map" | "filter" | "for_each"
    ) {
        return;
    }
    let Some(Some(cb_ty)) = arg_tys.last().copied() else {
        return;
    };
    if matches!(cb_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return;
    }

    let Some(cidx) = cb_ty.closure_idx() else {
        return;
    };
    let Some(cmeta) = table.cold.closure_meta(cidx) else {
        return;
    };
    if cmeta.fn_kind == ClosureFnKind::FnOnce {
        diags.push(
            SemaDiagnostic::error(
                "E0277",
                format!(
                    "Expected a closure implementing `FnMut` for `{}`, found `FnOnce`",
                    cname
                ),
                call_span,
            )
            .with_help(Some(
                "avoid moving captured non-Copy values out of the closure body".to_string(),
            )),
        );
    }

    if matches!(method, "any" | "all" | "filter")
        && !matches!(cmeta.return_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        && cmeta.return_ty != TypeId::BOOL
    {
        diags.push(SemaDiagnostic::error(
            "E0308",
            format!(
                "Mismatched predicate return type in `{}`: expected `bool`, found `{}`",
                cname,
                format_ty(table, cmeta.return_ty)
            ),
            call_span,
        ));
    }

    if method == "sort_by_key"
        && !matches!(cmeta.return_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
    {
        if cmeta.return_ty.is_float() {
            diags.push(
                SemaDiagnostic::error(
                    "E0277",
                    format!(
                        "The trait bound `{}: Ord` is not satisfied",
                        format_ty(table, cmeta.return_ty)
                    ),
                    call_span,
                )
                .with_help(Some(format!(
                    "floating-point type `{}` does not implement `Ord`",
                    format_ty(table, cmeta.return_ty)
                ))),
            );
        } else if let Some(ord_sym) = table
            .traits
            .iter()
            .find(|t| strip_trait_path(table.symbols.resolve(t.name)) == "Ord")
            .map(|t| t.name)
        {
            let bound = TraitBoundSpec {
                trait_name: ord_sym,
                type_args: Vec::new(),
                assoc_bindings: Vec::new(),
                higher_ranked_lifetimes: Vec::new(),
                is_negative: false,
                is_maybe: false,
                span: call_span,
            };
            if let Some(diag) = check_trait_bound(cmeta.return_ty, &bound) {
                diags.push(diag);
            }
        }
    }
}
