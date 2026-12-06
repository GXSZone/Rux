//! N-element tuple typing/indexing, extended `MatchPatKind` destructuring,
//! `match` guard type validation, and `let-else` divergence/binding checks.
//!
//! Boundary invariant: strictly downward-only on `super::{compat, pattern}`,
//! `super::super::diag`, and `crate::core` (never imports `sema::borrow`).

use super::super::diag::SemaReport;
use super::compat::{describe_type, infer_concrete_ty, parse_tuple_field_index, SemaBorrowEnv};
use super::elem_compat::is_placeholder_enum_name;
use super::pattern::{
    check_match_exhaustiveness, emit_enum_non_exhaustive_diag, emit_scalar_non_exhaustive_diag,
    emit_unknown_enum_variant_diag, resolve_enum_for_match,
};
use crate::core::cold_meta::{LetElseMeta, MatchArmExtMeta, MatchPatKind, TupleMeta};
use crate::core::pod_ast::{AstTable, EnumDef, ExprView, MatchArm};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Infers the `TypeId` of an N-element `ExprView::TupleLit`, returning `TypeId::UNIT` for `()`.
pub(in crate::sema) fn infer_tuple_lit_type(
    table: &AstTable,
    elems: &[ExprId],
    infer_elem: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<TypeId> {
    if elems.is_empty() {
        return Some(TypeId::UNIT);
    }
    let elem_tys: Vec<TypeId> = elems
        .iter()
        .map(|&e| infer_elem(e).unwrap_or(TypeId::UNKNOWN))
        .collect();
    let exact = (0u32..)
        .map_while(|i| table.cold.tuple_meta(i).map(|tm| (i, tm)))
        .find(|(_, tm)| tm.elem_types == elem_tys)
        .map(|(i, _)| TypeId::tuple(i));
    if exact.is_some() {
        return exact;
    }
    (0u32..)
        .map_while(|i| table.cold.tuple_meta(i).map(|tm| (i, tm)))
        .find(|(_, tm)| tuple_meta_matches_elems(table, tm, elems, &elem_tys))
        .map(|(i, _)| TypeId::tuple(i))
}

fn tuple_meta_matches_elems(
    table: &AstTable,
    tm: &TupleMeta,
    elems: &[ExprId],
    elem_tys: &[TypeId],
) -> bool {
    if tm.elem_types.len() != elem_tys.len() {
        return false;
    }
    tm.elem_types
        .iter()
        .zip(elem_tys.iter())
        .zip(elems.iter())
        .all(|((&expected, &actual), &eid)| {
            if expected == actual
                || matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T)
                || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T)
            {
                return true;
            }
            if expected.is_integer() && actual.is_integer() {
                let is_lit = matches!(
                    table.pod.expr_node(eid).map(|(v, _)| v),
                    Some(ExprView::IntLit(_) | ExprView::Int64Lit { .. })
                );
                if is_lit {
                    return true;
                }
            }
            if let (TypeKind::Enum(e1), TypeKind::Enum(e2)) =
                (expected.classify(), actual.classify())
            {
                if let (Some(ed1), Some(ed2)) = (table.enums.get(e1), table.enums.get(e2)) {
                    let n1 = table.symbols.resolve(ed1.name);
                    let n2 = table.symbols.resolve(ed2.name);
                    if (is_placeholder_enum_name(n1) || is_placeholder_enum_name(n2))
                        && (n1.contains("Option") && n2.contains("Option")
                            || n1.contains("Result") && n2.contains("Result"))
                    {
                        return true;
                    }
                }
            }
            false
        })
}

/// Resolves the element type of a tuple field index (`.0`..`.N` or `._0`..`._N`).
#[inline]
pub(in crate::sema) fn resolve_tuple_field_ty(
    table: &AstTable,
    base_ty: TypeId,
    field_name: &str,
) -> Option<TypeId> {
    let tmeta = base_ty.strip_ref().tuple_idx().and_then(|i| table.cold.tuple_meta(i))?;
    let idx = parse_tuple_field_index(field_name)?;
    tmeta.elem_types.get(idx).copied()
}

/// Resolves a `TypeKind::Enum` definition or falls back to `enum_name` lookup.
fn resolve_pat_enum_def<'a>(
    table: &'a AstTable,
    scrut_ty: Option<TypeId>,
    enum_name: SymbolId,
) -> Option<&'a EnumDef> {
    let base = scrut_ty.map(|t| t.strip_ref());
    base.and_then(|t| match t.classify() {
        TypeKind::Enum(idx) => table.enums.get(idx),
        _ => None,
    })
    .or_else(|| {
        if enum_name != SymbolId::NONE {
            let ename = table.symbols.resolve(enum_name);
            table.enums.iter().find(|e| {
                e.name == enum_name
                    || table.symbols.resolve(e.name) == ename
                    || table.symbols.resolve(e.name).ends_with(&format!("::{}", ename))
            })
        } else {
            None
        }
    })
}

/// Collects all bound variables `(sym, ty)` from a `MatchPatKind` tree against `scrut_ty`.
pub(in crate::sema) fn collect_match_pat_bindings(
    table: &AstTable,
    pat: &MatchPatKind,
    scrut_ty: TypeId,
    payload_info: Option<(TypeId, bool)>,
    out: &mut Vec<(SymbolId, TypeId)>,
) {
    let base_ty = scrut_ty.strip_ref();
    let ref_bk = scrut_ty.borrow_kind();
    let wrap_ref = |inner: TypeId| -> TypeId {
        match ref_bk {
            Some(bk) if inner != TypeId::UNKNOWN && !inner.is_explicit_ref() => {
                TypeId::ref_of_elem(inner, bk)
            }
            _ => inner,
        }
    };

    match pat {
        MatchPatKind::Binding(sym) => {
            if *sym != SymbolId::NONE {
                out.push((*sym, scrut_ty));
            }
        }
        MatchPatKind::Wildcard
        | MatchPatKind::IntLit(_)
        | MatchPatKind::CharLit(_)
        | MatchPatKind::BoolLit(_)
        | MatchPatKind::StrLit(_)
        | MatchPatKind::Range { .. } => {}
        MatchPatKind::Tuple(subpats) => {
            let elem_tys: Option<&[TypeId]> = base_ty
                .tuple_idx()
                .and_then(|i| table.cold.tuple_meta(i))
                .map(|m| m.elem_types.as_slice());
            for (idx, sp) in subpats.iter().enumerate() {
                let ety = elem_tys
                    .and_then(|ts| ts.get(idx).copied())
                    .map(wrap_ref)
                    .unwrap_or(TypeId::UNKNOWN);
                collect_match_pat_bindings(table, sp, ety, None, out);
            }
        }
        MatchPatKind::Variant {
            enum_name,
            variant_name,
            subpats,
        } => {
            let edef_opt = resolve_pat_enum_def(table, Some(scrut_ty), *enum_name);
            let vdef_opt = edef_opt.and_then(|ed| {
                let vname = table.symbols.resolve(*variant_name);
                ed.variants
                    .iter()
                    .find(|v| v.name == *variant_name || table.symbols.resolve(v.name) == vname)
            });
            let is_generic_opt_res = edef_opt.is_some_and(|ed| {
                let en = table.symbols.resolve(ed.name);
                en == "Option" || en == "Result"
            });
            for (idx, sp) in subpats.iter().enumerate() {
                let mut pty = vdef_opt
                    .and_then(|vd| vd.payload_types.get(idx).copied())
                    .filter(|&t| t != TypeId::UNKNOWN);
                if (pty.is_none() || is_generic_opt_res) && idx == 0 {
                    if let Some((pt, _)) = payload_info {
                        if pt != TypeId::UNKNOWN && (!is_generic_opt_res || pt != TypeId::I32) {
                            pty = Some(pt);
                        }
                    }
                }
                let eff_ty = pty.map(wrap_ref).unwrap_or(TypeId::UNKNOWN);
                collect_match_pat_bindings(table, sp, eff_ty, None, out);
            }
        }
        MatchPatKind::Or(alts) => {
            let mut merged: Vec<(SymbolId, TypeId)> = Vec::new();
            for (ai, alt) in alts.iter().enumerate() {
                let mut alt_binds = Vec::new();
                collect_match_pat_bindings(table, alt, scrut_ty, payload_info, &mut alt_binds);
                if ai == 0 {
                    merged = alt_binds;
                } else {
                    for (sym, ty) in alt_binds {
                        if let Some(existing) = merged.iter_mut().find(|(s, _)| *s == sym) {
                            if existing.1 == TypeId::UNKNOWN && ty != TypeId::UNKNOWN {
                                existing.1 = ty;
                            }
                        }
                    }
                }
            }
            out.extend(merged);
        }
    }
}

fn is_concrete_type(ty: TypeId) -> bool {
    !matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) && !ty.is_self_type()
}

/// Validates a `MatchPatKind` pattern tree against `scrut_ty` (`E0308` / `E0599` / `E0023` / `E0408`).
pub(in crate::sema) fn check_match_pat_against_type(
    table: &AstTable,
    pat: &MatchPatKind,
    scrut_ty: TypeId,
    span: Span,
    report: &mut SemaReport,
) {
    let base_ty = scrut_ty.strip_ref();
    match pat {
        MatchPatKind::Wildcard | MatchPatKind::Binding(_) => {}
        MatchPatKind::BoolLit(_) => {
            if is_concrete_type(base_ty) && base_ty != TypeId::BOOL {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pattern type: expected `{}`, found `bool`",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
        }
        MatchPatKind::StrLit(_) => {
            if is_concrete_type(base_ty)
                && !matches!(base_ty, TypeId::STR | TypeId::STRING | TypeId::BYTES)
                && base_ty.slice_elem_ty() != Some(TypeId::U8)
            {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pattern type: expected `{}`, found `&str`",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
        }
        MatchPatKind::IntLit(_) => {
            if is_concrete_type(base_ty) && !base_ty.is_integer() {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pattern type: expected `{}`, found integer",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
        }
        MatchPatKind::CharLit(_) => {
            if is_concrete_type(base_ty) && base_ty != TypeId::CHAR {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pattern type: expected `{}`, found `char`",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
        }
        MatchPatKind::Range {
            start,
            end,
            inclusive,
        } => {
            if is_concrete_type(base_ty) && !base_ty.is_integer() && base_ty != TypeId::CHAR {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched range pattern: expected integer or `char`, found `{}`",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
            let invalid_bounds = if *inclusive { start > end } else { start >= end };
            if invalid_bounds {
                report.push_simple(
                    "E0030",
                    format!(
                        "Lower range bound ({}) must be {} upper range bound ({})",
                        start,
                        if *inclusive { "<=" } else { "<" },
                        end
                    ),
                    span,
                );
            }
        }
        MatchPatKind::Tuple(subpats) => {
            if base_ty == TypeId::UNIT {
                if !subpats.is_empty() {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched tuple pattern arity: expected `()`, found {}-element tuple",
                            subpats.len()
                        ),
                        span,
                    );
                }
                return;
            }
            if let Some(tmeta) = base_ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
                if subpats.len() != tmeta.elem_types.len() {
                    report.push_simple(
                        "E0308",
                        format!(
                            "Mismatched tuple pattern arity: expected {} element(s) for `{}`, found {}",
                            tmeta.elem_types.len(),
                            describe_type(table, scrut_ty),
                            subpats.len()
                        ),
                        span,
                    );
                    return;
                }
                for (sub, &ety) in subpats.iter().zip(tmeta.elem_types.iter()) {
                    check_match_pat_against_type(table, sub, ety, span, report);
                }
            } else if is_concrete_type(base_ty) {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pattern type: expected `{}`, found tuple pattern",
                        describe_type(table, scrut_ty)
                    ),
                    span,
                );
            }
        }
        MatchPatKind::Variant {
            enum_name,
            variant_name,
            subpats,
        } => {
            check_variant_pat_against_type(table, *enum_name, *variant_name, subpats, scrut_ty, span, report);
        }
        MatchPatKind::Or(alts) => {
            let mut expected_syms: Option<HashSet<SymbolId>> = None;
            let mut expected_types: HashMap<SymbolId, TypeId> = HashMap::new();
            for alt in alts {
                check_match_pat_against_type(table, alt, scrut_ty, span, report);
                let mut binds = Vec::new();
                collect_match_pat_bindings(table, alt, scrut_ty, None, &mut binds);
                let alt_syms: HashSet<SymbolId> = binds.iter().map(|&(s, _)| s).collect();
                if let Some(ref exp) = expected_syms {
                    for &sym in exp.symmetric_difference(&alt_syms) {
                        report.push_simple(
                            "E0408",
                            format!(
                                "Variable `{}` is not bound in all patterns of `|` alternation",
                                table.symbols.resolve(sym)
                            ),
                            span,
                        );
                    }
                } else {
                    expected_syms = Some(alt_syms);
                }
                for (sym, ty) in binds {
                    if !is_concrete_type(ty) {
                        continue;
                    }
                    if let Some(&prev) = expected_types.get(&sym) {
                        if prev != ty && is_concrete_type(prev) {
                            report.push_simple(
                                "E0308",
                                format!(
                                    "Mismatched types for `{}` across `|` pattern alternatives: `{}` vs `{}`",
                                    table.symbols.resolve(sym),
                                    describe_type(table, prev),
                                    describe_type(table, ty)
                                ),
                                span,
                            );
                        }
                    } else {
                        expected_types.insert(sym, ty);
                    }
                }
            }
        }
    }
}

fn check_variant_pat_against_type(
    table: &AstTable,
    enum_name: SymbolId,
    variant_name: SymbolId,
    subpats: &[MatchPatKind],
    scrut_ty: TypeId,
    span: Span,
    report: &mut SemaReport,
) {
    let base_ty = scrut_ty.strip_ref();
    if subpats.is_empty() {
        if let TypeKind::Struct(sidx) = base_ty.classify() {
            if let Some(sdef) = table.structs.get(sidx) {
                let sname = table.symbols.resolve(sdef.name);
                let pname = table.symbols.resolve(enum_name);
                if sdef.name == enum_name || sname == pname || sname.ends_with(&format!("::{}", pname)) {
                    return;
                }
            }
        }
    }
    if is_concrete_type(base_ty) && !matches!(base_ty.classify(), TypeKind::Enum(_)) {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched pattern type: expected `{}`, found enum variant `{}`",
                describe_type(table, scrut_ty),
                table.symbols.resolve(variant_name)
            ),
            span,
        );
        return;
    }
    let Some(edef) = resolve_pat_enum_def(table, Some(base_ty), enum_name) else {
        return;
    };
    if enum_name != SymbolId::NONE {
        let ed_name = table.symbols.resolve(edef.name);
        let pat_ename = table.symbols.resolve(enum_name);
        let ed_short = ed_name.rsplit("::").next().unwrap_or(ed_name);
        let pat_short = pat_ename.rsplit("::").next().unwrap_or(pat_ename);
        let is_opt_pair = (ed_name == "Option" || ed_name.starts_with("__Option_"))
            && (pat_short == "Option" || pat_short.starts_with("__Option_"));
        let is_res_pair = (ed_name == "Result" || ed_name.starts_with("__Result_"))
            && (pat_short == "Result" || pat_short.starts_with("__Result_"));
        let is_mono_pair = ed_short == pat_short
            || ed_short.starts_with(&format!("{}__", pat_short))
            || pat_short.starts_with(&format!("{}__", ed_short));
        if edef.name != enum_name
            && ed_name != pat_ename
            && !ed_name.ends_with(&format!("::{}", pat_ename))
            && !is_opt_pair
            && !is_res_pair
            && !is_mono_pair
        {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched enum in pattern: expected `{}`, found `{}`",
                    ed_name, pat_ename
                ),
                span,
            );
            return;
        }
    }
    let vname = table.symbols.resolve(variant_name);
    let Some(vdef) = edef
        .variants
        .iter()
        .find(|v| v.name == variant_name || table.symbols.resolve(v.name) == vname)
    else {
        emit_unknown_enum_variant_diag(table, edef, vname, span, report);
        return;
    };
    if subpats.len() != vdef.payload_types.len() {
        report.push_simple(
            "E0023",
            format!(
                "Variant `{}::{}` has {} field(s), but pattern supplied {}",
                table.symbols.resolve(edef.name),
                vname,
                vdef.payload_types.len(),
                subpats.len()
            ),
            span,
        );
        return;
    }
    for (sub, &pty) in subpats.iter().zip(vdef.payload_types.iter()) {
        check_match_pat_against_type(table, sub, pty, span, report);
    }
}

/// Validates that a `match` arm guard expression evaluates to `bool` (`E0308`).
pub(in crate::sema) fn check_match_guard_expr(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    guard_expr: ExprId,
    span: Span,
    report: &mut SemaReport,
) {
    if guard_expr == ExprId::NONE {
        return;
    }
    if let Some(gty) = infer_concrete_ty(table, env, guard_expr) {
        if gty != TypeId::BOOL && gty != TypeId::NEVER {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in `match` guard: expected `bool`, found `{}`",
                    describe_type(table, gty)
                ),
                span,
            );
        }
    }
}

/// Looks up any out-of-line `MatchArmExtMeta` descriptors matching the given arms.
pub(in crate::sema) fn find_match_arm_ext(
    table: &AstTable,
    arm: &MatchArm,
) -> Option<MatchArmExtMeta> {
    table.cold.match_arm_ext_by_span(arm.span).cloned()
}

/// Checks `match` pattern validity and exhaustiveness, using `MatchArmExtMeta` when present
/// and falling back to [`check_match_exhaustiveness`] otherwise.
pub(in crate::sema) fn check_extended_match(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    scrut_ty: Option<TypeId>,
    arms: &[MatchArm],
    span: Span,
    report: &mut SemaReport,
) {
    let ext_arms: Vec<Option<MatchArmExtMeta>> =
        arms.iter().map(|a| find_match_arm_ext(table, a)).collect();
    if ext_arms.iter().all(|e| e.is_none()) {
        check_match_exhaustiveness(table, var_enums, scrutinee, scrut_ty, arms, span, report);
        return;
    }
    if arms.is_empty() {
        report.push_simple("E0004", "Non-exhaustive `match`: empty match arms".into(), span);
        return;
    }

    let eff_scrut = scrut_ty.unwrap_or(TypeId::UNKNOWN);
    for (arm, ext_opt) in arms.iter().zip(ext_arms.iter()) {
        if let Some(ext) = ext_opt {
            check_match_pat_against_type(table, &ext.pat, eff_scrut, arm.span, report);
        }
    }

    if is_extended_match_exhaustive(table, var_enums, scrutinee, eff_scrut, arms, &ext_arms) {
        return;
    }
    let enum_idx_opt = if let TypeKind::Enum(idx) = eff_scrut.strip_ref().classify() {
        Some(idx)
    } else {
        resolve_enum_for_match(table, var_enums, scrutinee, Some(eff_scrut), arms)
    };
    if let Some(eidx) = enum_idx_opt {
        let covered = covered_enum_variants_ext(table, eidx, arms, &ext_arms);
        if emit_enum_non_exhaustive_diag(table, eidx, &covered, span, report) {
            return;
        }
    } else if eff_scrut.strip_ref().is_integer() {
        emit_scalar_non_exhaustive_diag(span, report);
        return;
    }
    report.push_simple(
        "E0004",
        format!(
            "Non-exhaustive patterns in `match` on `{}`",
            if eff_scrut == TypeId::UNKNOWN {
                "_".to_string()
            } else {
                describe_type(table, eff_scrut)
            }
        ),
        span,
    );
}

fn flatten_or_pats<'a>(pat: &'a MatchPatKind, out: &mut Vec<&'a MatchPatKind>) {
    match pat {
        MatchPatKind::Or(alts) => {
            for a in alts {
                flatten_or_pats(a, out);
            }
        }
        other => out.push(other),
    }
}

fn covered_enum_variants_ext(
    table: &AstTable,
    enum_idx: usize,
    arms: &[MatchArm],
    ext_arms: &[Option<MatchArmExtMeta>],
) -> HashSet<String> {
    let mut covered = HashSet::new();
    let mut variant_rows: HashMap<String, Vec<Vec<MatchPatKind>>> = HashMap::new();
    for (arm, ext_opt) in arms.iter().zip(ext_arms.iter()) {
        match ext_opt {
            Some(ext) if ext.guard.is_none() => {
                let mut alts = Vec::new();
                flatten_or_pats(&ext.pat, &mut alts);
                for p in alts {
                    if let MatchPatKind::Variant { variant_name, subpats, .. } = p {
                        let vn = table.symbols.resolve(*variant_name).to_string();
                        if subpats.iter().all(pat_is_irrefutable) {
                            covered.insert(vn);
                        } else {
                            variant_rows.entry(vn).or_default().push(subpats.clone());
                        }
                    }
                }
            }
            None if arm.variant_name != SymbolId::NONE => {
                covered.insert(table.symbols.resolve(arm.variant_name).to_string());
            }
            _ => {}
        }
    }
    if let Some(edef) = table.enums.get(enum_idx) {
        for vdef in &edef.variants {
            let vn = table.symbols.resolve(vdef.name);
            if covered.contains(vn) {
                continue;
            }
            if let Some(rows_owned) = variant_rows.get(vn) {
                let rows: Vec<&[MatchPatKind]> = rows_owned
                    .iter()
                    .filter(|r| r.len() == vdef.payload_types.len())
                    .map(|r| r.as_slice())
                    .collect();
                if !rows.is_empty() && tuple_rows_exhaustive(table, &rows, &vdef.payload_types) {
                    covered.insert(vn.to_string());
                }
            }
        }
    }
    covered
}

fn pat_is_irrefutable(pat: &MatchPatKind) -> bool {
    match pat {
        MatchPatKind::Wildcard | MatchPatKind::Binding(_) => true,
        MatchPatKind::Tuple(subs) => subs.iter().all(pat_is_irrefutable),
        MatchPatKind::Or(alts) => alts.iter().any(pat_is_irrefutable),
        _ => false,
    }
}

fn is_extended_match_exhaustive(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    scrut_ty: TypeId,
    arms: &[MatchArm],
    ext_arms: &[Option<MatchArmExtMeta>],
) -> bool {
    let mut unguarded_pats: Vec<&MatchPatKind> = Vec::new();
    let mut legacy_covered_variants: HashSet<SymbolId> = HashSet::new();

    for (arm, ext_opt) in arms.iter().zip(ext_arms.iter()) {
        match ext_opt {
            Some(ext) => {
                if ext.guard.is_some() {
                    continue;
                }
                if pat_is_irrefutable(&ext.pat) {
                    return true;
                }
                flatten_or_pats(&ext.pat, &mut unguarded_pats);
            }
            None => {
                if arm.is_wildcard {
                    return true;
                }
                if arm.variant_name != SymbolId::NONE {
                    legacy_covered_variants.insert(arm.variant_name);
                }
            }
        }
    }

    let base_ty = scrut_ty.strip_ref();
    if base_ty == TypeId::BOOL {
        let mut has_true = false;
        let mut has_false = false;
        for p in unguarded_pats {
            match p {
                MatchPatKind::BoolLit(true) => has_true = true,
                MatchPatKind::BoolLit(false) => has_false = true,
                p if pat_is_irrefutable(p) => return true,
                _ => {}
            }
        }
        return has_true && has_false;
    }

    if base_ty == TypeId::U8 {
        return integer_ranges_cover(&unguarded_pats, 0, 255);
    }

    if let Some(tmeta) = base_ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        return tuple_pats_exhaustive(table, &unguarded_pats, &tmeta.elem_types);
    }

    let enum_idx_opt = if let TypeKind::Enum(idx) = base_ty.classify() {
        Some(idx)
    } else {
        super::pattern::resolve_enum_for_match(table, var_enums, scrutinee, Some(scrut_ty), arms)
    };
    if let Some(eidx) = enum_idx_opt {
        if let Some(edef) = table.enums.get(eidx) {
            let covered = covered_enum_variants_ext(table, eidx, arms, ext_arms);
            for p in &unguarded_pats {
                if pat_is_irrefutable(p) {
                    return true;
                }
            }
            return edef
                .variants
                .iter()
                .all(|v| covered.contains(table.symbols.resolve(v.name)));
        }
    }

    false
}

fn integer_ranges_cover(pats: &[&MatchPatKind], min_val: i64, max_val: i64) -> bool {
    let mut intervals: Vec<(i64, i64)> = Vec::new();
    for p in pats {
        match p {
            MatchPatKind::IntLit(v) => intervals.push((*v, *v)),
            MatchPatKind::Range {
                start,
                end,
                inclusive,
            } => {
                let hi = if *inclusive { *end } else { end.saturating_sub(1) };
                if *start <= hi {
                    intervals.push((*start, hi));
                }
            }
            other if pat_is_irrefutable(other) => return true,
            _ => {}
        }
    }
    intervals.sort_unstable();
    let mut covered_to = min_val - 1;
    for (lo, hi) in intervals {
        if lo > covered_to + 1 {
            return false;
        }
        covered_to = covered_to.max(hi);
        if covered_to >= max_val {
            return true;
        }
    }
    covered_to >= max_val
}

fn tuple_pats_exhaustive(
    table: &AstTable,
    pats: &[&MatchPatKind],
    elem_types: &[TypeId],
) -> bool {
    if elem_types.is_empty() {
        return !pats.is_empty();
    }
    let mut tuple_rows: Vec<&[MatchPatKind]> = Vec::new();
    for p in pats {
        if pat_is_irrefutable(p) {
            return true;
        }
        if let MatchPatKind::Tuple(subs) = p {
            if subs.len() == elem_types.len() {
                tuple_rows.push(subs.as_slice());
            }
        }
    }
    if tuple_rows.is_empty() {
        return false;
    }
    tuple_rows_exhaustive(table, &tuple_rows, elem_types)
}

fn tuple_rows_exhaustive(
    table: &AstTable,
    rows: &[&[MatchPatKind]],
    elem_types: &[TypeId],
) -> bool {
    if rows.is_empty() {
        return false;
    }
    if elem_types.is_empty() {
        return true;
    }
    let first_ty = elem_types[0].strip_ref();
    if first_ty == TypeId::BOOL {
        for expected in [false, true] {
            let sub: Vec<&[MatchPatKind]> = rows
                .iter()
                .filter(|r| match &r[0] {
                    MatchPatKind::BoolLit(b) => *b == expected,
                    p => pat_is_irrefutable(p),
                })
                .map(|r| &r[1..])
                .collect();
            if !tuple_rows_exhaustive(table, &sub, &elem_types[1..]) {
                return false;
            }
        }
        return true;
    }
    if let TypeKind::Enum(eidx) = first_ty.classify() {
        if let Some(edef) = table.enums.get(eidx) {
            if !edef.variants.is_empty() && edef.variants.len() <= 32 {
                for v in &edef.variants {
                    let vn = table.symbols.resolve(v.name);
                    let sub: Vec<&[MatchPatKind]> = rows
                        .iter()
                        .filter(|r| {
                            let mut alts = Vec::new();
                            flatten_or_pats(&r[0], &mut alts);
                            alts.into_iter().any(|p| match p {
                                MatchPatKind::Variant { variant_name, subpats, .. } => {
                                    (*variant_name == v.name || table.symbols.resolve(*variant_name) == vn)
                                        && subpats.iter().all(pat_is_irrefutable)
                                }
                                other => pat_is_irrefutable(other),
                            })
                        })
                        .map(|r| &r[1..])
                        .collect();
                    if !tuple_rows_exhaustive(table, &sub, &elem_types[1..]) {
                        return false;
                    }
                }
                return true;
            }
        }
    }
    let sub: Vec<&[MatchPatKind]> = rows
        .iter()
        .filter(|r| pat_is_irrefutable(&r[0]))
        .map(|r| &r[1..])
        .collect();
    tuple_rows_exhaustive(table, &sub, &elem_types[1..])
}

/// Validates a `StmtView::LetElse(le_idx)` statement:
/// - verifies the `else` block strictly diverges (`!`) (`E0308`)
/// - validates `pat` against `init_ty` (`E0308` / `E0599`)
/// - returns the outer-scope pattern bindings `(SymbolId, TypeId)`
pub(in crate::sema) fn check_let_else_meta(
    table: &AstTable,
    meta: &LetElseMeta,
    init_ty: TypeId,
    else_diverges: bool,
    report: &mut SemaReport,
) -> Vec<(SymbolId, TypeId)> {
    if !else_diverges {
        report.push_rich(
            "E0308",
            "`else` clause of `let...else` does not diverge".to_string(),
            meta.span,
            Vec::new(),
            Some(
                "expected `!` in `else` branch (must `return`, `break`, `continue`, `loop`, or panic)"
                    .to_string(),
            ),
            None,
        );
    }
    check_match_pat_against_type(table, &meta.pat, init_ty, meta.span, report);
    let mut bindings = Vec::new();
    collect_match_pat_bindings(table, &meta.pat, init_ty, None, &mut bindings);
    bindings
}
