//! # DP3 `sema::pattern` — Pattern Exhaustiveness and Variant Resolution Engine
//!
//! Boundary invariant: strictly downward-only on `super::diagnostic` and `crate::core`.
//! Verifies enum variant validity (`E0599`) and match exhaustiveness (`E0004`) with Fix-It stubs.

use super::super::diag::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::describe_type;
use crate::core::pod_ast::{AstTable, EnumDef, ExprView, MatchArm};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

fn enums_compatible_for_match(table: &AstTable, scrut_eidx: usize, arm_enum: SymbolId) -> bool {
    if arm_enum == SymbolId::NONE {
        return true;
    }
    let Some(edef) = table.enums.get(scrut_eidx) else {
        return false;
    };
    if edef.name == arm_enum {
        return true;
    }
    let scrut_name = table.symbols.resolve(edef.name);
    let arm_name = table.symbols.resolve(arm_enum);
    if scrut_name == arm_name {
        return true;
    }
    let is_opt = |n: &str| n == "Option" || n.starts_with("__Option_");
    let is_res = |n: &str| n == "Result" || n.starts_with("__Result_");
    if (is_opt(scrut_name) && is_opt(arm_name)) || (is_res(scrut_name) && is_res(arm_name)) {
        return true;
    }
    scrut_name.ends_with(&format!("::{}", arm_name))
        || arm_name.ends_with(&format!("::{}", scrut_name))
}

pub(in crate::sema) fn resolve_enum_for_match(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    scrut_ty: Option<TypeId>,
    arms: &[MatchArm],
) -> Option<usize> {
    if let Some(sty) = scrut_ty {
        if let TypeKind::Enum(idx) = sty.classify() {
            if idx < table.enums.len() {
                return Some(idx);
            }
        }
    }
    for arm in arms {
        if arm.enum_name != SymbolId::NONE {
            if let Some(idx) = table.enums.iter().position(|e| e.name == arm.enum_name) {
                return Some(idx);
            }
        }
    }
    match table.pod.expr_node(scrutinee).map(|(v, _)| v) {
        Some(ExprView::Var(sym)) => var_enums.get(&sym).copied(),
        Some(ExprView::EnumInit { enum_name, .. }) => {
            table.enums.iter().position(|e| e.name == enum_name)
        }
        Some(ExprView::Call { callee, .. }) => table
            .functions
            .iter()
            .find(|f| f.name == callee)
            .and_then(|f| match f.return_ty.classify() {
                TypeKind::Enum(idx) => Some(idx),
                _ => None,
            }),
        _ => None,
    }
}

pub(in crate::sema) fn check_match_exhaustiveness(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    scrut_ty: Option<TypeId>,
    arms: &[MatchArm],
    span: Span,
    report: &mut SemaReport,
) {
    if arms.is_empty() {
        report.push_simple("E0004", "Non-exhaustive `match`: empty match arms".into(), span);
        return;
    }
    let is_enum_variant_arm = |arm: &MatchArm| -> bool {
        !arm.is_wildcard
            && (arm.enum_name != SymbolId::NONE
                || (arm.variant_name != SymbolId::NONE
                    && table.symbols.resolve(arm.variant_name).parse::<i32>().is_err()))
    };
    if let Some(sty) = scrut_ty {
        if !matches!(sty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
            match sty.classify() {
                TypeKind::Enum(scrut_eidx) => {
                    if let Some(bad_arm) = arms
                        .iter()
                        .find(|a| !a.is_wildcard && !enums_compatible_for_match(table, scrut_eidx, a.enum_name))
                    {
                        let actual_desc = describe_type(table, sty);
                        let expected_desc = table.symbols.resolve(bad_arm.enum_name);
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `match`: expected enum `{}`, found `{}`",
                                expected_desc, actual_desc
                            ),
                            bad_arm.span,
                        );
                        return;
                    }
                }
                _ => {
                    if let Some(bad_arm) = arms.iter().find(|a| is_enum_variant_arm(a)) {
                        let actual_desc = describe_type(table, sty);
                        let expected_desc = if bad_arm.enum_name != SymbolId::NONE {
                            format!("enum `{}`", table.symbols.resolve(bad_arm.enum_name))
                        } else {
                            "an enum".to_string()
                        };
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `match`: expected {}, found `{}`",
                                expected_desc, actual_desc
                            ),
                            bad_arm.span,
                        );
                        return;
                    }
                }
            }
        }
    }
    let has_wildcard = arms.iter().any(|a| a.is_wildcard);
    if let Some(enum_idx) = resolve_enum_for_match(table, var_enums, scrutinee, scrut_ty, arms) {
        let edef: &EnumDef = &table.enums[enum_idx];
        let mut covered = HashSet::new();
        for arm in arms {
            if arm.is_wildcard {
                continue;
            }
            if let Some(vdef) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                covered.insert(vdef.name);
            } else {
                let v_raw = table.symbols.resolve(arm.variant_name);
                emit_unknown_enum_variant_diag(table, edef, v_raw, arm.span, report);
            }
        }
        if !has_wildcard {
            emit_enum_non_exhaustive_diag(
                table,
                enum_idx,
                &covered
                    .iter()
                    .map(|&s| table.symbols.resolve(s).to_string())
                    .collect(),
                span,
                report,
            );
        }
    } else if !has_wildcard {
        emit_scalar_non_exhaustive_diag(span, report);
    }
}

/// Emits `E0599` for an unknown enum variant with a closest-name suggestion and `CodeFix`.
pub(super) fn emit_unknown_enum_variant_diag(
    table: &AstTable,
    edef: &EnumDef,
    bad_variant: &str,
    span: Span,
    report: &mut SemaReport,
) {
    let enum_label = table.symbols.resolve(edef.name);
    let variant_names: Vec<&str> = edef
        .variants
        .iter()
        .map(|v| table.symbols.resolve(v.name))
        .collect();
    let suggested = suggest_closest(bad_variant, variant_names.iter().copied());
    let help = suggested.map(|sug| format!("did you mean `{}::{}`?", enum_label, sug));
    let fix = suggested.map(|sug| CodeFix {
        title: format!("Replace variant with `{}::{}`", enum_label, sug),
        span,
        replacement: format!("{}::{} => 0", enum_label, sug),
    });
    report.push_rich(
        "E0599",
        format!("Unknown variant `{}` for enum `{}`", bad_variant, enum_label),
        span,
        Vec::new(),
        help,
        fix,
    );
}

/// Emits `E0004` for a non-exhaustive scalar `match` with a `_ => 0` wildcard `CodeFix`.
pub(super) fn emit_scalar_non_exhaustive_diag(span: Span, report: &mut SemaReport) {
    let insert_pos = span.end.saturating_sub(1);
    report.push_rich(
        "E0004",
        "Non-exhaustive scalar `match`: wildcard `_` arm required".into(),
        span,
        Vec::new(),
        Some("scalar integer `match` requires a catch-all `_ => ...` arm".into()),
        Some(CodeFix {
            title: "Add wildcard `_ => 0` arm".into(),
            span: Span::new(insert_pos, insert_pos),
            replacement: " _ => 0, ".into(),
        }),
    );
}

/// Emits an `E0004` non-exhaustive enum `match` diagnostic with a `CodeFix` inserting missing arms.
pub(super) fn emit_enum_non_exhaustive_diag(
    table: &AstTable,
    enum_idx: usize,
    covered_names: &HashSet<String>,
    span: Span,
    report: &mut SemaReport,
) -> bool {
    let Some(edef) = table.enums.get(enum_idx) else {
        return false;
    };
    let enum_label = table.symbols.resolve(edef.name);
    let mut missing_names = Vec::new();
    let mut stub_arms = Vec::new();
    for vdef in &edef.variants {
        let vname = table.symbols.resolve(vdef.name);
        if !covered_names.contains(vname) {
            missing_names.push(vname);
            if vdef.payload_types.is_empty() {
                stub_arms.push(format!("{}::{} => 0,", enum_label, vname));
            } else {
                let binds: Vec<String> = (0..vdef.payload_types.len())
                    .map(|i| format!("v{}", i))
                    .collect();
                stub_arms.push(format!(
                    "{}::{}({}) => 0,",
                    enum_label,
                    vname,
                    binds.join(", ")
                ));
            }
        }
    }
    if missing_names.is_empty() {
        return false;
    }
    let insert_pos = span.end.saturating_sub(1);
    let patch = format!(" {} ", stub_arms.join(" "));
    report.push_rich(
        "E0004",
        format!(
            "Non-exhaustive patterns on `{}`: missing `{}`",
            enum_label,
            missing_names.join("`, `")
        ),
        span,
        vec![DiagnosticLabel {
            span: edef.name_span,
            message: format!("enum `{}` defined here", enum_label),
        }],
        Some(format!("ensure all variants are handled: {}", stub_arms.join(" "))),
        Some(CodeFix {
            title: format!("Add missing `{}` match arms", enum_label),
            span: Span::new(insert_pos, insert_pos),
            replacement: patch,
        }),
    );
    true
}
