//! # DP3 `sema::pattern` — Pattern Exhaustiveness and Variant Resolution Engine
//!
//! Boundary invariant: strictly downward-only on `super::diagnostic` and `crate::core`.
//! Verifies enum variant validity (`E0599`) and match exhaustiveness (`E0004`) with Fix-It stubs.

use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use crate::core::pod_ast::{AstTable, EnumDef, ExprView, MatchArm};
use crate::core::{ExprId, Span, SymbolId, TypeKind};
use std::collections::{HashMap, HashSet};

pub(super) fn resolve_enum_for_match(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    arms: &[MatchArm],
) -> Option<usize> {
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

pub(super) fn check_match_exhaustiveness(
    table: &AstTable,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    arms: &[MatchArm],
    span: Span,
    report: &mut SemaReport,
) {
    if arms.is_empty() {
        report.push_simple("E0004", "Non-exhaustive `match`: empty match arms".into(), span);
        return;
    }
    let has_wildcard = arms.iter().any(|a| a.is_wildcard);
    if let Some(enum_idx) = resolve_enum_for_match(table, var_enums, scrutinee, arms) {
        let edef: &EnumDef = &table.enums[enum_idx];
        let enum_label = table.symbols.resolve(edef.name);
        let variant_names: Vec<&str> = edef
            .variants
            .iter()
            .map(|v| table.symbols.resolve(v.name))
            .collect();
        let mut covered = HashSet::new();
        for arm in arms {
            if arm.is_wildcard {
                continue;
            }
            if let Some(vdef) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                covered.insert(vdef.name);
            } else {
                let v_raw = table.symbols.resolve(arm.variant_name);
                let suggested = suggest_closest(v_raw, variant_names.iter().copied());
                let help = suggested.map(|sug| format!("did you mean `{}::{}`?", enum_label, sug));
                let fix = suggested.map(|sug| CodeFix {
                    title: format!("Replace variant with `{}::{}`", enum_label, sug),
                    span: arm.span,
                    replacement: format!("{}::{} => 0", enum_label, sug),
                });
                report.push_rich(
                    "E0599",
                    format!("Unknown variant `{}` for enum `{}`", v_raw, enum_label),
                    arm.span,
                    Vec::new(),
                    help,
                    fix,
                );
            }
        }
        if !has_wildcard {
            let mut missing_names = Vec::new();
            let mut stub_arms = Vec::new();
            for vdef in &edef.variants {
                if !covered.contains(&vdef.name) {
                    let vname = table.symbols.resolve(vdef.name);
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
            if !missing_names.is_empty() {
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
            }
        }
    } else if !has_wildcard {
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
}
