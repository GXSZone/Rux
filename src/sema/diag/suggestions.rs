//! Core diagnostic suggestion helpers, Damerau-Levenshtein typo lookups,
//! and causal span/label/help alignment across `E0382`, `E0502`, `E0277`,
//! `E0308`, `E0004`, `E0425`, `E0599`, and `E0609`.

use super::{suggest_closest, CodeFix, DiagnosticLabel, SemaDiagnostic, SemaReport};
use crate::core::pod_ast::AstTable;
use crate::core::Span;

const ATOMIC_METHODS: &[&str] = &[
    "load",
    "store",
    "swap",
    "compare_exchange",
    "compare_exchange_weak",
    "fetch_add",
    "fetch_sub",
    "fetch_and",
    "fetch_or",
    "fetch_xor",
];

/// Computes the closest identifier together with its Damerau-Levenshtein distance.
pub fn suggest_closest_with_distance<'a>(
    typo: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<(&'a str, usize)> {
    let best = suggest_closest(typo, candidates)?;
    Some((best, super::edit_distance(typo, best)))
}

/// Suggests a similarly named local variable using Damerau-Levenshtein distance.
pub fn suggest_local_variable<'a>(
    typo: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<(&'a str, String)> {
    let best = suggest_closest(typo, candidates)?;
    Some((
        best,
        format!("a local variable with a similar name exists: `{}`", best),
    ))
}

/// Suggests the closest method name and builds a `CodeFix` replacement at `span`.
pub fn suggest_method<'a>(
    type_name: &str,
    method: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    span: Span,
) -> Option<(String, CodeFix)> {
    let best = suggest_closest(method, candidates)?;
    let help = if type_name.is_empty() {
        format!("there is a method with a similar name: `{}`", best)
    } else {
        format!(
            "there is a method on `{}` with a similar name: `{}`",
            type_name, best
        )
    };
    let fix = CodeFix {
        title: format!("Replace method `{}` with `{}`", method, best),
        span,
        replacement: best.to_string(),
    };
    Some((help, fix))
}

/// Suggests the closest struct or union field name and builds a `CodeFix` at `span`.
pub fn suggest_field<'a>(
    owner_name: &str,
    field: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    span: Span,
) -> Option<(String, CodeFix)> {
    let best = suggest_closest(field, candidates)?;
    let help = if owner_name.is_empty() {
        format!("a field with a similar name exists: `{}`", best)
    } else {
        format!("did you mean field `{}` on `{}`?", best, owner_name)
    };
    let f_start = span.end.saturating_sub(field.len() as u32);
    let fix_span = if f_start >= span.start {
        Span::new(f_start, span.end)
    } else {
        span
    };
    let fix = CodeFix {
        title: format!("Replace field with `{}`", best),
        span: fix_span,
        replacement: best.to_string(),
    };
    Some((help, fix))
}

fn extract_backtick_tokens(msg: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = msg;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else {
            break;
        };
        out.push(&after[..end]);
        rest = &after[end + 1..];
    }
    out
}

fn ensure_primary_label(
    labels: &mut Vec<DiagnosticLabel>,
    span: Span,
    build_msg: impl FnOnce() -> String,
) {
    if !labels.iter().any(|l| l.span == span) {
        labels.push(DiagnosticLabel {
            span,
            message: build_msg(),
        });
    }
}

fn strip_path_prefix(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

fn enrich_e0382(diag: &mut SemaDiagnostic) {
    ensure_primary_label(&mut diag.labels, diag.span, || {
        "value used here after move".to_string()
    });
    if diag.help.is_none() {
        diag.help = Some(
            "borrow `&...` instead of moving, or clone if ownership is required".to_string(),
        );
    }
}

fn enrich_e0502(diag: &mut SemaDiagnostic) {
    ensure_primary_label(&mut diag.labels, diag.span, || {
        "conflicting borrow occurs here".to_string()
    });
    if diag.help.is_none() {
        diag.help = Some(
            "end the existing borrow before creating a conflicting borrow".to_string(),
        );
    }
}

fn enrich_e0277(table: &AstTable, diag: &mut SemaDiagnostic) {
    let tokens = extract_backtick_tokens(&diag.message);
    let bound_hint = tokens.first().copied().unwrap_or("trait bound").to_string();
    ensure_primary_label(&mut diag.labels, diag.span, || {
        format!("the trait bound `{}` is not satisfied", bound_hint)
    });
    if let Some((_, trait_part)) = bound_hint.split_once(':') {
        let tshort = strip_path_prefix(trait_part.trim().split('<').next().unwrap_or(""));
        if let Some(tdef) = table
            .traits
            .iter()
            .find(|t| strip_path_prefix(table.symbols.resolve(t.name)) == tshort)
        {
            if tdef.name_span != Span::default()
                && tdef.name_span != diag.span
                && !diag.labels.iter().any(|l| l.span == tdef.name_span)
            {
                diag.labels.push(DiagnosticLabel {
                    span: tdef.name_span,
                    message: format!("trait `{}` defined here", tshort),
                });
            }
        }
    }
    if diag.help.as_deref().is_none_or(|h| h.trim().is_empty()) {
        diag.help = Some(format!(
            "consider implementing the required trait or adding a bound for `{}`",
            bound_hint
        ));
    }
}

fn enrich_e0308(diag: &mut SemaDiagnostic) {
    let tokens = extract_backtick_tokens(&diag.message);
    let has_ref_tok = tokens.iter().any(|t| t.starts_with('&'));
    ensure_primary_label(&mut diag.labels, diag.span, || {
        match (tokens.first(), tokens.get(1)) {
            (Some(exp), Some(act)) => format!("expected `{}`, found `{}`", exp, act),
            _ => "mismatched types".to_string(),
        }
    });
    if diag.help.is_none() {
        let msg = diag.message.as_str();
        let hint = if msg.contains("f32") || msg.contains("f64") {
            "use an explicit `as` cast between numeric types (e.g. `val as f64`)"
        } else if msg.contains("reference") || has_ref_tok {
            "try adding `&` / `&mut` or dereferencing with `*`"
        } else {
            "ensure the expression type matches the expected annotation or signature"
        };
        diag.help = Some(hint.to_string());
    }
}

fn enrich_e0004(diag: &mut SemaDiagnostic) {
    ensure_primary_label(&mut diag.labels, diag.span, || {
        "patterns not covered".to_string()
    });
    if diag.help.is_none() {
        diag.help = Some(
            "ensure all possible cases are handled by adding missing arms or a `_ => ...` wildcard"
                .to_string(),
        );
    }
}

fn enrich_e0425(table: &AstTable, diag: &mut SemaDiagnostic) {
    if let Some(existing_help) = diag.help.as_deref() {
        let msg = if existing_help.contains("did you mean local variable") {
            "not found in this scope; a local variable with a similar name exists"
        } else {
            "not found in this scope"
        };
        ensure_primary_label(&mut diag.labels, diag.span, || msg.to_string());
        return;
    }

    ensure_primary_label(&mut diag.labels, diag.span, || {
        "not found in this scope".to_string()
    });
    let tokens = extract_backtick_tokens(&diag.message);
    let Some(&missing_name) = tokens.first() else {
        return;
    };
    let mut candidates: Vec<&str> = Vec::new();
    for f in &table.functions {
        candidates.push(table.symbols.resolve(f.name));
    }
    for c in &table.constants {
        candidates.push(table.symbols.resolve(c.name));
    }
    for imp in &table.imports {
        if let Some(item) = imp.item_name {
            candidates.push(table.symbols.resolve(item));
        }
    }
    if let Some((best, msg)) = suggest_local_variable(missing_name, candidates.iter().copied()) {
        diag.help = Some(msg);
        if diag.fix.is_none() {
            let end = (diag.span.start + missing_name.len() as u32).min(diag.span.end);
            diag.fix = Some(CodeFix {
                title: format!("Replace with `{}`", best),
                span: Span::new(diag.span.start, end.max(diag.span.start)),
                replacement: best.to_string(),
            });
        }
    }
}

fn collect_method_candidates<'a>(table: &'a AstTable, owner_name: &str) -> Vec<&'a str> {
    let mut cands = Vec::new();
    if owner_name.contains("Atomic") {
        cands.extend_from_slice(ATOMIC_METHODS);
    }
    let dyn_trait_name = owner_name.strip_prefix("dyn ").unwrap_or(owner_name);
    for text in table.cold.pools().trait_exts {
        if strip_path_prefix(table.symbols.resolve(text.name)) == strip_path_prefix(dyn_trait_name)
        {
            for m in &text.methods {
                cands.push(strip_path_prefix(table.symbols.resolve(m.name)));
            }
        }
    }
    for t in &table.traits {
        if strip_path_prefix(table.symbols.resolve(t.name)) == strip_path_prefix(dyn_trait_name) {
            for &m in &t.required_methods {
                cands.push(strip_path_prefix(table.symbols.resolve(m)));
            }
        }
    }
    let owner_prefix = format!("{}::", strip_path_prefix(owner_name));
    for f in &table.functions {
        let fname = table.symbols.resolve(f.name);
        if let Some(short) = fname.strip_prefix(&owner_prefix) {
            cands.push(short);
        }
    }
    cands
}

fn enrich_e0599(table: &AstTable, diag: &mut SemaDiagnostic) {
    let is_variant = diag.message.contains("Unknown variant");
    ensure_primary_label(&mut diag.labels, diag.span, || {
        if is_variant {
            "unknown enum variant".to_string()
        } else {
            "method not found".to_string()
        }
    });
    if diag.help.is_some() {
        return;
    }
    let tokens = extract_backtick_tokens(&diag.message);
    let Some(&raw_method) = tokens.first() else {
        return;
    };
    let method_short = strip_path_prefix(raw_method);
    let owner = tokens.get(1).copied().unwrap_or("");
    let cands = collect_method_candidates(table, owner);
    if let Some((help, fix)) = suggest_method(owner, method_short, cands, diag.span) {
        diag.help = Some(help);
        if diag.fix.is_none() {
            diag.fix = Some(fix);
        }
    }
}

fn enrich_e0609(table: &AstTable, diag: &mut SemaDiagnostic) {
    ensure_primary_label(&mut diag.labels, diag.span, || {
        "unknown field".to_string()
    });
    let tokens = extract_backtick_tokens(&diag.message);
    let Some(&field_name) = tokens.first() else {
        return;
    };
    let owner_name = tokens.get(1).copied().unwrap_or("");
    let owner_short = strip_path_prefix(owner_name);

    let mut field_cands: Vec<&str> = Vec::new();
    let mut def_span: Option<Span> = None;
    for s in &table.structs {
        if strip_path_prefix(table.symbols.resolve(s.name)) == owner_short {
            def_span = Some(s.name_span);
            for f in &s.fields {
                field_cands.push(table.symbols.resolve(f.name));
            }
        }
    }
    for u in table.cold.pools().unions {
        if strip_path_prefix(table.symbols.resolve(u.name)) == owner_short {
            def_span = Some(u.name_span);
            for f in &u.fields {
                field_cands.push(table.symbols.resolve(f.name));
            }
        }
    }
    if let Some(dsp) = def_span {
        if dsp != Span::default()
            && dsp != diag.span
            && !diag.labels.iter().any(|l| l.span == dsp)
        {
            diag.labels.push(DiagnosticLabel {
                span: dsp,
                message: format!("`{}` defined here", owner_short),
            });
        }
    }
    if diag.help.is_none() {
        if let Some((help, fix)) = suggest_field(owner_short, field_name, field_cands, diag.span) {
            diag.help = Some(help);
            if diag.fix.is_none() {
                diag.fix = Some(fix);
            }
        }
    }
}

/// Aligns primary/secondary spans, causal labels, and `help`/`CodeFix` suggestions
/// for core compiler diagnostics across `SemaReport`.
pub fn enrich_report_diagnostics(table: &AstTable, report: &mut SemaReport) {
    for diag in &mut report.diagnostics {
        match diag.code {
            "E0382" => enrich_e0382(diag),
            "E0502" => enrich_e0502(diag),
            "E0277" => enrich_e0277(table, diag),
            "E0308" => enrich_e0308(diag),
            "E0004" => enrich_e0004(diag),
            "E0425" => enrich_e0425(table, diag),
            "E0599" => enrich_e0599(table, diag),
            "E0609" => enrich_e0609(table, diag),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cold_meta::{TraitDefExt, TraitExtEntry, TraitMethodSig, UnionDef};
    use crate::core::layout::ReprSpec;
    use crate::core::pod_ast::{StructDef, TraitDef};
    use crate::core::{StructFieldDef, TypeId};
    use crate::sema::diag::json_diag::format_json_diagnostic;
    use crate::sema::diag::DiagnosticRenderer;

    #[test]
    fn damerau_levenshtein_handles_transpositions_and_local_var_suggestion() {
        let vars = ["total", "count", "sum"];
        let (best, msg) = suggest_local_variable("totla", vars).expect("must match transposition");
        assert_eq!(best, "total");
        assert_eq!(msg, "a local variable with a similar name exists: `total`");
        assert!(suggest_local_variable("completely_unrelated", vars).is_none());
    }

    #[test]
    fn enriches_all_eight_core_diagnostic_codes_and_renders_human_and_json() {
        let mut table = AstTable::default();
        let tr_sym = table.symbols.intern("Display");
        let m_run = table.symbols.intern("render");
        let m_rst = table.symbols.intern("reset");
        let tr_idx = table.traits.len();
        table.traits.push(TraitDef {
            name: tr_sym,
            name_span: Span::new(0, 14),
            required_methods: vec![m_run, m_rst],
            span: Span::new(0, 30),
        });
        table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
            trait_idx: tr_idx as u32,
            name: tr_sym,
            generic_params: Vec::new(),
            super_traits: Vec::new(),
            where_clauses: Vec::new(),
            assoc_types: Vec::new(),
            methods: vec![
                TraitMethodSig {
                    name: m_run,
                    generic_params: Vec::new(),
                    receiver_borrow: None,
                    takes_self_value: false,
                    param_names: Vec::new(),
                    param_types: Vec::new(),
                    return_ty: TypeId::UNIT,
                    where_clauses: Vec::new(),
                    default_body_tokens: None,
                    is_unsafe: false,
                    span: Span::new(15, 25),
                },
                TraitMethodSig {
                    name: m_rst,
                    generic_params: Vec::new(),
                    receiver_borrow: None,
                    takes_self_value: false,
                    param_names: Vec::new(),
                    param_types: Vec::new(),
                    return_ty: TypeId::UNIT,
                    where_clauses: Vec::new(),
                    default_body_tokens: None,
                    is_unsafe: false,
                    span: Span::new(26, 35),
                },
            ],
            is_unsafe: false,
            is_auto: false,
            span: Span::new(0, 35),
        }));

        let u_sym = table.symbols.intern("RawBox");
        let f_val = table.symbols.intern("value");
        table.cold.push_union(UnionDef {
            name: u_sym,
            name_span: Span::new(40, 52),
            fields: vec![StructFieldDef {
                name: f_val,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(53, 62),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            repr: ReprSpec::default(),
            span: Span::new(40, 65),
        });
        let s_sym = table.symbols.intern("Pt");
        table.structs.push(StructDef {
            name: s_sym,
            name_span: Span::new(40, 48),
            fields: vec![StructFieldDef {
                name: f_val,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(49, 58),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: Span::new(40, 60),
        });

        let src = "trait Display { fn render(&self); }\nunion RawBox { value: i32 }\nfn main() {\n    let x: i32 = true;\n}\n";
        let sp = Span::new(80, 84);
        let mut report = SemaReport::default();
        report.push_simple("E0382", "Use of moved value `v`".into(), sp);
        report.push_simple("E0502", "Cannot borrow `v` as mutable".into(), sp);
        report.push_simple("E0277", "The trait bound `Pt: Display` is not satisfied".into(), sp);
        report.push_simple("E0308", "Mismatched types: expected `i32`, found `bool`".into(), sp);
        report.push_simple("E0004", "Non-exhaustive `match`: empty match arms".into(), sp);
        report.push_diagnostic(
            SemaDiagnostic::error("E0425", "Cannot find value `totla` in this scope".into(), sp)
                .with_help(Some("did you mean local variable `total`?".into())),
        );
        report.push_simple(
            "E0599",
            "No method named `rendre` found for trait object `dyn Display` in the current scope"
                .into(),
            sp,
        );
        report.push_simple("E0609", "No field `valeu` on union `RawBox`".into(), sp);

        enrich_report_diagnostics(&table, &mut report);

        for d in &report.diagnostics {
            assert!(!d.labels.is_empty(), "missing labels for {}", d.code);
            assert!(d.help.is_some(), "missing help for {}", d.code);
            let human = DiagnosticRenderer::render_sema("src/main.rs", src, d);
            assert!(human.contains(&format!("error[{}]:", d.code)), "{}", human);
            assert!(human.contains("= help:"), "{}", human);
            let json = format_json_diagnostic("src/main.rs", src, d, "error");
            assert!(!json.contains('\n'));
            assert!(json.contains("\"level\":\"error\""));
            assert!(json.contains("\"level\":\"help\""));
        }

        let e0277 = report.diagnostics.iter().find(|d| d.code == "E0277").unwrap();
        assert!(e0277.labels.iter().any(|l| l.message.contains("trait `Display` defined here")));
        let e0425 = report.diagnostics.iter().find(|d| d.code == "E0425").unwrap();
        assert_eq!(e0425.help.as_deref(), Some("did you mean local variable `total`?"));
        assert!(e0425.labels.iter().any(|l| l.message.contains("similar name exists")));
        let e0599 = report.diagnostics.iter().find(|d| d.code == "E0599").unwrap();
        assert!(e0599.help.as_deref().unwrap().contains("render"));
        assert_eq!(e0599.fix.as_ref().unwrap().replacement, "render");
        let e0609 = report.diagnostics.iter().find(|d| d.code == "E0609").unwrap();
        assert!(e0609.help.as_deref().unwrap().contains("value"));
        assert_eq!(e0609.fix.as_ref().unwrap().replacement, "value");
    }
}
