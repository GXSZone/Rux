//! Wave D3 UI diagnostic parity & lint policy test runner.
//!
//! Seeds core sanity checks for `DiagSeverity`, `LintConfig` (`-W`/`-D`/`-A`/`-F`,
//! `--cap-lints`, item-level attribute overrides), `SemaReport::is_ok` warning tolerance,
//! and human/JSON diagnostic rendering before Wave D3 UI fixture expansion.

use rux::core::Span;
use rux::sema::{
    format_json_diagnostic, populate_ast_view_masks, DiagSeverity, DiagnosticRenderer, LintConfig,
    LintLevel, SemaAnalyzer, SemaDiagnostic, SemaOptions, SemaReport,
};
use rux::syntax::PodParser;

#[test]
fn diag_severity_and_lint_config_respect_cli_attrs_and_cap_lints() {
    assert_eq!(DiagSeverity::default(), DiagSeverity::Error);

    let mut cfg = LintConfig::default();
    for default_warn in [
        "unused_variables",
        "unused_mut",
        "dead_code",
        "unreachable_code",
        "unused_imports",
    ] {
        assert_eq!(
            cfg.effective_severity(default_warn),
            Some(DiagSeverity::Warning),
            "expected default warn for `{}`",
            default_warn
        );
    }
    assert_eq!(cfg.effective_severity("missing_docs"), None);

    cfg.apply_cli_flag(LintLevel::Deny, "warnings");
    assert_eq!(
        cfg.effective_severity("unused_variables"),
        Some(DiagSeverity::Error)
    );

    cfg.apply_cli_flag(LintLevel::Allow, "unused-variables");
    assert_eq!(cfg.effective_severity("unused_variables"), None);
    assert_eq!(
        cfg.effective_severity("dead_code"),
        Some(DiagSeverity::Error)
    );

    let item_scoped = cfg.scoped_with_attrs(&[(LintLevel::Allow, "dead_code")]);
    assert_eq!(item_scoped.effective_severity("dead_code"), None);

    cfg.apply_cli_flag(LintLevel::Forbid, "unsafe_code");
    let forbid_attempt = cfg.scoped_with_attrs(&[(LintLevel::Allow, "unsafe_code")]);
    assert_eq!(
        forbid_attempt.effective_severity("unsafe_code"),
        Some(DiagSeverity::Error)
    );

    cfg.set_cap_lints_str("allow").expect("valid cap-lints");
    assert_eq!(cfg.effective_severity("dead_code"), None);
    assert_eq!(cfg.effective_severity("unsafe_code"), None);
}

#[test]
fn sema_report_is_ok_ignores_warnings_and_renders_levels() {
    let mut report = SemaReport::default();
    assert!(report.is_ok());

    report.push_lint(
        "",
        "unused_variables",
        DiagSeverity::Warning,
        "unused variable: `x`".into(),
        Span::new(14, 15),
        Some("prefix with `_`: `_x`".into()),
        None,
    );
    assert!(report.is_ok(), "warnings must not fail SemaReport::is_ok");
    assert!(!report.has_errors());
    assert_eq!(report.warning_count(), 1);
    assert_eq!(report.error_count(), 0);

    let src = "fn main() {\n    let x = 1;\n}\n";
    let human = DiagnosticRenderer::render_sema("src/main.rs", src, &report.diagnostics[0]);
    assert!(human.starts_with("warning: unused variable: `x`"), "got:\n{}", human);

    let json = format_json_diagnostic(
        "src/main.rs",
        src,
        &report.diagnostics[0],
        report.diagnostics[0].severity.as_str(),
    );
    assert!(json.contains("\"level\":\"warning\""));

    report.push_diagnostic(SemaDiagnostic::error(
        "E0308",
        "mismatched types".into(),
        Span::new(14, 15),
    ));
    assert!(!report.is_ok());
    assert!(report.has_errors());
    assert_eq!(report.error_count(), 1);
}

#[test]
fn sema_analyzer_with_default_options_checks_valid_and_invalid_programs() {
    let ok_src = "fn add(a: i32, b: i32) -> i32 { a + b }\nfn main() -> i32 { add(2, 3) }\n";
    let mut ok_ast = PodParser::parse_module(ok_src).expect("parse ok");
    populate_ast_view_masks(&mut ok_ast);
    let ok_rep = SemaAnalyzer::analyze_with_options(&ok_ast, &SemaOptions::default());
    assert!(ok_rep.is_ok(), "unexpected errors: {:?}", ok_rep.diagnostics);

    let bad_src = "fn main() { let a: f32 = 1.0f32; let b: f64 = a + 1.0f64; }\n";
    let mut bad_ast = PodParser::parse_module(bad_src).expect("parse bad");
    populate_ast_view_masks(&mut bad_ast);
    let bad_rep = SemaAnalyzer::analyze_with_options(&bad_ast, &SemaOptions::default());
    assert!(!bad_rep.is_ok());
    assert!(bad_rep.diagnostics.iter().any(|d| d.code == "E0308"));
}
