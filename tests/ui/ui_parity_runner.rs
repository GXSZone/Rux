//! Wave D3 UI diagnostic parity, lint policy, JSON format, and View-Mask runner.
//!
//! Covers:
//! 1. Core `DiagSeverity`, `LintConfig`, and `SemaReport` invariants.
//! 2. Directory entry limit (`<= 15` entries/dir) and `>= 40` fixture coverage audit.
//! 3. Live `rux` subprocess execution across all 44 UI fixtures under `tests/ui/cases/**`
//!    (errors, lints, CLI lint flags, `--error-format=json`, pass, and `rux-only-pass` View-Mask).
//! 4. Optional host `rustc` cross-check verifying parity on standard pass/fail cases and
//!    intentional View-Mask divergence on `rux-only-pass` cases.

use rux::core::Span;
use rux::sema::{
    format_json_diagnostic, populate_ast_view_masks, DiagSeverity, DiagnosticRenderer, LintConfig,
    LintLevel, SemaAnalyzer, SemaDiagnostic, SemaOptions, SemaReport,
};
use rux::service::JsonVal;
use rux::syntax::PodParser;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rux_ui_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create ui temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

fn ui_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("ui")
}

#[derive(Default, Debug)]
struct FixtureDirectives {
    check_pass: bool,
    error_code: Option<String>,
    compile_flags: Vec<String>,
    json_check: bool,
    expect_warnings: Vec<String>,
    expect_fail_strict: bool,
    expect_no_warnings: bool,
    w1_lint: bool,
    rux_only_pass: bool,
    rustc_crosscheck: bool,
}

fn parse_directives(src: &str) -> FixtureDirectives {
    let mut d = FixtureDirectives::default();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("//@") else {
            continue;
        };
        let cmd = rest.trim();
        if cmd == "check-pass" {
            d.check_pass = true;
        } else if let Some(code) = cmd.strip_prefix("error-code:") {
            d.error_code = Some(code.trim().to_string());
        } else if let Some(flags) = cmd.strip_prefix("compile-flags:") {
            d.compile_flags
                .extend(flags.split_whitespace().map(str::to_string));
        } else if cmd == "json-check" {
            d.json_check = true;
        } else if let Some(w) = cmd.strip_prefix("expect-warning:") {
            d.expect_warnings.push(w.trim().to_string());
        } else if cmd == "expect-fail-strict" {
            d.expect_fail_strict = true;
        } else if cmd == "expect-no-warnings" {
            d.expect_no_warnings = true;
        } else if cmd == "w1-lint" {
            d.w1_lint = true;
        } else if cmd == "rux-only-pass" {
            d.rux_only_pass = true;
        } else if cmd == "rustc-crosscheck" {
            d.rustc_crosscheck = true;
        }
    }
    d
}

fn collect_dirs_and_rs(dir: &Path, dirs: &mut Vec<(PathBuf, usize)>, rs_files: &mut Vec<PathBuf>) {
    let entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir `{}`: {}", dir.display(), e))
        .flatten()
        .map(|e| e.path())
        .collect();
    dirs.push((dir.to_path_buf(), entries.len()));
    for p in entries {
        if p.is_dir() {
            collect_dirs_and_rs(&p, dirs, rs_files);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            rs_files.push(p);
        }
    }
}

fn normalize_diag_paths(raw: &str, file_path: &Path) -> String {
    let full = file_path.display().to_string();
    let slash = full.replace('\\', "/");
    let fname = file_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("fixture.rs");
    let mut out = raw.replace(&full, "<FILE>").replace(&slash, "<FILE>");
    if let Some(rel) = file_path
        .strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .ok()
        .map(|p| p.display().to_string())
    {
        out = out
            .replace(&rel, "<FILE>")
            .replace(&rel.replace('\\', "/"), "<FILE>");
    }
    out.replace(fname, "<FILE>")
        .replace("<FILE>.stderr", "<FILE>")
}

fn invoke_rux_on_fixture(fixture: &Path, flags: &[String], out_dir: &Path) -> (i32, String, String) {
    let crate_name = fixture
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ui_case")
        .replace('-', "_");
    let mut cmd = Command::new(rux_exe());
    cmd.args([
        "--crate-name",
        &crate_name,
        "--crate-type",
        "bin",
        "--emit=metadata",
        "--out-dir",
    ])
    .arg(out_dir);
    for flag in flags {
        cmd.arg(flag);
    }
    cmd.arg(fixture);
    let output = cmd.output().expect("execute rux on ui fixture");
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    (code, stdout, stderr)
}

fn verify_human_stderr_expectations(fixture: &Path, expected_raw: &str, actual_stderr: &str) {
    let actual_norm = normalize_diag_paths(actual_stderr, fixture);
    for raw_line in expected_raw.lines() {
        let line = raw_line.trim_end();
        if line.is_empty() || line.trim() == "|" {
            continue;
        }
        let trimmed = line.trim();
        let is_numbered_source_line = trimmed
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
            && trimmed.contains(" | ");
        let must_match = trimmed.starts_with("error[")
            || trimmed.starts_with("error:")
            || trimmed.starts_with("warning:")
            || trimmed.starts_with("--> ")
            || trimmed.starts_with("= help:")
            || trimmed.starts_with("= suggestion ")
            || is_numbered_source_line;
        if must_match {
            assert!(
                actual_norm.contains(trimmed),
                "Fixture `{}` stderr mismatch.\nExpected line: `{}`\nActual normalized stderr:\n{}",
                fixture.display(),
                trimmed,
                actual_norm
            );
        }
    }
}

fn verify_json_diagnostics(
    fixture: &Path,
    dirs: &FixtureDirectives,
    expected_raw: Option<&str>,
    actual_stderr: &str,
) {
    let mut diag_count = 0usize;
    let mut combined_rendered = String::new();
    let mut saw_expected_code = dirs.error_code.is_none();
    let mut saw_warning = false;

    for line in actual_stderr.lines().filter(|l| !l.trim().is_empty()) {
        let val = JsonVal::parse(line).unwrap_or_else(|e| {
            panic!("Fixture `{}` emitted invalid JSON `{}`: {}", fixture.display(), line, e)
        });
        if val.get("$message_type").and_then(JsonVal::as_str) != Some("diagnostic") {
            continue;
        }
        diag_count += 1;
        let level = val.get("level").and_then(JsonVal::as_str).unwrap_or("");
        assert!(
            matches!(level, "error" | "warning" | "note" | "help"),
            "Unexpected JSON diagnostic level `{}` in `{}`",
            level,
            fixture.display()
        );
        if level == "warning" {
            saw_warning = true;
        }
        if let Some(ref exp_code) = dirs.error_code {
            if val
                .get("code")
                .and_then(|c| c.get("code"))
                .and_then(JsonVal::as_str)
                == Some(exp_code.as_str())
            {
                saw_expected_code = true;
                let spans = val
                    .get("spans")
                    .and_then(JsonVal::as_arr)
                    .expect("JSON diagnostic must contain spans array");
                assert!(
                    !spans.is_empty(),
                    "Fixture `{}` JSON error `{}` missing spans",
                    fixture.display(),
                    exp_code
                );
                let primary = &spans[0];
                assert_eq!(primary.get("is_primary").and_then(JsonVal::as_bool), Some(true));
                assert!(primary.get("line_start").and_then(JsonVal::as_usize).unwrap_or(0) >= 1);
                assert!(primary.get("column_start").and_then(JsonVal::as_usize).unwrap_or(0) >= 1);
            }
        }
        if let Some(rendered) = val.get("rendered").and_then(JsonVal::as_str) {
            combined_rendered.push_str(rendered);
        }
    }

    assert!(
        diag_count > 0,
        "Fixture `{}` expected JSON diagnostic records, got:\n{}",
        fixture.display(),
        actual_stderr
    );
    assert!(
        saw_expected_code,
        "Fixture `{}` missing JSON error code `{:?}` in:\n{}",
        fixture.display(),
        dirs.error_code,
        actual_stderr
    );
    if !dirs.expect_warnings.is_empty() {
        assert!(
            saw_warning,
            "Fixture `{}` expected JSON warning, got:\n{}",
            fixture.display(),
            actual_stderr
        );
    }
    if let Some(exp) = expected_raw {
        verify_human_stderr_expectations(fixture, exp, &combined_rendered);
    }
}

fn verify_w1_lint_fixture_baseline(fixture: &Path, src: &str, dirs: &FixtureDirectives) {
    let mut table = PodParser::parse_module(src).unwrap_or_else(|e| {
        panic!("Lint fixture `{}` failed to parse: {:?}", fixture.display(), e)
    });
    populate_ast_view_masks(&mut table);
    let mut cfg = LintConfig::default();
    let mut i = 0usize;
    while i < dirs.compile_flags.len() {
        let f = dirs.compile_flags[i].as_str();
        if let Some((lvl, spec)) = match f {
            "-A" => dirs.compile_flags.get(i + 1).map(|s| (LintLevel::Allow, s.as_str())),
            "-W" => dirs.compile_flags.get(i + 1).map(|s| (LintLevel::Warn, s.as_str())),
            "-D" => dirs.compile_flags.get(i + 1).map(|s| (LintLevel::Deny, s.as_str())),
            "-F" => dirs.compile_flags.get(i + 1).map(|s| (LintLevel::Forbid, s.as_str())),
            _ => None,
        } {
            cfg.apply_cli_flag(lvl, spec);
            i += 2;
            continue;
        }
        if f == "--cap-lints" {
            if let Some(lvl) = dirs.compile_flags.get(i + 1) {
                cfg.set_cap_lints_str(lvl).expect("valid cap-lints");
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    let report = SemaAnalyzer::analyze_with_options(&table, &SemaOptions::new().with_lint_config(cfg.clone()));
    assert!(
        !report.diagnostics.iter().any(|d| d.severity.is_error() && d.lint_name.is_none()),
        "Lint fixture `{}` must have zero hard semantic errors, got {:?}",
        fixture.display(),
        report.diagnostics
    );
    if !dirs.expect_fail_strict {
        assert!(report.is_ok());
    }
    for warn_name in &dirs.expect_warnings {
        if dirs.expect_fail_strict {
            assert_eq!(cfg.effective_severity(warn_name), Some(DiagSeverity::Error));
        } else {
            assert_eq!(cfg.effective_severity(warn_name), Some(DiagSeverity::Warning));
        }
    }
}

fn verify_single_fixture(fixture: &Path, out_dir: &Path) {
    let src = fs::read_to_string(fixture)
        .unwrap_or_else(|e| panic!("read `{}`: {}", fixture.display(), e));
    let dirs = parse_directives(&src);
    let stderr_path = fixture.with_extension("stderr");
    let expected_stderr = stderr_path.is_file().then(|| {
        fs::read_to_string(&stderr_path)
            .unwrap_or_else(|e| panic!("read `{}`: {}", stderr_path.display(), e))
    });

    let (exit_code, _stdout, stderr) = invoke_rux_on_fixture(fixture, &dirs.compile_flags, out_dir);

    if dirs.w1_lint {
        verify_w1_lint_fixture_baseline(fixture, &src, &dirs);
    }

    if let Some(ref exp_code) = dirs.error_code {
        assert_ne!(
            exit_code, 0,
            "Fixture `{}` expected failure (`{}`), but succeeded",
            fixture.display(),
            exp_code
        );
        if dirs.json_check {
            verify_json_diagnostics(fixture, &dirs, expected_stderr.as_deref(), &stderr);
        } else {
            assert!(
                stderr.contains(&format!("error[{}]", exp_code)),
                "Fixture `{}` missing `error[{}]` in stderr:\n{}",
                fixture.display(),
                exp_code,
                stderr
            );
            if let Some(ref exp) = expected_stderr {
                verify_human_stderr_expectations(fixture, exp, &stderr);
            }
        }
        return;
    }

    if dirs.expect_fail_strict {
        assert_ne!(
            exit_code, 0,
            "Strict lint fixture `{}` expected non-zero exit:\n{}",
            fixture.display(),
            stderr
        );
        if let Some(ref exp) = expected_stderr {
            verify_human_stderr_expectations(fixture, exp, &stderr);
        }
        return;
    }

    assert_eq!(
        exit_code, 0,
        "Pass fixture `{}` failed with exit {}:\n{}",
        fixture.display(),
        exit_code,
        stderr
    );
    if dirs.expect_no_warnings {
        assert!(
            !stderr.contains("warning"),
            "Fixture `{}` expected zero warnings, got:\n{}",
            fixture.display(),
            stderr
        );
    }
    if dirs.json_check {
        verify_json_diagnostics(fixture, &dirs, expected_stderr.as_deref(), &stderr);
    } else if !dirs.expect_warnings.is_empty() {
        for w in &dirs.expect_warnings {
            assert!(
                stderr.contains(w) || stderr.contains("warning"),
                "Fixture `{}` missing expected lint `{}` in stderr:\n{}",
                fixture.display(),
                w,
                stderr
            );
        }
        if let Some(ref exp) = expected_stderr {
            verify_human_stderr_expectations(fixture, exp, &stderr);
        }
    }
}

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
        assert_eq!(cfg.effective_severity(default_warn), Some(DiagSeverity::Warning));
    }
    assert_eq!(cfg.effective_severity("missing_docs"), None);

    cfg.apply_cli_flag(LintLevel::Deny, "warnings");
    assert_eq!(cfg.effective_severity("unused_variables"), Some(DiagSeverity::Error));
    cfg.apply_cli_flag(LintLevel::Allow, "unused-variables");
    assert_eq!(cfg.effective_severity("unused_variables"), None);
    assert_eq!(cfg.effective_severity("dead_code"), Some(DiagSeverity::Error));

    let item_scoped = cfg.scoped_with_attrs(&[(LintLevel::Allow, "dead_code")]);
    assert_eq!(item_scoped.effective_severity("dead_code"), None);

    cfg.apply_cli_flag(LintLevel::Forbid, "unsafe_code");
    let forbid_attempt = cfg.scoped_with_attrs(&[(LintLevel::Allow, "unsafe_code")]);
    assert_eq!(forbid_attempt.effective_severity("unsafe_code"), Some(DiagSeverity::Error));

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

#[test]
fn ui_fixture_matrix_covers_40_plus_cases_and_respects_15_entry_dir_limit() {
    let root = ui_root();
    let mut dirs = Vec::new();
    let mut rs_files = Vec::new();
    collect_dirs_and_rs(&root, &mut dirs, &mut rs_files);

    for (dir_path, count) in &dirs {
        assert!(
            *count <= 15,
            "Directory `{}` has {} entries (> 15 hard limit)",
            dir_path.display(),
            count
        );
    }

    let cases_dir = root.join("cases");
    let fixtures: Vec<PathBuf> = rs_files
        .into_iter()
        .filter(|p| p.starts_with(&cases_dir))
        .collect();
    assert!(
        fixtures.len() >= 40,
        "Expected >= 40 UI fixtures under `tests/ui/cases/**`, found {}",
        fixtures.len()
    );

    let mut seen_error_codes = BTreeSet::new();
    let mut seen_view_mask_only = 0usize;
    let mut seen_json = 0usize;
    for f in &fixtures {
        let src = fs::read_to_string(f).unwrap();
        let d = parse_directives(&src);
        if let Some(c) = d.error_code {
            seen_error_codes.insert(c);
        }
        if d.rux_only_pass {
            seen_view_mask_only += 1;
        }
        if d.json_check {
            seen_json += 1;
        }
    }
    for req in ["E0382", "E0502", "E0277", "E0308", "E0004", "E0425", "E0599", "E0609"] {
        assert!(
            seen_error_codes.contains(req),
            "Missing required UI error fixture `{}` in {:?}",
            req,
            seen_error_codes
        );
    }
    assert!(seen_view_mask_only >= 4, "expected >= 4 rux-only-pass View-Mask fixtures");
    assert!(seen_json >= 4, "expected >= 4 JSON diagnostic fixtures");
}

#[test]
fn ui_parity_matrix_executes_all_44_fixtures_with_rux() {
    let cases_dir = ui_root().join("cases");
    let mut dirs = Vec::new();
    let mut fixtures = Vec::new();
    collect_dirs_and_rs(&cases_dir, &mut dirs, &mut fixtures);
    fixtures.sort();

    let tmp = make_temp_dir("matrix");
    let mut failures = Vec::new();
    for fixture in &fixtures {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_single_fixture(fixture, &tmp.0);
        })) {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "unknown panic".to_string());
            failures.push(msg);
        }
    }
    assert!(
        failures.is_empty(),
        "{} UI fixture(s) failed:\n\n{}",
        failures.len(),
        failures.join("\n----------------------------------------\n")
    );
}

fn adapt_for_rustc(src: &str, allow_lints: bool) -> String {
    let mut out = if allow_lints {
        String::from("#![allow(dead_code, unused_variables, unused_mut)]\n")
    } else {
        String::new()
    };
    if src.contains("fn main() -> i32") {
        out.push_str(&src.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1));
        out.push_str("\nfn main() { std::process::exit(__rux_entry()); }\n");
    } else {
        out.push_str(src);
    }
    out
}

#[test]
fn ui_optional_host_rustc_crosscheck_for_pass_fail_and_view_mask_divergence() {
    let has_rustc = Command::new("rustc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_rustc {
        return;
    }

    let cases_dir = ui_root().join("cases");
    let mut dirs = Vec::new();
    let mut fixtures = Vec::new();
    collect_dirs_and_rs(&cases_dir, &mut dirs, &mut fixtures);
    fixtures.sort();

    let tmp = make_temp_dir("rustc_xcheck");
    for fixture in &fixtures {
        let src = fs::read_to_string(fixture).unwrap();
        let d = parse_directives(&src);
        if !d.rustc_crosscheck && !d.rux_only_pass && d.error_code.is_none() {
            continue;
        }
        let stem = fixture.file_stem().and_then(|s| s.to_str()).unwrap_or("xcheck");
        let rmeta_out = tmp.0.join(format!("lib{}.rmeta", stem));
        let wrapped = tmp.0.join(format!("{}.rs", stem));
        let adapted = adapt_for_rustc(&src, d.check_pass);
        fs::write(&wrapped, adapted).unwrap();
        let out = Command::new("rustc")
            .args([
                "--crate-type",
                "bin",
                "--emit=metadata",
                "--edition=2021",
                "-o",
            ])
            .arg(&rmeta_out)
            .arg(&wrapped)
            .output()
            .expect("invoke host rustc");
        let stderr = String::from_utf8_lossy(&out.stderr);

        if d.rux_only_pass {
            assert!(
                !out.status.success() && (stderr.contains("E0499") || stderr.contains("E0502")),
                "Expected host rustc to reject `rux-only-pass` View-Mask fixture `{}` with E0499/E0502, got:\n{}",
                fixture.display(),
                stderr
            );
        } else if d.check_pass {
            assert!(
                out.status.success(),
                "Host rustc rejected standard pass fixture `{}`:\n{}",
                fixture.display(),
                stderr
            );
        } else if d.error_code.is_some() {
            assert!(
                !out.status.success(),
                "Host rustc unexpectedly accepted negative fixture `{}`",
                fixture.display()
            );
        }
    }
}
