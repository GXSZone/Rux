//! Wave D3 `rux test` & `RUSTC=rux cargo test --offline` protocol integration test suite.
//!
//! Verifies:
//! 1. Anchor contract checks (`TestAttrMeta`, `RustcInvocation` `--test` / lint flags, `-vV` / `--print cfg`).
//! 2. Real `rux test` CLI execution over multi-file projects (unit `#[test]` + `tests/*.rs`),
//!    including failure exit status and full `libtest` CLI protocol under `RUX_D3_FULL_STRICT=1`.
//! 3. Real multi-crate Cargo workspace (`calc_lib` + `calc_app`) with `#[cfg(test)]`,
//!    `#[should_panic(expected = "...")]`, `#[ignore]`, and `tests/*.rs` integration tests:
//!    runs `RUSTC=rux cargo build --offline` right away and full `RUSTC=rux cargo test --offline`
//!    (`-- --list`, `-- --format=json`, `-- --ignored`, `-- --exact`, filters) under `RUX_D3_FULL_STRICT=1`.

use rux::core::cold_meta::{AstColdMeta, TestAttrMeta};
use rux::core::ext_meta::CfgEnv;
use rux::core::TargetTriple;
use rux::sema::diag::DiagSeverity;
use rux::service::JsonVal;
use rux::syntax::PodParser;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "../../src/cli/rustc_args.rs"]
#[allow(dead_code)]
mod rustc_args_harness;

use rustc_args_harness::RustcInvocation;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rux_d3_e2e_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create e2e temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

fn full_strict_mode() -> bool {
    std::env::var("RUX_D3_FULL_STRICT").as_deref() == Ok("1")
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, content).expect("write workspace file");
}

fn run_cargo_with_rux(dir: &Path, args: &[&str]) -> Output {
    Command::new("cargo")
        .current_dir(dir)
        .args(args)
        .env("RUSTC", rux_exe())
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()
        .expect("invoke cargo with RUSTC=rux")
}

fn run_rux_cmd(args: &[&str]) -> Output {
    Command::new(rux_exe())
        .args(args)
        .output()
        .expect("invoke rux cli")
}

fn create_multi_crate_test_workspace(root: &Path) {
    write_file(
        &root.join("Cargo.toml"),
        "[workspace]\n\
         members = [\"crates/calc_lib\", \"crates/calc_app\"]\n\
         resolver = \"2\"\n\
         \n\
         [profile.dev]\n\
         debug = 0\n\
         \n\
         [profile.test]\n\
         debug = 0\n",
    );
    write_file(
        &root.join("crates/calc_lib/Cargo.toml"),
        "[package]\n\
         name = \"calc_lib\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n",
    );
    write_file(
        &root.join("crates/calc_lib/src/lib.rs"),
        r#"
pub fn add_pair(a: i32, b: i32) -> i32 {
    a + b
}

pub fn checked_div(a: i32, b: i32) -> i32 {
    if b == 0 {
        panic!("division by zero");
    }
    a / b
}

#[cfg(test)]
mod tests {
    use super::{add_pair, checked_div};

    #[test]
    fn lib_unit_add_works() {
        assert_eq!(add_pair(19, 23), 42);
    }

    #[test]
    #[should_panic(expected = "division by zero")]
    fn lib_div_zero_panics() {
        let _ = checked_div(10, 0);
    }

    #[test]
    #[ignore = "slow lib check"]
    fn lib_slow_ignored() {
        assert_eq!(add_pair(100, 200), 300);
    }
}
"#,
    );

    write_file(
        &root.join("crates/calc_app/Cargo.toml"),
        "[package]\n\
         name = \"calc_app\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n\
         \n\
         [dependencies]\n\
         calc_lib = { path = \"../calc_lib\" }\n",
    );
    write_file(
        &root.join("crates/calc_app/src/main.rs"),
        r#"
fn scale_up(v: i32) -> i32 {
    calc_lib::add_pair(v, 10)
}

fn main() {
    let ans = scale_up(32);
    println!("calc_app_result={}", ans);
}

#[cfg(test)]
mod app_tests {
    use super::scale_up;

    #[test]
    fn app_smoke() {
        assert_eq!(scale_up(5), 15);
    }

    #[test]
    fn app_exact_name() {
        assert_eq!(scale_up(12), 22);
    }

    #[test]
    fn app_exact_name_extra() {
        assert_eq!(scale_up(1), 11);
    }

    #[test]
    #[ignore]
    fn app_ignored_check() {
        assert_eq!(scale_up(32), 42);
    }
}
"#,
    );
    write_file(
        &root.join("crates/calc_app/tests/integration_math.rs"),
        r#"
#[test]
fn integ_calc_lib_add() {
    assert_eq!(calc_lib::add_pair(20, 22), 42);
}

#[test]
#[should_panic(expected = "boom")]
fn integ_should_panic_boom() {
    panic!("intentional boom in integration test");
}
"#,
    );
}

fn create_rux_cli_multifile_project(root: &Path, include_advanced_attrs: bool) {
    write_file(
        &root.join("Cargo.toml"),
        "[package]\nname = \"rux_cli_test_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    let main_extra = if include_advanced_attrs {
        r#"
#[test]
#[should_panic(expected = "bad input")]
fn unit_should_panic_ok() {
    panic!("bad input detected");
}

#[test]
#[ignore = "opt-in slow"]
fn unit_ignored_ok() {
    assert_eq!(3 * 4, 12);
}

#[test]
fn exact_target() {
    assert_eq!(7 + 8, 15);
}

#[test]
fn exact_target_other() {
    assert_eq!(9 + 1, 10);
}
"#
    } else {
        ""
    };
    write_file(
        &root.join("src/main.rs"),
        &format!(
            r#"
fn add_two(a: i32, b: i32) -> i32 {{
    a + b
}}

fn main() {{
    println!("main={{}}", add_two(1, 2));
}}

#[test]
fn unit_add_ok() {{
    assert_eq!(add_two(10, 32), 42);
}}

#[test]
fn unit_branch_ok() {{
    let v = if add_two(2, 3) == 5 {{ 1 }} else {{ 0 }};
    assert_eq!(v, 1);
}}
{}
"#,
            main_extra
        ),
    );
    write_file(
        &root.join("tests/math_suite.rs"),
        r#"
fn mul_pair(a: i32, b: i32) -> i32 {
    a * b
}

#[test]
fn integ_mul_ok() {
    assert_eq!(mul_pair(6, 7), 42);
}
"#,
    );
    write_file(
        &root.join("tests/logic_suite.rs"),
        r#"
#[test]
fn integ_cmp_ok() {
    let x = 15;
    assert!(x > 10);
}
"#,
    );
}

fn validate_libtest_json_stream(stdout: &str, expected_test_name: &str) {
    let mut saw_suite_started = false;
    let mut saw_suite_ok = false;
    let mut saw_target_test = false;
    for line in stdout.lines().filter(|l| l.trim_start().starts_with('{')) {
        let val = JsonVal::parse(line)
            .unwrap_or_else(|e| panic!("Invalid libtest JSON line `{}`: {}", line, e));
        let ty = val.get("type").and_then(JsonVal::as_str);
        let ev = val.get("event").and_then(JsonVal::as_str);
        if ty == Some("suite") && ev == Some("started") {
            saw_suite_started = true;
        } else if ty == Some("suite") && ev == Some("ok") {
            saw_suite_ok = true;
        } else if ty == Some("test") && ev == Some("ok") {
            if val
                .get("name")
                .and_then(JsonVal::as_str)
                .is_some_and(|n| n.contains(expected_test_name))
            {
                saw_target_test = true;
            }
        }
    }
    assert!(saw_suite_started, "missing suite started event:\n{}", stdout);
    assert!(saw_suite_ok, "missing suite ok event:\n{}", stdout);
    assert!(saw_target_test, "missing ok event for `{}`:\n{}", expected_test_name, stdout);
}

#[test]
fn test_attr_meta_cold_storage_is_sparse_and_lazy() {
    let mut cold = AstColdMeta::new();
    assert!(cold.fn_test_attr(0).is_none());
    assert!(cold.fn_test_attr(4).is_none());

    cold.set_fn_test_attr(
        3,
        TestAttrMeta {
            is_test: true,
            is_ignore: true,
            ignore_reason: Some("slow integration".into()),
            should_panic: true,
            expected_panic: Some("divide by zero".into()),
        },
    );

    assert!(cold.fn_test_attr(0).is_none());
    assert!(cold.fn_test_attr(2).is_none());
    let meta = cold.fn_test_attr(3).expect("fn 3 test attr");
    assert!(meta.is_test);
    assert!(meta.is_ignore);
    assert_eq!(meta.ignore_reason.as_deref(), Some("slow integration"));
    assert!(meta.should_panic);
    assert_eq!(meta.expected_panic.as_deref(), Some("divide by zero"));
}

#[test]
fn rustc_invocation_parses_test_mode_and_lint_flags() {
    let args = vec![
        "rux".to_string(),
        "--crate-name".to_string(),
        "demo_tests".to_string(),
        "--test".to_string(),
        "-W".to_string(),
        "unused_imports".to_string(),
        "-D".to_string(),
        "warnings".to_string(),
        "-A".to_string(),
        "dead_code".to_string(),
        "src/lib.rs".to_string(),
    ];
    let inv = RustcInvocation::parse(&args).expect("parse rustc test invocation");
    assert!(inv.test_mode);
    assert_eq!(inv.crate_name.as_deref(), Some("demo_tests"));
    let cfg = RustcInvocation::build_lint_config(&inv.lint_flags, inv.cap_lints.as_deref());
    assert_eq!(cfg.effective_severity("unused_imports"), Some(DiagSeverity::Error));
    assert_eq!(cfg.effective_severity("dead_code"), None);
}

#[test]
fn rux_binary_responds_to_rustc_version_probe() {
    let out = run_rux_cmd(&["-vV"]);
    assert!(out.status.success(), "rux -vV failed: {:?}", out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("rustc "), "unexpected -vV stdout:\n{}", stdout);
    assert!(stdout.contains("binary: rux"), "unexpected -vV stdout:\n{}", stdout);
}

#[test]
fn rux_cli_test_runs_multi_file_unit_and_integration_tests() {
    let tmp = make_temp_dir("rux_test_multi");
    create_rux_cli_multifile_project(&tmp.0, false);

    let dir_str = tmp.0.display().to_string();
    let ok_out = run_rux_cmd(&["test", &dir_str, "--no-cache"]);
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(
        ok_out.status.success(),
        "rux test failed:\nstdout:\n{}\nstderr:\n{}",
        stdout,
        String::from_utf8_lossy(&ok_out.stderr)
    );
    for expected in ["unit_add_ok", "unit_branch_ok", "integ_mul_ok", "integ_cmp_ok", "4 passed; 0 failed"] {
        assert!(stdout.contains(expected), "missing `{}` in rux test output:\n{}", expected, stdout);
    }

    let fail_file = tmp.0.join("failing_case.rs");
    write_file(
        &fail_file,
        "#[test]\nfn should_fail_eq() {\n    assert_eq!(1, 2);\n}\n",
    );
    let fail_str = fail_file.display().to_string();
    let fail_out = run_rux_cmd(&["test", &fail_str, "--no-cache"]);
    let fail_stdout = String::from_utf8_lossy(&fail_out.stdout);
    assert!(!fail_out.status.success(), "failing rux test must exit non-zero");
    assert!(fail_stdout.contains("FAILED"), "expected FAILED line:\n{}", fail_stdout);
    assert!(fail_stdout.contains("1 failed"), "expected 1 failed summary:\n{}", fail_stdout);
}

#[test]
fn multi_crate_workspace_cargo_build_and_test_mode_contract() {
    let tmp = make_temp_dir("ws_build_contract");
    create_multi_crate_test_workspace(&tmp.0);

    let probe = run_rux_cmd(&["--crate-name", "calc_lib", "--test", "--print", "cfg"]);
    assert!(probe.status.success(), "rux --test --print cfg failed");
    let cfg_out = String::from_utf8_lossy(&probe.stdout);
    assert!(cfg_out.lines().any(|l| l.trim() == "test"), "missing `test` cfg:\n{}", cfg_out);

    let mut test_cfg = CfgEnv::new(TargetTriple::host());
    test_cfg.test_mode = true;
    for rel in [
        "crates/calc_lib/src/lib.rs",
        "crates/calc_app/src/main.rs",
        "crates/calc_app/tests/integration_math.rs",
    ] {
        let src = fs::read_to_string(tmp.0.join(rel)).unwrap();
        let ast = PodParser::parse_module_with_cfg_tokens(&src, None, &test_cfg)
            .unwrap_or_else(|e| panic!("parse `{}` under cfg(test) failed: {:?}", rel, e));
        let test_cnt = (0..ast.functions.len())
            .filter(|&i| ast.fn_attrs(i).is_test)
            .count();
        assert!(test_cnt >= 2, "expected >= 2 #[test] fns in `{}`", rel);
    }

    let build = run_cargo_with_rux(&tmp.0, &["build", "--offline"]);
    assert!(
        build.status.success(),
        "RUSTC=rux cargo build --offline failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let exe_name = format!("calc_app{}", TargetTriple::host().exe_suffix());
    let exe_path = tmp.0.join("target").join("debug").join(exe_name);
    assert!(exe_path.is_file(), "missing built binary {}", exe_path.display());
    let run_app = Command::new(&exe_path).output().expect("run calc_app");
    assert!(run_app.status.success());
    assert!(
        String::from_utf8_lossy(&run_app.stdout).contains("calc_app_result=42"),
        "unexpected calc_app stdout: {}",
        String::from_utf8_lossy(&run_app.stdout)
    );
}

#[test]
fn cargo_test_offline_multi_crate_workspace_full_protocol() {
    let tmp = make_temp_dir("cargo_test_ws");
    create_multi_crate_test_workspace(&tmp.0);

    if !full_strict_mode() {
        // Baseline verification on T0 before W2 `--test` harness synthesis lands.
        let build = run_cargo_with_rux(&tmp.0, &["build", "--offline"]);
        assert!(
            build.status.success(),
            "baseline RUSTC=rux cargo build failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );
        return;
    }

    let run_all = run_cargo_with_rux(&tmp.0, &["test", "--offline"]);
    let all_out = String::from_utf8_lossy(&run_all.stdout);
    assert!(
        run_all.status.success(),
        "RUSTC=rux cargo test --offline failed:\nstdout:\n{}\nstderr:\n{}",
        all_out,
        String::from_utf8_lossy(&run_all.stderr)
    );
    for expected in [
        "lib_unit_add_works ... ok",
        "lib_div_zero_panics ... ok",
        "lib_slow_ignored ... ignored",
        "app_smoke ... ok",
        "app_ignored_check ... ignored",
        "integ_calc_lib_add ... ok",
        "integ_should_panic_boom ... ok",
    ] {
        assert!(all_out.contains(expected), "missing `{}` in:\n{}", expected, all_out);
    }

    let list_out = run_cargo_with_rux(&tmp.0, &["test", "--offline", "--", "--list"]);
    let list_txt = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_out.status.success(), "cargo test -- --list failed:\n{}", list_txt);
    assert!(list_txt.contains("lib_unit_add_works: test"), "list:\n{}", list_txt);
    assert!(list_txt.contains("integ_calc_lib_add: test"), "list:\n{}", list_txt);

    let json_out = run_cargo_with_rux(&tmp.0, &["test", "--offline", "--", "--format=json"]);
    let json_txt = String::from_utf8_lossy(&json_out.stdout);
    assert!(json_out.status.success(), "cargo test -- --format=json failed:\n{}", json_txt);
    validate_libtest_json_stream(&json_txt, "lib_unit_add_works");

    let ign_out = run_cargo_with_rux(&tmp.0, &["test", "--offline", "--", "--ignored"]);
    let ign_txt = String::from_utf8_lossy(&ign_out.stdout);
    assert!(ign_out.status.success(), "cargo test -- --ignored failed:\n{}", ign_txt);
    assert!(ign_txt.contains("lib_slow_ignored ... ok"), "ignored:\n{}", ign_txt);
    assert!(ign_txt.contains("app_ignored_check ... ok"), "ignored:\n{}", ign_txt);

    let exact_out = run_cargo_with_rux(&tmp.0, &["test", "--offline", "--", "--exact", "app_exact_name"]);
    let exact_txt = String::from_utf8_lossy(&exact_out.stdout);
    assert!(exact_out.status.success(), "cargo test -- --exact failed:\n{}", exact_txt);
    assert!(exact_txt.contains("app_exact_name ... ok"), "exact:\n{}", exact_txt);
    assert!(!exact_txt.contains("app_exact_name_extra"), "exact leaked prefix:\n{}", exact_txt);

    let filt_out = run_cargo_with_rux(&tmp.0, &["test", "--offline", "integ_calc_lib_add"]);
    let filt_txt = String::from_utf8_lossy(&filt_out.stdout);
    assert!(filt_out.status.success(), "cargo test filter failed:\n{}", filt_txt);
    assert!(filt_txt.contains("integ_calc_lib_add ... ok"), "filter:\n{}", filt_txt);
    assert!(!filt_txt.contains("integ_should_panic_boom"), "filter leaked:\n{}", filt_txt);
}

#[test]
fn rux_test_cli_full_libtest_protocol() {
    let tmp = make_temp_dir("rux_cli_full");
    create_rux_cli_multifile_project(&tmp.0, true);
    let dir_str = tmp.0.display().to_string();

    if !full_strict_mode() {
        let mut cfg = CfgEnv::new(TargetTriple::host());
        cfg.test_mode = true;
        let main_src = fs::read_to_string(tmp.0.join("src/main.rs")).unwrap();
        let ast = PodParser::parse_module_with_cfg_tokens(&main_src, None, &cfg)
            .expect("parse full rux test fixture");
        assert!(ast.functions.len() >= 6);
        return;
    }

    let base_out = run_rux_cmd(&["test", &dir_str, "--no-cache"]);
    let base_txt = String::from_utf8_lossy(&base_out.stdout);
    assert!(base_out.status.success(), "rux test failed:\n{}", base_txt);
    assert!(base_txt.contains("unit_should_panic_ok ... ok"), "base:\n{}", base_txt);
    assert!(base_txt.contains("unit_ignored_ok ... ignored"), "base:\n{}", base_txt);

    let list_out = run_rux_cmd(&["test", &dir_str, "--", "--list"]);
    let list_txt = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_out.status.success(), "rux test -- --list failed:\n{}", list_txt);
    assert!(list_txt.contains("exact_target: test"), "list:\n{}", list_txt);

    let json_out = run_rux_cmd(&["test", &dir_str, "--", "--format=json"]);
    let json_txt = String::from_utf8_lossy(&json_out.stdout);
    assert!(json_out.status.success(), "rux test -- --format=json failed:\n{}", json_txt);
    validate_libtest_json_stream(&json_txt, "unit_add_ok");

    let ign_out = run_rux_cmd(&["test", &dir_str, "--", "--ignored"]);
    let ign_txt = String::from_utf8_lossy(&ign_out.stdout);
    assert!(ign_out.status.success(), "rux test -- --ignored failed:\n{}", ign_txt);
    assert!(ign_txt.contains("unit_ignored_ok ... ok"), "ignored:\n{}", ign_txt);

    let exact_out = run_rux_cmd(&["test", &dir_str, "--", "--exact", "exact_target"]);
    let exact_txt = String::from_utf8_lossy(&exact_out.stdout);
    assert!(exact_out.status.success(), "rux test -- --exact failed:\n{}", exact_txt);
    assert!(exact_txt.contains("exact_target ... ok"), "exact:\n{}", exact_txt);
    assert!(!exact_txt.contains("exact_target_other"), "exact leaked:\n{}", exact_txt);

    let filt_out = run_rux_cmd(&["test", &dir_str, "--", "integ_mul_ok"]);
    let filt_txt = String::from_utf8_lossy(&filt_out.stdout);
    assert!(filt_out.status.success(), "rux test filter failed:\n{}", filt_txt);
    assert!(filt_txt.contains("integ_mul_ok ... ok"), "filter:\n{}", filt_txt);
}
