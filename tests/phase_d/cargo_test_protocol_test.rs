//! Wave D3 `rux test` & `RUSTC=rux cargo test --offline` protocol integration test suite.
//!
//! Seeds anchor contract checks for `TestAttrMeta` cold storage, `RustcInvocation`
//! `--test` / lint flag parsing, and `rux` `rustc -vV` driver probing before Wave D3
//! `libtest` harness synthesis lands.

use rux::core::cold_meta::{AstColdMeta, TestAttrMeta};
use rux::sema::diag::DiagSeverity;
use std::process::Command;

#[path = "../../src/cli/rustc_args.rs"]
#[allow(dead_code)]
mod rustc_args_harness;

use rustc_args_harness::RustcInvocation;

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
    assert_eq!(
        cfg.effective_severity("unused_imports"),
        Some(DiagSeverity::Error)
    );
    assert_eq!(cfg.effective_severity("dead_code"), None);
}

#[test]
fn rux_binary_responds_to_rustc_version_probe() {
    let out = Command::new(env!("CARGO_BIN_EXE_rux"))
        .arg("-vV")
        .output()
        .expect("run rux -vV");
    assert!(out.status.success(), "rux -vV failed: {:?}", out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("rustc "), "unexpected -vV stdout:\n{}", stdout);
    assert!(stdout.contains("binary: rux"), "unexpected -vV stdout:\n{}", stdout);
}
