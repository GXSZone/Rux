//! Phase D Wave D5 final sign-off integration test suite.
//!
//! Enforces the Phase D acceptance gate:
//! 1. Deterministic 200-case 6-way differential fuzzing
//!    (`Parser -> Sema -> MIR O0 -> MirVm(O0/O2) -> Arm64VerifierVm(O2) -> HostJit(O2) -> Native x86_64 -> rustc -O`)
//!    with zero heap leaks and bit-exact stdout / exit-code parity.
//! 2. Release Win64 PE zero-bloat size budgets (`showcase.exe <= 2048 B`,
//!    `telemetry_engine.exe <= 4608 B`, `rpn_calc.exe <= 8704 B`).
//! 3. Debuginfo (`-g` / `--debuginfo` / `-C split-debuginfo=packed`) host & cross-target builds,
//!    plus zero-bloat non-debug equivalence.
//! 4. UI diagnostics, `--error-format=json`, and CLI lint policy (`-W`/`-D`/`-A`/`--cap-lints`).
//! 5. Cleanup of all temporary and sample target artifacts.

use rux::core::{OptLevel, Span, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::{
    format_json_diagnostic, populate_ast_view_masks, DiagSeverity, DiagnosticLabel,
    DiagnosticRenderer, LintConfig, LintLevel, SemaAnalyzer, SemaDiagnostic, SemaOptions,
};
use rux::service::JsonVal;
use rux::syntax::PodParser;
use rux::verify::{DifferentialFuzzer, FuzzConfig};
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
    let dir = std::env::temp_dir().join(format!("rux_d5_signoff_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create d5 signoff temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> PathBuf {
    let release_exe = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("release")
        .join(format!("rux{}", TargetTriple::host().exe_suffix()));
    if release_exe.is_file() {
        release_exe
    } else {
        PathBuf::from(env!("CARGO_BIN_EXE_rux"))
    }
}

struct RuxSixWayEval {
    ret_code: i32,
    stdout: Vec<u8>,
    nat_exe_path: PathBuf,
    ref_rs_path: PathBuf,
    ref_exe_path: PathBuf,
}

fn run_rux_five_lanes(case_idx: usize, src: &str, case_dir: &Path) -> RuxSixWayEval {
    let name = format!("d5_fuzz_case_{:03}", case_idx);
    let mut table = PodParser::parse_module(src)
        .unwrap_or_else(|e| panic!("{name}: parse error: {e:?}\nSource:\n{src}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: sema error: {:?}\nSource:\n{src}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);

    // Lane 1: MirVm (O0) audited
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");

    // Lane 2: MirVm (O2) audited
    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(out_o2.as_bytes(), out_o0.as_bytes(), "{name}: MirVm(O2) stdout mismatch");

    // Lane 3: AArch64 Verifier VM (O2) audited
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(arm_rep.live_mmap_allocs, 0, "{name}: Arm64VerifierVm leaked heap");
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch"
    );

    // Lane 4: HostJit (O2) audited
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(jit_rep.stdout.as_bytes(), out_o0.as_bytes(), "{name}: HostJit stdout mismatch");

    // Lane 5: Native host binary (x86_64-windows on Windows)
    let nat_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::host(), OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: Native link failed: {e}"));
    let nat_bin = emit_binary(&nat_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: Native emit_binary failed: {e}"));
    let nat_exe_path = case_dir.join(format!("{name}_nat{}", TargetTriple::host().exe_suffix()));
    write_binary_to_file(&nat_bin, &nat_exe_path)
        .unwrap_or_else(|e| panic!("{name}: write native exe failed: {e}"));
    let nat_out = Command::new(&nat_exe_path)
        .output()
        .unwrap_or_else(|e| panic!("{name}: run native binary failed: {e}"));
    assert_eq!(
        nat_out.status.code(),
        Some(ret_o0),
        "{name}: Native exit mismatch"
    );
    assert_eq!(
        nat_out.stdout,
        out_o0.as_bytes(),
        "{name}: Native stdout mismatch"
    );

    let ref_rs_path = case_dir.join(format!("{name}_ref.rs"));
    let ref_exe_path = case_dir.join(format!("{name}_ref{}", TargetTriple::host().exe_suffix()));
    let mut rustc_src = String::from("#![allow(unused)]\n");
    rustc_src.push_str(src);
    fs::write(&ref_rs_path, &rustc_src).expect("write reference rustc source");

    RuxSixWayEval {
        ret_code: ret_o0,
        stdout: out_o0.into_bytes(),
        nat_exe_path,
        ref_rs_path,
        ref_exe_path,
    }
}

fn verify_200_case_six_way_fuzzing(tmp_root: &Path) {
    const CASES: usize = 200;
    const SEED: u64 = 0x2026_1205_D550_0001;

    // Step 1: Parameterized 4-way DifferentialFuzzer suite across all 200 cases.
    let report = DifferentialFuzzer::run_suite(FuzzConfig {
        cases: CASES,
        seed: SEED,
    })
    .expect("200-case DifferentialFuzzer 4-way suite must converge with zero mismatch");
    assert_eq!(report.cases_run, CASES);
    assert!(report.total_mir_insts_o0 >= report.total_mir_insts_o2);
    assert!(report.total_x86_bytes > 0);
    assert!(report.total_arm64_bytes > 0);

    // Step 2: Standalone 200-case 6-way equivalence (including Native x86_64 and rustc -O).
    let fuzz_dir = tmp_root.join("fuzz_6way_200");
    fs::create_dir_all(&fuzz_dir).expect("create fuzz_6way_200 dir");

    let mut evals = Vec::with_capacity(CASES);
    for case_idx in 0..CASES {
        let src = DifferentialFuzzer::generate_standalone_rust(SEED, case_idx);
        let case_dir = fuzz_dir.join(format!("c_{:03}", case_idx));
        fs::create_dir_all(&case_dir).expect("create per-case dir");
        evals.push(run_rux_five_lanes(case_idx, &src, &case_dir));
    }

    // Parallelize independent `rustc -O` compilation & execution across bounded worker threads
    // so 200 real `rustc -O` invocations complete quickly without weakening any per-case check.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= evals.len() {
                    break;
                }
                let ev = &evals[idx];
                let rc_compile = Command::new("rustc")
                    .args(["--edition=2021", "-O"])
                    .arg(&ev.ref_rs_path)
                    .arg("-o")
                    .arg(&ev.ref_exe_path)
                    .output()
                    .unwrap_or_else(|e| panic!("case #{idx}: invoke rustc -O failed: {e}"));
                assert!(
                    rc_compile.status.success(),
                    "case #{idx}: rustc -O failed:\n{}",
                    String::from_utf8_lossy(&rc_compile.stderr)
                );
                let rc_out = Command::new(&ev.ref_exe_path)
                    .output()
                    .unwrap_or_else(|e| panic!("case #{idx}: execute rustc binary failed: {e}"));
                assert_eq!(
                    rc_out.status.code(),
                    Some(ev.ret_code),
                    "case #{idx}: rustc -O vs Rux exit mismatch"
                );
                assert_eq!(
                    rc_out.stdout,
                    ev.stdout,
                    "case #{idx}: rustc -O vs Rux stdout mismatch"
                );
                let _ = fs::remove_file(&ev.nat_exe_path);
                let _ = fs::remove_file(&ev.ref_exe_path);
                let _ = fs::remove_file(&ev.ref_rs_path);
            });
        }
    });
}

fn verify_release_pe_sizes_and_exec(rux: &Path, tmp_root: &Path) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let pe_dir = tmp_root.join("release_pe");
    fs::create_dir_all(&pe_dir).expect("create release_pe dir");

    let cases = [
        ("samples/showcase.rs", "showcase.exe", 2048u64, "[Rux] fib(10) = 55"),
        (
            "samples/telemetry_engine",
            "telemetry_engine.exe",
            4608u64,
            "recs=",
        ),
        ("samples/rpn_calc", "rpn_calc.exe", 8704u64, "RPN"),
    ];

    for (rel_input, out_name, max_bytes, expected_marker) in cases {
        let input_path = manifest_dir.join(rel_input);
        let out_path = pe_dir.join(out_name);
        let build = Command::new(rux)
            .args([
                "build",
                input_path.to_str().expect("utf8 input path"),
                "--opt",
                "--no-cache",
                "--target",
                "x86_64-windows",
                "--out",
                out_path.to_str().expect("utf8 out path"),
            ])
            .output()
            .unwrap_or_else(|e| panic!("rux build `{rel_input}` failed to spawn: {e}"));
        assert!(
            build.status.success(),
            "rux build `{rel_input}` failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&build.stdout),
            String::from_utf8_lossy(&build.stderr)
        );

        let pe_bytes = fs::read(&out_path).expect("read Win64 PE binary");
        assert!(pe_bytes.starts_with(b"MZ"), "`{rel_input}` missing MZ PE header");
        let actual_size = pe_bytes.len() as u64;
        assert!(
            actual_size <= max_bytes,
            "`{rel_input}` Win64 PE size {actual_size} B exceeds budget {max_bytes} B"
        );

        if cfg!(windows) {
            let exec = Command::new(&out_path)
                .output()
                .unwrap_or_else(|e| panic!("run `{out_name}` failed: {e}"));
            assert_eq!(
                exec.status.code(),
                Some(0),
                "`{out_name}` exited non-zero: {:?}",
                exec.status.code()
            );
            let stdout = String::from_utf8_lossy(&exec.stdout);
            assert!(
                stdout.contains(expected_marker),
                "`{out_name}` stdout missing `{expected_marker}`:\n{stdout}"
            );
        }
    }
}

fn verify_debuginfo_and_zero_bloat_gate(rux: &Path, tmp_root: &Path) {
    let dbg_dir = tmp_root.join("debuginfo");
    fs::create_dir_all(&dbg_dir).expect("create debuginfo dir");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. Verify default non-debug build is bit-identical to `-C debuginfo=0` on showcase.rs.
    let showcase = manifest_dir.join("samples/showcase.rs");
    let out_default = dbg_dir.join("showcase_default.exe");
    let out_zero = dbg_dir.join("showcase_g0.exe");
    let b_def = Command::new(rux)
        .args([
            "build",
            showcase.to_str().expect("utf8 showcase"),
            "--opt",
            "--no-cache",
            "--target",
            "x86_64-windows",
            "--out",
            out_default.to_str().expect("utf8 out_default"),
        ])
        .output()
        .expect("build default showcase");
    assert!(b_def.status.success(), "default showcase build failed");

    let b_zero = Command::new(rux)
        .args([
            "build",
            showcase.to_str().expect("utf8 showcase"),
            "--opt",
            "--no-cache",
            "-C",
            "debuginfo=0",
            "--target",
            "x86_64-windows",
            "--out",
            out_zero.to_str().expect("utf8 out_zero"),
        ])
        .output()
        .expect("build -C debuginfo=0 showcase");
    assert!(b_zero.status.success(), "-C debuginfo=0 showcase build failed");
    assert_eq!(
        fs::read(&out_default).expect("read default showcase"),
        fs::read(&out_zero).expect("read -C debuginfo=0 showcase"),
        "default build must remain bit-for-bit identical to `-C debuginfo=0`"
    );

    // 2. Verify `-g`, `--debuginfo=line-tables-only`, and `-C split-debuginfo=packed` builds & execution.
    let app_rs = dbg_dir.join("dbg_app.rs");
    fs::write(
        &app_rs,
        "fn mul_add(a: i32, b: i32) -> i32 { a * b + 3 }\nfn main() -> i32 { mul_add(6, 7) }\n",
    )
    .expect("write dbg_app.rs");

    let flag_sets: &[&[&str]] = &[
        &["-g"],
        &["--debuginfo=line-tables-only"],
        &["-C", "debuginfo=1", "-C", "split-debuginfo=packed"],
    ];
    for (idx, flags) in flag_sets.iter().enumerate() {
        let exe_path = dbg_dir.join(format!("dbg_{idx}{}", TargetTriple::host().exe_suffix()));
        let mut cmd = Command::new(rux);
        cmd.args([
            "build",
            app_rs.to_str().expect("utf8 app_rs"),
            "--opt",
            "--no-cache",
            "--out",
            exe_path.to_str().expect("utf8 exe_path"),
        ]);
        cmd.args(*flags);
        let out = cmd.output().expect("rux build with debuginfo flags");
        assert!(
            out.status.success(),
            "rux build {:?} failed:\n{}",
            flags,
            String::from_utf8_lossy(&out.stderr)
        );
        let exec = Command::new(&exe_path).output().expect("run debuginfo binary");
        assert_eq!(exec.status.code(), Some(45), "debuginfo binary exit mismatch");
    }

    // 3. Cross-target `-g` object/executable emission smoke check.
    let cross_targets = [
        ("x86_64-windows", "cross_win.exe", b"MZ".as_slice()),
        ("x86_64-linux", "cross_lin.elf", b"\x7FELF".as_slice()),
        ("aarch64-linux", "cross_arm_lin.elf", b"\x7FELF".as_slice()),
        (
            "aarch64-macos",
            "cross_arm_mac.macho",
            &0xFEED_FACFu32.to_le_bytes()[..],
        ),
    ];
    for (triple, fname, magic) in cross_targets {
        let out_file = dbg_dir.join(fname);
        let out = Command::new(rux)
            .args([
                "build",
                app_rs.to_str().expect("utf8 app_rs"),
                "--opt",
                "--no-cache",
                "-g",
                "--target",
                triple,
                "--out",
                out_file.to_str().expect("utf8 cross out_file"),
            ])
            .output()
            .expect("rux cross build -g");
        assert!(
            out.status.success(),
            "rux build -g --target {triple} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&out_file).expect("read cross-target debuginfo output");
        assert!(
            bytes.starts_with(magic),
            "target `{triple}` debuginfo output missing expected magic header"
        );
    }
}

fn verify_ui_diagnostics_and_lints(rux: &Path, tmp_root: &Path) {
    let ui_dir = tmp_root.join("ui_lints");
    let out_dir = ui_dir.join("meta_out");
    fs::create_dir_all(&out_dir).expect("create ui meta_out dir");

    // 1. In-process LintConfig + DiagnosticRenderer + JSON diagnostic contract.
    let mut cfg = LintConfig::new();
    cfg.apply_cli_flag(LintLevel::Deny, "unused_variables");
    assert_eq!(cfg.effective_level("unused_variables"), LintLevel::Deny);
    cfg.apply_cli_flag(LintLevel::Allow, "dead_code");
    assert_eq!(cfg.effective_severity("dead_code"), None);

    let sample_src = "fn main() {\n    let x = 10;\n    let y = 20;\n}\n";
    let y_pos = sample_src.find("let y").expect("find let y") as u32;
    let diag = SemaDiagnostic::lint(
        "unused_variables",
        "unused_variables",
        DiagSeverity::Warning,
        "unused variable: `y`".to_string(),
        Span::new(y_pos + 4, y_pos + 5),
    )
    .with_labels(vec![DiagnosticLabel {
        span: Span::new(y_pos + 4, y_pos + 5),
        message: "never read".to_string(),
    }])
    .with_help(Some("prefix it with an underscore: `_y`".to_string()));
    let rendered = DiagnosticRenderer::render_sema("ui_sample.rs", sample_src, &diag);
    assert!(rendered.contains("warning: unused variable: `y`"));
    assert!(rendered.contains("= help: prefix it with an underscore: `_y`"));

    let json_line = format_json_diagnostic("ui_sample.rs", sample_src, &diag, "warning");
    let parsed = JsonVal::parse(&json_line).expect("valid JSON diagnostic");
    assert_eq!(parsed.get("level").and_then(JsonVal::as_str), Some("warning"));

    // 2. Live `rux` subprocess lint & `--error-format=json` verification.
    let warn_rs = ui_dir.join("warn_case.rs");
    fs::write(&warn_rs, "fn main() -> i32 {\n    let unused_val: i32 = 7;\n    0\n}\n")
        .expect("write warn_case.rs");

    let warn_pass = Command::new(rux)
        .args([
            "--crate-name",
            "warn_case",
            "--crate-type",
            "bin",
            "--emit=metadata",
            "--out-dir",
            out_dir.to_str().expect("utf8 out_dir"),
            warn_rs.to_str().expect("utf8 warn_rs"),
        ])
        .output()
        .expect("run rux on warning fixture");
    assert!(warn_pass.status.success(), "default warning should pass");
    let warn_stderr = String::from_utf8_lossy(&warn_pass.stderr);
    assert!(
        warn_stderr.contains("warning:"),
        "expected warning on stderr:\n{warn_stderr}"
    );

    let warn_deny = Command::new(rux)
        .args([
            "--crate-name",
            "warn_case",
            "--crate-type",
            "bin",
            "--emit=metadata",
            "-D",
            "warnings",
            "--out-dir",
            out_dir.to_str().expect("utf8 out_dir"),
            warn_rs.to_str().expect("utf8 warn_rs"),
        ])
        .output()
        .expect("run rux -D warnings");
    assert!(
        !warn_deny.status.success(),
        "`-D warnings` must fail on unused variable warning"
    );

    let warn_allow = Command::new(rux)
        .args([
            "--crate-name",
            "warn_case",
            "--crate-type",
            "bin",
            "--emit=metadata",
            "-A",
            "warnings",
            "--out-dir",
            out_dir.to_str().expect("utf8 out_dir"),
            warn_rs.to_str().expect("utf8 warn_rs"),
        ])
        .output()
        .expect("run rux -A warnings");
    assert!(warn_allow.status.success(), "`-A warnings` must succeed");
    assert!(
        !String::from_utf8_lossy(&warn_allow.stderr).contains("warning:"),
        "`-A warnings` must suppress warning emission"
    );

    // 3. Error + JSON diagnostic output check (real E0308 type mismatch).
    let err_rs = ui_dir.join("err_case.rs");
    fs::write(
        &err_rs,
        "fn main() {\n    let x: f32 = 1.0f32;\n    let _y: f64 = x + 2.0f64;\n}\n",
    )
    .expect("write err_case.rs");
    let err_json = Command::new(rux)
        .args([
            "--crate-name",
            "err_case",
            "--crate-type",
            "bin",
            "--emit=metadata",
            "--error-format=json",
            "--out-dir",
            out_dir.to_str().expect("utf8 out_dir"),
            err_rs.to_str().expect("utf8 err_rs"),
        ])
        .output()
        .expect("run rux --error-format=json on error fixture");
    assert!(!err_json.status.success(), "type mismatch fixture must fail");
    let err_stderr = String::from_utf8_lossy(&err_json.stderr);
    let mut found_error_json = false;
    for line in err_stderr.lines().map(str::trim).filter(|l| l.starts_with('{')) {
        if let Ok(val) = JsonVal::parse(line) {
            if val.get("level").and_then(JsonVal::as_str) == Some("error") {
                found_error_json = true;
                break;
            }
        }
    }
    assert!(
        found_error_json,
        "expected structured error JSON diagnostic on stderr:\n{err_stderr}"
    );

    // Verify SemaOptions default lint check passes cleanly on showcase.rs.
    let showcase_src = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/showcase.rs"),
    )
    .expect("read samples/showcase.rs");
    let mut ast = PodParser::parse_module(&showcase_src).expect("parse showcase.rs");
    populate_ast_view_masks(&mut ast);
    let rep = SemaAnalyzer::analyze_with_options(&ast, &SemaOptions::default());
    assert!(rep.is_ok(), "showcase.rs sema failed: {:?}", rep.diagnostics);
}

fn clean_sample_targets() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "samples/target",
        "samples/telemetry_engine/target",
        "samples/rpn_calc/target",
        "samples/core_subset/target",
        "samples/serde_subset/target",
    ] {
        let p = manifest_dir.join(rel);
        if p.exists() {
            let _ = fs::remove_dir_all(&p);
        }
    }
}

#[test]
fn test_phase_d_final_signoff() {
    let rux = rux_exe();
    assert!(rux.is_file(), "Stage-0 rux binary not found at {}", rux.display());
    let tmp = make_temp_dir("final");

    verify_200_case_six_way_fuzzing(&tmp.0);
    verify_release_pe_sizes_and_exec(&rux, &tmp.0);
    verify_debuginfo_and_zero_bloat_gate(&rux, &tmp.0);
    verify_ui_diagnostics_and_lints(&rux, &tmp.0);

    drop(tmp);
    clean_sample_targets();
}
