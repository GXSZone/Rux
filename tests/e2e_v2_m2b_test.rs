//! # M2-B Cross-Layer Integration & 5-Way Parity Verification Suite
//!
//! Verifies end-to-end integration across `core`, `syntax`, `sema`, `mir`, `isa`, `link`, and `emit`:
//! 1. Unsigned integer types (`u8`, `u16`, `u32`, `usize`), radix literals (`0x`/`0b`/`0o`),
//!    unsigned division/remainder/comparison/logical-right-shift, and truncating `as` casts.
//! 2. Zero-CRT `std::fs::read_to_string` and `std::fs::read` against temporary files in `%TEMP%`.
//! 3. Zero-CRT CLI arguments (`std::env::args()`) and `assert!` / `assert_eq!` / `assert_ne!` failure
//!    capture (exit code 101, line reporting, and zero heap leak).
//! 4. 5-way semantic parity (`MirVm(O0)` == `MirVm(O2)` == `HostJit(O2)` == `Arm64VerifierVm(O2)`
//!    == `rustc -O`) plus native Win64 PE execution on Windows hosts.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::SemaAnalyzer;
use rux::syntax::PodParser;

fn verify_five_way_with_cli(
    name: &str,
    rux_src: &str,
    rustc_src: &str,
    cli_args: &[String],
    expected: &str,
) {
    let ast =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.is_ok(),
        "{name}: unexpected sema errors: {:?}",
        sema.diagnostics
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&ast, opt);
        let (ret, out, audit) = MirVm::execute_audited_with_cli(&mir, &[0, 0], cli_args)
            .unwrap_or_else(|e| panic!("{name}: MirVm({opt:?}) failed: {e}"));
        assert_eq!(ret, 0, "{name}: MirVm({opt:?}) nonzero exit {ret}");
        assert_eq!(out, expected, "{name}: MirVm({opt:?}) stdout mismatch");
        assert_eq!(audit.live_allocs, 0, "{name}: MirVm({opt:?}) leak: {audit:?}");
        assert_eq!(audit.live_bytes, 0, "{name}: MirVm({opt:?}) byte leak: {audit:?}");
        assert_eq!(audit.double_frees, 0, "{name}: MirVm({opt:?}) double-free: {audit:?}");
        assert_eq!(audit.use_after_frees, 0, "{name}: MirVm({opt:?}) UAF: {audit:?}");
    }

    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jrep = JitExecutor::execute_audited_with_args(&jit_img, 0, 0, cli_args)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jrep.exit_code, 0, "{name}: HostJit nonzero exit");
    assert_eq!(jrep.stdout, expected, "{name}: HostJit stdout mismatch");
    assert_eq!(jrep.live_allocs, 0, "{name}: HostJit leaked {} allocs", jrep.live_allocs);
    assert_eq!(jrep.assertion_failed, None, "{name}: HostJit unexpected assert failure");

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
            .unwrap_or_else(|e| panic!("{name}: Arm64 link failed: {e}"));
    let arm_rep = Arm64VerifierVm::execute_with_report(
        &arm_img.code,
        arm_img.entry_offset,
        0,
        0,
        cli_args,
    )
    .unwrap_or_else(|e| panic!("{name}: Arm64 exec failed: {e}"));
    assert_eq!(arm_rep.exit_code, 0, "{name}: Arm64 nonzero exit");
    assert_eq!(arm_rep.stdout, expected, "{name}: Arm64 stdout mismatch");
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64 leaked {} mmap allocs",
        arm_rep.live_mmap_allocs
    );

    // On Windows host, also verify native Win64 PE executable output & zero-CRT runtime.
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 link failed: {e}"));
        let pe_bytes =
            emit_binary(&pe_img, 0, 0).unwrap_or_else(|e| panic!("{name}: Win64 emit failed: {e}"));
        let pe_path = std::env::temp_dir().join(format!("rux_m2b_{name}_{}.exe", std::process::id()));
        write_binary_to_file(&pe_bytes, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write PE failed: {e}"));
        let pe_args: Vec<&str> = cli_args.iter().skip(1).map(|s| s.as_str()).collect();
        let pe_out = Command::new(&pe_path)
            .args(&pe_args)
            .output()
            .unwrap_or_else(|e| panic!("{name}: run PE failed: {e}"));
        let _ = fs::remove_file(&pe_path);
        assert!(
            pe_out.status.success(),
            "{name}: Win64 PE exited with {:?}, stderr: {}",
            pe_out.status.code(),
            String::from_utf8_lossy(&pe_out.stderr)
        );
        let pe_stdout = String::from_utf8_lossy(&pe_out.stdout).replace("\r\n", "\n");
        assert_eq!(pe_stdout, expected, "{name}: Win64 PE stdout mismatch");
    }

    let tmp_dir: PathBuf = PathBuf::from("target").join(format!("m2b_parity_{name}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let src_path = tmp_dir.join("main.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) { "rc.exe" } else { "rc" });
    fs::write(&src_path, rustc_src).unwrap();
    let rc = Command::new("rustc")
        .args(["-O", src_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .unwrap_or_else(|e| panic!("{name}: invoke rustc failed: {e}"));
    assert!(
        rc.status.success(),
        "{name}: rustc failed:\n{}",
        String::from_utf8_lossy(&rc.stderr)
    );
    let r_args: Vec<&str> = cli_args.iter().skip(1).map(|s| s.as_str()).collect();
    let r_run = Command::new(&exe_path).args(&r_args).output().unwrap();
    assert!(r_run.status.success(), "{name}: rustc binary exited nonzero");
    let rustc_out = String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n");
    assert_eq!(rustc_out, expected, "{name}: rustc parity mismatch");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_m2b_unsigned_literals_ops_and_truncating_casts_five_way() {
    let src = r#"
fn main() {
    let hex_v: u32 = 0x8000_0005u32;
    let bin_v: u8 = 0b1010_0101u8;
    let oct_v: u16 = 0o755u16;
    let neg: i32 = -1;
    let cast_u8: u8 = neg as u8;
    let cast_u16: u16 = neg as u16;

    let div_res: u32 = hex_v / 3u32;
    let rem_res: u32 = hex_v % 3u32;
    let shr_res: u32 = hex_v >> 1u32;

    let gt_flag: i32 = if hex_v > 100u32 { 1 } else { 0 };
    let lt_flag: i32 = if 100u32 < hex_v { 1 } else { 0 };
    let ge_flag: i32 = if hex_v >= 0x8000_0005u32 { 1 } else { 0 };
    let le_flag: i32 = if 0u32 <= hex_v { 1 } else { 0 };

    let mut acc: u32 = 0xFF00u32;
    acc = acc / 4u32;
    acc = acc % 1000u32;
    acc = acc >> 1u32;

    let wide: usize = (bin_v as usize) + (oct_v as usize);
    let neg_to_u: u32 = (-1_i32) as u32;
    let u8_to_i8: i8 = 255_u8 as i8;
    let u16_to_i16: i16 = 65535_u16 as i16;
    let fmt_u = format!("{}", neg_to_u);
    println!(
        "{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
        cast_u8, cast_u16, div_res, rem_res, shr_res,
        gt_flag, lt_flag, ge_flag, le_flag, acc, wide, bin_v,
        neg_to_u, u8_to_i8, u16_to_i16, fmt_u
    );
}
"#;
    verify_five_way_with_cli(
        "unsigned_ops",
        src,
        src,
        &["prog".to_string()],
        "255 65535 715827884 1 1073741826 1 1 1 1 160 658 165 4294967295 -1 -1 4294967295\n",
    );
}

#[test]
fn test_m2b_zero_crt_fs_read_and_cli_args_five_way() {
    let pid = std::process::id();
    let txt_path = std::env::temp_dir().join(format!("rux_m2b_test_{pid}.txt"));
    let bin_path = std::env::temp_dir().join(format!("rux_m2b_test_{pid}.bin"));
    let missing_path = std::env::temp_dir().join(format!("rux_m2b_missing_{pid}.txt"));

    let _ = fs::remove_file(&missing_path);
    fs::write(&txt_path, "hello_m2b_fs").expect("write temp txt");
    fs::write(&bin_path, [0x01u8, 0x02, 0xFF, 0x42]).expect("write temp bin");

    let txt_esc = txt_path.to_str().unwrap().replace('\\', "\\\\");
    let bin_esc = bin_path.to_str().unwrap().replace('\\', "\\\\");
    let miss_esc = missing_path.to_str().unwrap().replace('\\', "\\\\");

    let src = format!(
        r#"
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let argc = std::env::args().len();
    let a1 = &args[1];

    let txt_out = match std::fs::read_to_string("{txt_esc}") {{
        Ok(s) => s,
        Err(_) => String::from("ERR"),
    }};
    let txt_unwrap = std::fs::read_to_string("{txt_esc}").unwrap();

    let bin_sum: i32 = match std::fs::read("{bin_esc}") {{
        Ok(b) => (b.len() as i32) + (b[2] as i32) + (b[3] as i32),
        Err(_) => -1,
    }};

    let miss_res = std::fs::read_to_string("{miss_esc}");
    let miss_flag: i32 = match miss_res {{
        Ok(_) => 1,
        Err(_) => 0,
    }};

    println!("{{}} {{}} {{}} {{}} {{}} {{}}", argc, a1, txt_out, txt_unwrap.len(), bin_sum, miss_flag);
}}
"#
    );

    let cli_args = vec![
        "rux_m2b_app".to_string(),
        "alpha_arg".to_string(),
        "beta".to_string(),
    ];
    verify_five_way_with_cli(
        "fs_and_cli",
        &src,
        &src,
        &cli_args,
        "3 alpha_arg hello_m2b_fs 12 325 0\n",
    );

    let _ = fs::remove_file(&txt_path);
    let _ = fs::remove_file(&bin_path);
}

fn check_assert_fail_across_backends(name: &str, src: &str, expected_line: u32) {
    let ast =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.is_ok(),
        "{name}: unexpected sema errors: {:?}",
        sema.diagnostics
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&ast, opt);
        let (ret, _out, audit) = MirVm::execute_audited(&mir, &[0, 0])
            .unwrap_or_else(|e| panic!("{name}: MirVm({opt:?}) failed: {e}"));
        assert_eq!(ret, 101, "{name}: MirVm({opt:?}) expected exit 101, got {ret}");
        assert_eq!(
            audit.assertion_failed,
            Some(expected_line),
            "{name}: MirVm({opt:?}) line mismatch"
        );
        assert_eq!(audit.live_allocs, 0, "{name}: MirVm({opt:?}) leaked on assert fail");
        assert_eq!(audit.double_frees, 0, "{name}: MirVm({opt:?}) double free on assert fail");
    }

    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jrep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jrep.exit_code, 101, "{name}: HostJit expected exit 101");
    assert_eq!(
        jrep.assertion_failed,
        Some(expected_line),
        "{name}: HostJit assert line mismatch"
    );
    assert_eq!(jrep.live_allocs, 0, "{name}: HostJit leaked on assert fail");

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
            .unwrap_or_else(|e| panic!("{name}: Arm64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64 exec failed: {e}"));
    assert_eq!(arm_rep.exit_code, 101, "{name}: Arm64 expected exit 101");
    assert_eq!(arm_rep.live_mmap_allocs, 0, "{name}: Arm64 leaked on assert fail");

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 link failed: {e}"));
        let pe_bytes =
            emit_binary(&pe_img, 0, 0).unwrap_or_else(|e| panic!("{name}: Win64 emit failed: {e}"));
        let pe_path =
            std::env::temp_dir().join(format!("rux_m2b_assert_{name}_{}.exe", std::process::id()));
        write_binary_to_file(&pe_bytes, &pe_path).unwrap();
        let pe_status = Command::new(&pe_path).status().unwrap();
        let _ = fs::remove_file(&pe_path);
        assert_eq!(
            pe_status.code(),
            Some(101),
            "{name}: Win64 PE expected exit 101, got {:?}",
            pe_status.code()
        );
    }
}

#[test]
fn test_m2b_assert_macros_pass_and_failure_capture_zero_leak() {
    let pass_src = r#"
fn main() {
    let x: u32 = 42u32;
    assert!(x > 10u32);
    assert_eq!(x, 42u32);
    assert_ne!(x, 41u32);
    println!("ok");
}
"#;
    verify_five_way_with_cli("assert_pass", pass_src, pass_src, &["prog".to_string()], "ok\n");

    let fail_assert_src = "fn main() {\n    let s = String::from(\"clean_me\");\n    assert!(s.len() == 99);\n}\n";
    check_assert_fail_across_backends("assert_cond", fail_assert_src, 3);

    let fail_eq_src = "fn main() {\n    let v = vec![1, 2, 3];\n    assert_eq!(v.len(), 5);\n}\n";
    check_assert_fail_across_backends("assert_eq", fail_eq_src, 3);

    let fail_ne_src = "fn main() {\n    let a: u32 = 7u32;\n    let b: u32 = 7u32;\n    assert_ne!(a, b);\n}\n";
    check_assert_fail_across_backends("assert_ne", fail_ne_src, 4);
}
