//! # Rux Wave A6 Unlimited Call Arguments (>16 Args) 5-Way + `rustc -O` Parity Suite
//!
//! Verifies that `MirInst` fits within 16 bytes, `call_args_pool` lifts the 16-arg cap,
//! and 20-arg / 28-arg functions mixing `i32`, `i64`, `f64`, and `*const i32` execute
//! identically across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe`
//! 6. Host `rustc -O` reference binary

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{CallArgEntry, MirInst, MirLowerer, MirModule, MirVm};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_a6_many_args_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn compile_mir_pair(name: &str, rux_src: &str) -> (MirModule, MirModule) {
    let table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (mir_o0, mir_o2)
}

fn verify_five_way_and_rustc(
    name: &str,
    rux_src: &str,
    rust_src: &str,
    expected_arg_counts: &[u16],
) {
    let guard = TempDirGuard::new(name);
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);

    for &cnt in expected_arg_counts {
        assert!(
            mir_o2.functions.iter().any(|f| {
                f.insts.iter().any(|inst| {
                    matches!(inst, MirInst::Call { arg_count, .. } if *arg_count == cnt)
                })
            }),
            "{name}: expected non-inlined MirInst::Call with arg_count={cnt} in O2 MIR"
        );
    }

    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(
        arm_rep.exit_code, ret_o0,
        "{name}: Arm64VerifierVm exit mismatch"
    );
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: HostJit stdout mismatch\nMirVm:\n{out_o0}\nHostJit:\n{}",
        jit_rep.stdout
    );

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));
        let pe_run = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: run Win64 PE failed: {e}"));
        assert_eq!(
            pe_run.status.code(),
            Some(ret_o0),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_run.stderr)
        );
        assert_eq!(
            pe_run.stdout.as_slice(),
            out_o0.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{out_o0}\nPE:\n{}",
            String::from_utf8_lossy(&pe_run.stdout)
        );
    }

    if let Ok(rustc_ver) = Command::new("rustc").arg("--version").output() {
        if rustc_ver.status.success() {
            let rs_path = guard.path.join(format!("{name}_ref.rs"));
            let rs_exe = guard.path.join(if cfg!(windows) {
                format!("{name}_ref.exe")
            } else {
                format!("{name}_ref")
            });
            fs::write(&rs_path, rust_src).expect("write rust reference source");
            let compile = Command::new("rustc")
                .arg("-O")
                .arg(&rs_path)
                .arg("-o")
                .arg(&rs_exe)
                .output()
                .expect("spawn rustc");
            assert!(
                compile.status.success(),
                "{name}: rustc -O failed: {}",
                String::from_utf8_lossy(&compile.stderr)
            );
            let ref_run = Command::new(&rs_exe).output().expect("run rustc binary");
            assert_eq!(
                ref_run.status.code(),
                Some(ret_o0),
                "{name}: rustc -O exit mismatch"
            );
            assert_eq!(
                ref_run.stdout.as_slice(),
                out_o0.as_bytes(),
                "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
                String::from_utf8_lossy(&ref_run.stdout)
            );
        }
    }
}

#[test]
fn test_mir_inst_layout_size_contract() {
    assert!(
        std::mem::size_of::<MirInst>() <= 16,
        "MirInst size {} must be <= 16 bytes",
        std::mem::size_of::<MirInst>()
    );
    assert_eq!(std::mem::size_of::<CallArgEntry>(), 4);
}

#[test]
fn test_20_args_mixed_i32_i64_f64_ptr_five_way_and_rustc_parity() {
    let rux_src = r#"
unsafe fn mix20(
    a0: i32, a1: i64, a2: f64, a3: *const i32, a4: i32,
    a5: f64, a6: i64, a7: i32, a8: f64, a9: *const i32,
    a10: i32, a11: i64, a12: f64, a13: i32, a14: f64,
    a15: i64, a16: *const i32, a17: f64, a18: i32, a19: i64
) -> i32 {
    if a0 > 0 {
        return unsafe {
            mix20(
                a0 - 1, a1 + 1i64, a2 + 0.5, a3, a4,
                a5, a6, a7, a8, a9,
                a10, a11, a12, a13, a14,
                a15, a16, a17, a18, a19
            )
        };
    }
    let p0: i32 = unsafe { *a3 };
    let p1: i32 = unsafe { *a9 };
    let p2: i32 = unsafe { *a16 };
    let fsum: f64 = a2 + a5 + a8 + a12 + a14 + a17;
    let f_int: i32 = fsum as i32;
    let lsum: i64 = a1 + a6 + a11 + a15 + a19;
    let isum: i32 = a0 + a4 + a7 + a10 + a13 + a18;
    println!("p0={} p1={} p2={}", p0, p1, p2);
    println!("lsum={} f_int={} isum={}", lsum, f_int, isum);
    let hi: i32 = ((lsum >> 32) & 255) as i32;
    let lo: i32 = (lsum & 255) as i32;
    (p0 + p1 * 2 + p2 * 3 + f_int + isum + hi + lo) & 127
}

fn main() -> i32 {
    let x0: i32 = 11;
    let x1: i32 = 23;
    let x2: i32 = 37;
    let px0: *const i32 = &raw const x0;
    let px1: *const i32 = &raw const x1;
    let px2: *const i32 = &raw const x2;
    let r: i32 = unsafe {
        mix20(
            9, 0x1_0000_0002i64, 1.5, px0, 5,
            2.25, 0x2_0000_0004i64, 7, 3.75, px1,
            9, -5i64, 4.5, 11, 5.25,
            0x3_0000_0008i64, px2, 6.75, 13, 100i64
        )
    };
    println!("ret20={}", r);
    r
}
"#;

    let rust_src = r#"
unsafe fn mix20(
    a0: i32, a1: i64, a2: f64, a3: *const i32, a4: i32,
    a5: f64, a6: i64, a7: i32, a8: f64, a9: *const i32,
    a10: i32, a11: i64, a12: f64, a13: i32, a14: f64,
    a15: i64, a16: *const i32, a17: f64, a18: i32, a19: i64
) -> i32 {
    if a0 > 0 {
        return mix20(
            a0 - 1, a1 + 1i64, a2 + 0.5, a3, a4,
            a5, a6, a7, a8, a9,
            a10, a11, a12, a13, a14,
            a15, a16, a17, a18, a19
        );
    }
    let p0: i32 = *a3;
    let p1: i32 = *a9;
    let p2: i32 = *a16;
    let fsum: f64 = a2 + a5 + a8 + a12 + a14 + a17;
    let f_int: i32 = fsum as i32;
    let lsum: i64 = a1 + a6 + a11 + a15 + a19;
    let isum: i32 = a0 + a4 + a7 + a10 + a13 + a18;
    println!("p0={} p1={} p2={}", p0, p1, p2);
    println!("lsum={} f_int={} isum={}", lsum, f_int, isum);
    let hi: i32 = ((lsum >> 32) & 255) as i32;
    let lo: i32 = (lsum & 255) as i32;
    (p0 + p1 * 2 + p2 * 3 + f_int + isum + hi + lo) & 127
}

fn main() {
    let x0: i32 = 11;
    let x1: i32 = 23;
    let x2: i32 = 37;
    let px0: *const i32 = &x0 as *const i32;
    let px1: *const i32 = &x1 as *const i32;
    let px2: *const i32 = &x2 as *const i32;
    let r: i32 = unsafe {
        mix20(
            9, 0x1_0000_0002i64, 1.5, px0, 5,
            2.25, 0x2_0000_0004i64, 7, 3.75, px1,
            9, -5i64, 4.5, 11, 5.25,
            0x3_0000_0008i64, px2, 6.75, 13, 100i64
        )
    };
    println!("ret20={}", r);
    std::process::exit(r);
}
"#;

    verify_five_way_and_rustc("mix20", rux_src, rust_src, &[20]);
}

#[test]
fn test_28_args_spilling_both_gp_and_fp_on_all_abis_five_way_and_rustc_parity() {
    let rux_src = r#"
unsafe fn mix28(
    a0: i32, f0: f64, l0: i64, p0: *const i32,
    a1: i32, f1: f64, l1: i64, f2: f64,
    a2: i32, f3: f64, l2: i64, f4: f64,
    a3: i32, f5: f64, l3: i64, f6: f64,
    a4: i32, f7: f64, l4: i64, f8: f64,
    a5: i32, f9: f64, l5: i64, p1: *const i32,
    a6: i32, f10: f64, a7: i32, l6: i64
) -> i32 {
    if a0 > 0 {
        return unsafe {
            mix28(
                a0 - 1, f0 + 0.25, l0 + 1i64, p0,
                a1, f1, l1, f2,
                a2, f3, l2, f4,
                a3, f5, l3, f6,
                a4, f7, l4, f8,
                a5, f9, l5, p1,
                a6, f10, a7, l6
            )
        };
    }
    let pv0: i32 = unsafe { *p0 };
    let pv1: i32 = unsafe { *p1 };
    let fsum: f64 = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10;
    let f_scaled: i32 = (fsum * 4.0) as i32;
    let isum: i32 = a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8;
    let lsum: i64 = l0 + l1 + l2 + l3 + l4 + l5 + l6;
    println!("pv={} {}", pv0, pv1);
    println!("f_scaled={} isum={} lsum={}", f_scaled, isum, lsum);
    println!("tail a7={} f10_int={} l6={}", a7, (f10 * 2.0) as i32, l6);
    let lpart: i32 = ((lsum >> 32) ^ (lsum & 0xFFFF)) as i32;
    (pv0 + pv1 + f_scaled + isum + lpart) & 127
}

fn main() -> i32 {
    let v0: i32 = 17;
    let v1: i32 = 41;
    let p0: *const i32 = &raw const v0;
    let p1: *const i32 = &raw const v1;
    let r: i32 = unsafe {
        mix28(
            9, 0.25, 0x10_0000_0001i64, p0,
            2, 0.50, 0x20_0000_0002i64, 0.75,
            3, 1.00, -3i64, 1.25,
            4, 1.50, 0x05_0000_0004i64, 1.75,
            5, 2.00, 6i64, 2.25,
            6, 2.50, 7i64, p1,
            7, 2.75, 8, -9i64
        )
    };
    println!("ret28={}", r);
    r
}
"#;

    let rust_src = r#"
unsafe fn mix28(
    a0: i32, f0: f64, l0: i64, p0: *const i32,
    a1: i32, f1: f64, l1: i64, f2: f64,
    a2: i32, f3: f64, l2: i64, f4: f64,
    a3: i32, f5: f64, l3: i64, f6: f64,
    a4: i32, f7: f64, l4: i64, f8: f64,
    a5: i32, f9: f64, l5: i64, p1: *const i32,
    a6: i32, f10: f64, a7: i32, l6: i64
) -> i32 {
    if a0 > 0 {
        return mix28(
            a0 - 1, f0 + 0.25, l0 + 1i64, p0,
            a1, f1, l1, f2,
            a2, f3, l2, f4,
            a3, f5, l3, f6,
            a4, f7, l4, f8,
            a5, f9, l5, p1,
            a6, f10, a7, l6
        );
    }
    let pv0: i32 = *p0;
    let pv1: i32 = *p1;
    let fsum: f64 = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10;
    let f_scaled: i32 = (fsum * 4.0) as i32;
    let isum: i32 = a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8;
    let lsum: i64 = l0 + l1 + l2 + l3 + l4 + l5 + l6;
    println!("pv={} {}", pv0, pv1);
    println!("f_scaled={} isum={} lsum={}", f_scaled, isum, lsum);
    println!("tail a7={} f10_int={} l6={}", a7, (f10 * 2.0) as i32, l6);
    let lpart: i32 = ((lsum >> 32) ^ (lsum & 0xFFFF)) as i32;
    (pv0 + pv1 + f_scaled + isum + lpart) & 127
}

fn main() {
    let v0: i32 = 17;
    let v1: i32 = 41;
    let p0: *const i32 = &v0 as *const i32;
    let p1: *const i32 = &v1 as *const i32;
    let r: i32 = unsafe {
        mix28(
            9, 0.25, 0x10_0000_0001i64, p0,
            2, 0.50, 0x20_0000_0002i64, 0.75,
            3, 1.00, -3i64, 1.25,
            4, 1.50, 0x05_0000_0004i64, 1.75,
            5, 2.00, 6i64, 2.25,
            6, 2.50, 7i64, p1,
            7, 2.75, 8, -9i64
        )
    };
    println!("ret28={}", r);
    std::process::exit(r);
}
"#;

    verify_five_way_and_rustc("mix28", rux_src, rust_src, &[28]);
}
