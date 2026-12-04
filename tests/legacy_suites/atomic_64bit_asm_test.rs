//! # Rux Wave A3 64-Bit Scalars, Atomics, and Inline `asm!` 5-Way + `rustc -O` Parity Suite
//!
//! Compiles complete Rux source programs end-to-end and asserts byte-for-byte
//! stdout and exit-code equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)` (when ISA-compatible)
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (created in `%TEMP%` and cleaned up)
//! 6. Host `rustc -O` reference binary (when `rustc` is available)
//!
//! Also tests `service::cache` object-bundle roundtrip for 64-bit VRegs / `RuntimePrintInt64`
//! and negative semantic rejections (`E0133`, invalid `Ordering`, `AtomicPtr::fetch_add`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::service::cache::{decode_object_bundle, encode_object_bundle};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_a3_parity_{}_{}_{}",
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
    let mut table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);

    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: sema diagnostics: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (mir_o0, mir_o2)
}

fn verify_mir_lanes(name: &str, mir_o0: &MirModule, mir_o2: &MirModule, expected_exit: i32) -> (i32, String) {
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );
    (ret_o0, out_o0)
}

fn verify_x64_jit_and_pe(
    name: &str,
    mir_o2: &MirModule,
    guard: &TempDirGuard,
    expected_ret: i32,
    expected_out: &str,
) {
    let jit_img =
        StaticLinker::link_host_jit(mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, expected_ret, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        expected_out.as_bytes(),
        "{name}: HostJit stdout mismatch\nMirVm:\n{expected_out}\nHostJit:\n{}",
        jit_rep.stdout
    );

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));

        let pe_run = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
        assert_eq!(
            pe_run.status.code(),
            Some(expected_ret),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_run.stderr)
        );
        assert_eq!(
            pe_run.stdout.as_slice(),
            expected_out.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{expected_out}\nPE:\n{}",
            String::from_utf8_lossy(&pe_run.stdout)
        );
    }
}

fn verify_arm64_lane(
    name: &str,
    mir_o2: &MirModule,
    expected_ret: i32,
    expected_out: &str,
) {
    let arm_img = StaticLinker::link_standalone(mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(arm_rep.exit_code, expected_ret, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        expected_out.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{expected_out}\nArm64:\n{}",
        arm_rep.stdout
    );
}

fn verify_rustc_golden(
    name: &str,
    rux_src: &str,
    guard: &TempDirGuard,
    expected_ret: i32,
    expected_out: &str,
) {
    let Ok(ver) = Command::new("rustc").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }
    let wrapped = if rux_src.contains("fn main() -> i32") {
        format!(
            "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_unsafe, unused_imports)]\n{}\nfn main() {{ std::process::exit(__rux_test_entry()); }}\n",
            rux_src.replacen("fn main() -> i32", "fn __rux_test_entry() -> i32", 1)
        )
    } else {
        format!(
            "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_unsafe, unused_imports)]\n{}\n",
            rux_src
        )
    };
    let rs_path = guard.path.join("ref.rs");
    let rc_exe = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });
    fs::write(&rs_path, wrapped).unwrap();

    let compile = Command::new("rustc")
        .args([
            "--edition=2021",
            "-O",
            rs_path.to_str().unwrap(),
            "-o",
            rc_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("{name}: rustc compile failed: {e}"));
    assert!(
        compile.status.success(),
        "{name}: rustc -O failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let rc_run = Command::new(&rc_exe)
        .output()
        .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
    assert_eq!(
        rc_run.status.code(),
        Some(expected_ret),
        "{name}: rustc -O exit mismatch (rustc={:?}, rux={})",
        rc_run.status.code(),
        expected_ret
    );
    assert_eq!(
        rc_run.stdout.as_slice(),
        expected_out.as_bytes(),
        "{name}: rustc -O stdout mismatch\nMirVm:\n{expected_out}\nrustc:\n{}",
        String::from_utf8_lossy(&rc_run.stdout)
    );
}

fn assert_a3_five_way_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) {
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);
    let (ret_o0, out_o0) = verify_mir_lanes(name, &mir_o0, &mir_o2, expected_exit);
    let guard = TempDirGuard::new(name);
    verify_x64_jit_and_pe(name, &mir_o2, &guard, ret_o0, &out_o0);
    verify_arm64_lane(name, &mir_o2, ret_o0, &out_o0);
    verify_rustc_golden(name, rux_src, &guard, ret_o0, &out_o0);
}

fn assert_a3_x64_and_mir_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) {
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);
    let (ret_o0, out_o0) = verify_mir_lanes(name, &mir_o0, &mir_o2, expected_exit);
    let guard = TempDirGuard::new(name);
    verify_x64_jit_and_pe(name, &mir_o2, &guard, ret_o0, &out_o0);
    verify_rustc_golden(name, rux_src, &guard, ret_o0, &out_o0);
}

fn assert_a3_arm64_and_mir(name: &str, rux_src: &str, expected_exit: i32) {
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);
    let (ret_o0, out_o0) = verify_mir_lanes(name, &mir_o0, &mir_o2, expected_exit);
    verify_arm64_lane(name, &mir_o2, ret_o0, &out_o0);
}

fn assert_sema_rejects_with(name: &str, rux_src: &str, expected_code: &str) {
    let mut table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        !sema.is_ok(),
        "{name}: expected sema rejection with {expected_code}, but analysis succeeded"
    );
    assert!(
        sema.diagnostics.iter().any(|d| d.code == expected_code),
        "{name}: expected diagnostic {expected_code}, got {:?}",
        sema.diagnostics
    );
}

#[test]
fn test_e2e_64bit_literals_arith_shifts_casts_and_boundaries() {
    let src = r#"
fn main() -> i32 {
    let a: i64 = 5_000_000_000_i64;
    let b: i64 = -9_000_000_000_i64;
    let u: u64 = 0x1_2345_6789_ABCD_u64;
    let min_i: i64 = -9223372036854775808_i64;
    let max_u: u64 = 18446744073709551615u64;
    let sz_i: isize = -7_000_000_000_isize;
    let sz_u: usize = 8_000_000_000_usize;

    let sum_s: i64 = a + b;
    let diff_s: i64 = a - b;
    let prod_s: i64 = 123_456_789_i64 * 987_654_i64;
    let div_s: i64 = b / 3_i64;
    let rem_s: i64 = b % 7_i64;

    let u_add: u64 = u + 0x1111_2222_3333_u64;
    let u_sub: u64 = u - 0x0000_0001_0000_0000_u64;
    let u_mul: u64 = 1_000_000_007_u64 * 2_000_000_033_u64;
    let u_div: u64 = max_u / 1_000_000_000_u64;
    let u_rem: u64 = max_u % 1_000_000_000_u64;

    let bit_and: u64 = u & 0xFFFF_0000_FFFF_0000_u64;
    let bit_or: u64 = u | 0x0000_0000_0000_00FF_u64;
    let bit_xor: i64 = a ^ b;
    let shl_u: u64 = 1_u64 << 45;
    let shr_s: i64 = (-0x1_0000_0000_i64) >> 4;
    let shr_u: u64 = 0x8000_0000_0000_0000_u64 >> 60;
    let wrap_u: u64 = (max_u - 5_u64) + 12_u64;

    let cmp_u: bool = (max_u > 10_u64) && (0x8000_0000_0000_0000_u64 > 5_u64);
    let cmp_s: bool = (min_i < b) && (b < 0_i64) && (a > 2_147_483_647_i64);

    let from_i8: i64 = (-42i8) as i64;
    let from_u8: u64 = 250u8 as u64;
    let from_i32: i64 = (-2_000_000_000i32) as i64;
    let from_u32: u64 = 4_000_000_000u32 as u64;
    let to_i32: i32 = (a + 7_i64) as i32;
    let to_u32: u32 = (u >> 16) as u32;
    let to_i8: i8 = (-129_i64) as i8;
    let to_u8: u8 = (0x12AB_u64) as u8;

    println!("{}", a);
    println!("{}", b);
    println!("{}", u);
    println!("{}", min_i);
    println!("{}", max_u);
    println!("{},{},{},{},{},{}", sz_i, sz_u, sum_s, diff_s, prod_s, div_s);
    println!("{},{},{},{},{},{}", rem_s, u_add, u_sub, u_mul, u_div, u_rem);
    println!("{},{},{},{},{},{},{}", bit_and, bit_or, bit_xor, shl_u, shr_s, shr_u, wrap_u);
    println!("{},{},{},{},{},{},{}", from_i8, from_u8, from_i32, from_u32, to_i32, to_u32, to_i8);
    println!("{},{},{}", to_u8, if cmp_u { 1 } else { 0 }, if cmp_s { 1 } else { 0 });

    if cmp_u && cmp_s { 21 } else { 99 }
}
"#;
    assert_a3_five_way_plus_rustc("64bit_arith_shifts_casts", src, 21);
}

#[test]
fn test_e2e_64bit_non_inline_calls_structs_arrays_and_vec() {
    let src = r#"
struct WideBox {
    tag: i32,
    s: i64,
    u: u64,
    offset: isize,
    len: usize,
}

fn wide_mix_non_inline(
    p0: i64,
    p1: u64,
    p2: isize,
    p3: usize,
    p4: i64,
    p5: u64,
    p6: i32,
) -> i64 {
    let mut acc: i64 = p0 - p4;
    let mut uacc: u64 = p1 ^ p5;
    let mut k: i32 = 0;
    while k < p6 {
        let step: i64 = (k as i64) * 1_000_000_007_i64;
        acc = acc + step;
        uacc = uacc + (p3 as u64) + ((k as u64) << 33);
        if (k % 2) == 0 {
            acc = acc + (p2 as i64);
        } else {
            acc = acc - (p2 as i64);
        }
        if acc > 50_000_000_000_i64 {
            acc = acc - 10_000_000_000_i64;
        } else {
            acc = acc + 123_456_789_i64;
        }
        uacc = uacc ^ (uacc >> 17);
        k = k + 1;
    }
    let extra: i64 = (uacc & 0x7FFF_FFFF_FFFF_FFFF_u64) as i64;
    acc + (extra >> 5)
}

fn sum_u64_arr(arr: [u64; 4]) -> u64 {
    let mut total: u64 = 0_u64;
    let mut idx: usize = 0;
    while idx < 4 {
        total = total + arr[idx];
        idx = idx + 1;
    }
    total
}

fn main() -> i32 {
    let wb = WideBox {
        tag: 7,
        s: -5_500_000_000_i64,
        u: 0x0010_2030_4050_6070_u64,
        offset: -3_333_333_333_isize,
        len: 4_444_444_444_usize,
    };
    let r1 = wide_mix_non_inline(
        wb.s,
        wb.u,
        wb.offset,
        wb.len,
        9_000_000_001_i64,
        0xCAFE_BABE_1234_5678_u64,
        6,
    );

    let mut arr: [u64; 4] = [
        10_000_000_001_u64,
        20_000_000_002_u64,
        30_000_000_003_u64,
        40_000_000_004_u64,
    ];
    let mut i: usize = 1;
    arr[i] = arr[i] + 5_000_000_000_u64;
    i = 3;
    arr[i] = arr[i] ^ 0x1111_2222_3333_4444_u64;
    let arr_sum = sum_u64_arr(arr);

    let mut vec64: Vec<i64> = Vec::new();
    vec64.push(5_000_000_000_i64);
    vec64.push(-8_000_000_000_i64);
    vec64.push(r1);
    let mut vsum: i64 = 0_i64;
    let mut vi: usize = 0;
    while vi < vec64.len() {
        vsum = vsum + vec64[vi];
        vi = vi + 1;
    }

    println!("{},{},{},{}", wb.tag, r1, arr_sum, vsum);
    ((vsum & 0x3F_i64) as i32) + wb.tag
}
"#;
    assert_a3_five_way_plus_rustc("64bit_calls_structs_arr_vec", src, 20);
}

#[test]
fn test_e2e_atomics_all_types_cas_fences_and_loop_barrier() {
    let src = r#"
use core::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicI64, AtomicU64, AtomicIsize, AtomicUsize,
    AtomicPtr, Ordering, fence, compiler_fence,
};

fn main() -> i32 {
    let flag = AtomicBool::new(false);
    let old_b = flag.swap(true, Ordering::AcqRel);
    let cur_b = flag.load(Ordering::Acquire);
    flag.store(false, Ordering::Release);
    let after_b = flag.load(Ordering::SeqCst);

    let a32 = AtomicI32::new(-10);
    let p_add32 = a32.fetch_add(25, Ordering::SeqCst);
    let p_sub32 = a32.fetch_sub(4, Ordering::Relaxed);
    let p_or32 = a32.fetch_or(0x40, Ordering::Acquire);
    let p_xor32 = a32.fetch_xor(0x03, Ordering::Release);
    let p_and32 = a32.fetch_and(0xFF, Ordering::AcqRel);
    let v32 = a32.load(Ordering::SeqCst);

    let u32a = AtomicU32::new(100u32);
    let prev_u32 = u32a.fetch_add(50u32, Ordering::Relaxed);
    let sw_u32 = u32a.swap(300u32, Ordering::SeqCst);
    let cur_u32 = u32a.load(Ordering::Acquire);

    let a64 = AtomicI64::new(5_000_000_000_i64);
    let mut loop_sum: i64 = 0_i64;
    let mut step: i64 = 1_i64;
    while step <= 4_i64 {
        let prev = a64.fetch_add(1_000_000_000_i64 * step, Ordering::SeqCst);
        let obs = a64.load(Ordering::Acquire);
        loop_sum = loop_sum + prev + obs;
        if step == 2_i64 {
            a64.store(-3_000_000_000_i64, Ordering::Release);
        }
        step = step + 1_i64;
    }
    let post_loop_64 = a64.load(Ordering::SeqCst);

    let u64a = AtomicU64::new(0x1_0000_0000_u64);
    let _u64_old1 = u64a.fetch_or(0x0000_00AA_u64, Ordering::Relaxed);
    let _u64_old2 = u64a.fetch_xor(0x0000_00FF_u64, Ordering::Relaxed);
    let _u64_old3 = u64a.fetch_and(0xFFFF_FFFF_FFFF_FF0F_u64, Ordering::Relaxed);
    let cas_ok = match u64a.compare_exchange(
        0x1_0000_0005_u64,
        0x2_0000_0099_u64,
        Ordering::SeqCst,
        Ordering::Acquire,
    ) {
        Ok(prev) => prev,
        Err(actual) => actual + 1_u64,
    };
    let cas_err = match u64a.compare_exchange(
        0x1_0000_0005_u64,
        0x9_9999_9999_u64,
        Ordering::AcqRel,
        Ordering::Relaxed,
    ) {
        Ok(prev) => prev,
        Err(actual) => actual + 7_u64,
    };

    let isz = AtomicIsize::new(-500_isize);
    let isz_prev = isz.fetch_sub(-250_isize, Ordering::SeqCst);
    let usz = AtomicUsize::new(1024_usize);
    let usz_prev = usz.fetch_add(2048_usize, Ordering::SeqCst);

    let mut target_a: i32 = 77;
    let mut target_b: i32 = 88;
    let pa: *mut i32 = &raw mut target_a;
    let pb: *mut i32 = &raw mut target_b;
    let aptr = AtomicPtr::<i32>::new(pa);
    let loaded_p1 = aptr.load(Ordering::Acquire);
    let cas_p_ok = match aptr.compare_exchange(pa, pb, Ordering::SeqCst, Ordering::Acquire) {
        Ok(prev) => if prev == pa { 1 } else { 0 },
        Err(_) => -1,
    };
    let cas_p_err = match aptr.compare_exchange(pa, pa, Ordering::SeqCst, Ordering::Relaxed) {
        Ok(_) => -1,
        Err(actual) => if actual == pb { 1 } else { 0 },
    };
    let loaded_p2 = aptr.load(Ordering::SeqCst);
    let p_val1 = unsafe { *loaded_p1 };
    let p_val2 = unsafe { *loaded_p2 };

    fence(Ordering::SeqCst);
    compiler_fence(Ordering::Acquire);

    println!(
        "{},{},{},{},{},{},{},{},{}",
        if old_b { 1 } else { 0 },
        if cur_b { 1 } else { 0 },
        if after_b { 1 } else { 0 },
        p_add32,
        p_sub32,
        p_or32,
        p_xor32,
        p_and32,
        v32
    );
    println!("{},{},{}", prev_u32, sw_u32, cur_u32);
    println!("{},{},{},{},{}", loop_sum, post_loop_64, cas_ok, cas_err, u64a.load(Ordering::SeqCst));
    println!("{},{},{},{},{},{}", isz_prev, isz.load(Ordering::SeqCst), usz_prev, usz.load(Ordering::SeqCst), cas_p_ok, cas_p_err);
    println!("{},{}", p_val1, p_val2);

    if cas_p_ok == 1 && cas_p_err == 1 && p_val1 == 77 && p_val2 == 88 { 33 } else { 1 }
}
"#;
    assert_a3_five_way_plus_rustc("atomics_all_types_cas_loop", src, 33);
}

#[test]
fn test_e2e_inline_asm_portable_five_way_plus_rustc() {
    let src = r#"
use core::arch::asm;

fn main() -> i32 {
    let mut x: i32 = 15;
    let y: i32 = 27;
    let mut copied: i32 = 0;

    unsafe {
        asm!("nop");
        asm!("mov {0}, {1}", out(reg) copied, in(reg) x);
        asm!("add {0}, {1}", inout(reg) x, in(reg) y);
        asm!("sub {0}, 5", inout(reg) x);
        asm!("xor {0}, {1}", inout(reg) copied, in(reg) y);
    }

    let mut w0: i64 = 5_000_000_000_i64;
    let w1: i64 = 1_234_567_890_i64;
    let mut w_out: i64 = 0_i64;
    unsafe {
        asm!("mov {0}, {1}", out(reg) w_out, in(reg) w0);
        asm!("add {0}, {1}", inout(reg) w0, in(reg) w1);
        asm!("sub {0}, 1000", inout(reg) w0);
        asm!("xor {0}, {1}", inout(reg) w_out, in(reg) w1);
    }

    println!("{},{},{},{}", x, copied, w0, w_out);
    x + copied
}
"#;
    // x = (15 + 27) - 5 = 37, copied = 15 ^ 27 = 20 -> 37 + 20 = 57
    assert_a3_five_way_plus_rustc("inline_asm_portable", src, 57);
}

#[test]
fn test_e2e_inline_asm_x86_64_and_aarch64_isa_specific() {
    let x64_src = r#"
use core::arch::asm;

fn main() -> i32 {
    let mut a: i64 = 4_000_000_010_i64;
    let mut b: i64 = 4_000_000_099_i64;
    unsafe {
        asm!("nop");
        asm!("pause");
        asm!("mfence");
        asm!("lfence");
        asm!("sfence");
        asm!("xchg {0}, {1}", inout(reg) a, inout(reg) b);
    }
    println!("{},{}", a, b);
    ((a - b) as i32) & 0x7F
}
"#;
    // a becomes 4000000099, b becomes 4000000010 -> a - b = 89
    assert_a3_x64_and_mir_plus_rustc("inline_asm_x64_specific", x64_src, 89);

    let arm_src = r#"
use core::arch::asm;

fn main() -> i32 {
    let mut v: i64 = 100_000_000_000_i64;
    unsafe {
        asm!("nop");
        asm!("yield");
        asm!("dmb ish");
        asm!("dsb sy");
        asm!("isb");
        asm!("add {0}, {0}, #42", inout(reg) v);
    }
    println!("{}", v);
    ((v - 100_000_000_000_i64) as i32)
}
"#;
    assert_a3_arm64_and_mir("inline_asm_arm64_specific", arm_src, 42);
}

#[test]
fn test_e2e_cache_roundtrip_preserves_wide_vregs_and_print_int64() {
    let src = r#"
use core::sync::atomic::{AtomicI64, Ordering};

fn main() -> i32 {
    let c = AtomicI64::new(5_000_000_000_i64);
    let old = c.fetch_add(123_456_789_i64, Ordering::SeqCst);
    let cur = c.load(Ordering::Acquire);
    println!("{}", old);
    println!("{}", cur);
    ((cur - old) & 0x7F_i64) as i32
}
"#;
    let (_, mir_o2) = compile_mir_pair("cache_roundtrip", src);
    let objs = StaticLinker::compile_module_objects(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2);
    assert!(
        objs.iter().any(|o| o.regalloc.has_64bit_vreg && !o.regalloc.wide_vregs.is_empty()),
        "expected wide_vregs and has_64bit_vreg in compiled object"
    );
    let encoded = encode_object_bundle(mir_o2.entry_index, &objs);
    let (decoded_entry, decoded_objs) =
        decode_object_bundle(&encoded).expect("decode_object_bundle must succeed");
    assert_eq!(decoded_entry, mir_o2.entry_index);
    assert_eq!(decoded_objs.len(), objs.len());
    for (orig, dec) in objs.iter().zip(decoded_objs.iter()) {
        assert_eq!(dec.regalloc.has_64bit_vreg, orig.regalloc.has_64bit_vreg);
        assert_eq!(dec.regalloc.wide_vregs, orig.regalloc.wide_vregs);
        assert_eq!(dec.relocs, orig.relocs);
    }
    let linked = StaticLinker::link_standalone_objects(
        &decoded_objs,
        decoded_entry,
        TargetTriple::X86_64Windows,
        OptLevel::O2,
    )
    .expect("re-linking decoded object bundle must succeed");
    assert!(
        linked.symbol_offsets.contains_key("__rux_rt_print_i64_ln"),
        "re-linked binary must contain __rux_rt_print_i64_ln"
    );
}

#[test]
fn test_sema_rejects_invalid_atomic_ordering_ptr_fetch_add_and_safe_asm() {
    assert_sema_rejects_with(
        "atomic_store_acquire_rejected",
        r#"
use core::sync::atomic::{AtomicI64, Ordering};
fn main() -> i32 {
    let a = AtomicI64::new(1);
    a.store(2, Ordering::Acquire);
    0
}
"#,
        "E0308",
    );

    assert_sema_rejects_with(
        "atomic_load_release_rejected",
        r#"
use core::sync::atomic::{AtomicI32, Ordering};
fn main() -> i32 {
    let a = AtomicI32::new(1);
    a.load(Ordering::Release)
}
"#,
        "E0308",
    );

    assert_sema_rejects_with(
        "atomic_cas_failure_release_rejected",
        r#"
use core::sync::atomic::{AtomicU64, Ordering};
fn main() -> i32 {
    let a = AtomicU64::new(1);
    let _ = a.compare_exchange(1, 2, Ordering::SeqCst, Ordering::Release);
    0
}
"#,
        "E0308",
    );

    assert_sema_rejects_with(
        "atomic_ptr_fetch_add_rejected",
        r#"
use core::sync::atomic::{AtomicPtr, Ordering};
fn main() -> i32 {
    let mut x: i32 = 1;
    let p = AtomicPtr::new(&raw mut x);
    let _ = p.fetch_add(1, Ordering::SeqCst);
    0
}
"#,
        "E0599",
    );

    assert_sema_rejects_with(
        "asm_outside_unsafe_rejected",
        r#"
use core::arch::asm;
fn main() -> i32 {
    asm!("nop");
    0
}
"#,
        "E0133",
    );
}
