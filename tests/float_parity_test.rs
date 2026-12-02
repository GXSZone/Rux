//! # Rux Wave A1 IEEE-754 Float (`f32`/`f64`) 5-Way + `rustc -O` Golden Parity Suite
//!
//! Compiles real Rux source programs end-to-end and asserts byte-for-byte stdout
//! and exit-code equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone Win64 PE `.exe` (cleaned up in `%TEMP%`)
//! 6. Host `rustc -O` reference binary (when `rustc` is available)

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_float_parity_{}_{}_{}",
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

fn assert_float_five_way_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) {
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

    // 1. MirVm(O0)
    let (ret_o0, out_o0, audit_o0) =
        MirVm::execute_audited(&mir_o0, &[]).unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    // 2. MirVm(O2)
    let (ret_o2, out_o2, audit_o2) =
        MirVm::execute_audited(&mir_o2, &[]).unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    // 3. Arm64VerifierVm(O2)
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    // 4. HostJit(O2)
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

    let guard = TempDirGuard::new(name);

    // 5. Standalone native Win64 PE .exe
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin =
            emit_binary(&pe_img, 0, 0).unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));

        let pe_run = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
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

    // 6. Host `rustc -O` reference parity (when `rustc` is available)
    if let Ok(ver) = Command::new("rustc").arg("--version").output() {
        if ver.status.success() {
            let rustc_src = format!(
                "#![allow(unused_variables, unused_mut, unused_parens, dead_code)]\n{}\nfn main() {{ std::process::exit(__rux_test_entry()); }}\n",
                rux_src.replacen("fn main()", "fn __rux_test_entry()", 1)
            );
            let rs_path = guard.path.join("ref.rs");
            let rc_exe = guard.path.join(if cfg!(windows) { "ref.exe" } else { "ref" });
            fs::write(&rs_path, rustc_src).unwrap();

            let compile = Command::new("rustc")
                .args([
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
                Some(ret_o0),
                "{name}: rustc -O exit mismatch"
            );
            assert_eq!(
                rc_run.stdout.as_slice(),
                out_o0.as_bytes(),
                "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
                String::from_utf8_lossy(&rc_run.stdout)
            );
        }
    }
}

#[test]
fn test_float_parity_1_arith_neg_zero_and_f32_f64() {
    let src = r#"
fn main() -> i32 {
    let a: f64 = 7.5;
    let b: f64 = 2.0;
    let add64: f64 = a + b;
    let sub64: f64 = a - b;
    let mul64: f64 = a * b;
    let div64: f64 = a / b;
    let rem64: f64 = a % b;

    let mut mut64: f64 = 10.0;
    mut64 += 2.5;
    mut64 -= 1.5;
    mut64 *= 2.0;
    mut64 /= 4.0;
    mut64 %= 3.0;

    let pz64: f64 = 0.0;
    let nz64: f64 = -0.0;
    let neg_pz64: f64 = -pz64;
    let inv_pz64: f64 = 1.0 / pz64;
    let inv_nz64: f64 = 1.0 / nz64;

    let x32: f32 = 9.5f32;
    let y32: f32 = 2.5f32;
    let add32: f32 = x32 + y32;
    let sub32: f32 = x32 - y32;
    let mul32: f32 = x32 * y32;
    let div32: f32 = x32 / y32;
    let rem32: f32 = x32 % y32;
    let pz32: f32 = 0.0f32;
    let nz32: f32 = -0.0f32;
    let neg_pz32: f32 = -pz32;
    let inv_pz32: f32 = 1.0f32 / pz32;
    let inv_nz32: f32 = 1.0f32 / nz32;

    println!("{}", add64);
    println!("{}", sub64);
    println!("{}", mul64);
    println!("{}", div64);
    println!("{}", rem64);
    println!("{}", mut64);
    println!("{}", pz64);
    println!("{}", nz64);
    println!("{}", neg_pz64);
    println!("{}", inv_pz64);
    println!("{}", inv_nz64);

    println!("{}", add32);
    println!("{}", sub32);
    println!("{}", mul32);
    println!("{}", div32);
    println!("{}", rem32);
    println!("{}", pz32);
    println!("{}", nz32);
    println!("{}", neg_pz32);
    println!("{}", inv_pz32);
    println!("{}", inv_nz32);

    return 42;
}
"#;
    assert_float_five_way_plus_rustc("arith_neg_zero", src, 42);
}

#[test]
fn test_float_parity_2_ieee754_comparisons_and_nan() {
    let src = r#"
fn b2i(b: bool) -> i32 {
    if b {
        return 1;
    } else {
        return 0;
    }
}

fn main() -> i32 {
    let x: f64 = 1.5;
    let y: f64 = 2.5;
    let pz: f64 = 0.0;
    let nz: f64 = -0.0;
    let nan64: f64 = 0.0 / 0.0;
    let nan32: f32 = 0.0f32 / 0.0f32;
    let p32: f32 = 1.25f32;
    let q32: f32 = 3.5f32;

    println!("{} {} {} {} {} {}", b2i(x == x), b2i(x != y), b2i(x < y), b2i(x <= x), b2i(y > x), b2i(y >= y));
    println!("{} {} {} {}", b2i(pz == nz), b2i(pz != nz), b2i(pz < nz), b2i(pz <= nz));
    println!("{} {} {} {} {} {}", b2i(nan64 == nan64), b2i(nan64 != nan64), b2i(nan64 < 1.0), b2i(nan64 <= 1.0), b2i(nan64 > 1.0), b2i(nan64 >= 1.0));
    println!("{} {} {} {} {} {}", b2i(nan64 == 0.0), b2i(nan64 != 0.0), b2i(1.0 < nan64), b2i(1.0 <= nan64), b2i(1.0 > nan64), b2i(1.0 >= nan64));
    println!("{} {} {} {} {} {}", b2i(nan32 == nan32), b2i(nan32 != nan32), b2i(nan32 < p32), b2i(nan32 <= q32), b2i(nan32 > p32), b2i(nan32 >= q32));
    println!("{} {} {} {}", b2i(p32 < q32), b2i(q32 > p32), b2i(p32 == 1.25f32), b2i(p32 != q32));

    let code: i32 = b2i(nan64 != nan64) * 10 + b2i(nan32 != nan32) * 5 + b2i(pz == nz) * 2 + b2i(!(nan64 == nan64));
    return code;
}
"#;
    assert_float_five_way_plus_rustc("ieee754_cmp_nan", src, 18);
}

#[test]
fn test_float_parity_3_saturating_casts_and_methods() {
    let src = r#"
fn main() -> i32 {
    let pos_frac: f64 = 42.875;
    let neg_frac: f64 = -19.75;
    let nan64: f64 = 0.0 / 0.0;
    let big_pos: f64 = 1e20;
    let big_neg: f64 = -1e20;
    let neg5: f64 = -5.0;

    let i_pos: i32 = pos_frac as i32;
    let i_neg: i32 = neg_frac as i32;
    let i_nan: i32 = nan64 as i32;
    let i_max: i32 = big_pos as i32;
    let i_min: i32 = big_neg as i32;
    let u_max: u32 = big_pos as u32;
    let u_neg: u32 = neg5 as u32;
    let u_nan: u32 = nan64 as u32;

    let f32_pos: f32 = 1e20f32;
    let f32_neg: f32 = -1e20f32;
    let f32_nan: f32 = 0.0f32 / 0.0f32;
    let f32_neg5: f32 = -5.0f32;
    let i32_from_f32_max: i32 = f32_pos as i32;
    let i32_from_f32_min: i32 = f32_neg as i32;
    let i32_from_f32_nan: i32 = f32_nan as i32;
    let u32_from_f32_max: u32 = f32_pos as u32;
    let u32_from_f32_neg: u32 = f32_neg5 as u32;

    let sv_i32: i32 = -123;
    let uv_u32: u32 = 3000000000u32;
    let sv_i64: i64 = -77;
    let uv_u64: u64 = 99;
    let f64_i32: f64 = sv_i32 as f64;
    let f64_u32: f64 = uv_u32 as f64;
    let f64_i64: f64 = sv_i64 as f64;
    let f64_u64: f64 = uv_u64 as f64;
    let f32_i32: f32 = sv_i32 as f32;
    let f32_u32: f32 = uv_u32 as f32;
    let f32_i64: f32 = sv_i64 as f32;
    let f32_u64: f32 = uv_u64 as f32;

    let up_f64: f64 = 3.25f32 as f64;
    let dn_f32: f32 = 6.5f64 as f32;

    let a64: f64 = (-9.0f64).abs();
    let s64: f64 = a64.sqrt();
    let a32: f32 = (-16.0f32).abs();
    let s32: f32 = a32.sqrt();

    let b32: u32 = (-2.5f32).to_bits();
    let r32: f32 = f32::from_bits(b32);
    let nz_bits32: u32 = (-0.0f32).to_bits();
    let nz_back32: f32 = f32::from_bits(nz_bits32);
    let pz_bits32: u32 = (0.0f32).to_bits();

    println!("{} {} {} {} {}", i_pos, i_neg, i_nan, i_max, i_min);
    println!("{} {} {}", u_max, u_neg, u_nan);
    println!("{} {} {} {} {}", i32_from_f32_max, i32_from_f32_min, i32_from_f32_nan, u32_from_f32_max, u32_from_f32_neg);
    println!("{} {} {} {}", f64_i32, f64_u32, f64_i64, f64_u64);
    println!("{} {} {} {}", f32_i32, f32_u32, f32_i64, f32_u64);
    println!("{} {}", up_f64, dn_f32);
    println!("{} {} {} {}", a64, s64, a32, s32);
    println!("{} {} {} {} {}", b32, r32, nz_bits32, nz_back32, pz_bits32);

    return (s64 as i32) + (s32 as i32) + i_pos;
}
"#;
    assert_float_five_way_plus_rustc("sat_casts_and_methods", src, 49);
}

#[test]
fn test_float_parity_4_structs_arrays_and_vecs() {
    let src = r#"
struct Point {
    tag: i32,
    x: f64,
    y: f32,
    z: f64,
}

fn main() -> i32 {
    let mut pt: Point = Point { tag: 7, x: 1.5, y: 2.25f32, z: 3.5 };
    pt.x = pt.x + 2.5;
    pt.z = pt.z * 2.0;

    let mut arr: [f64; 4] = [1.0, 2.5, -3.5, 4.0];
    arr[2] = 6.5;

    let mut i: i32 = 0;
    let mut arr_sum: f64 = 0.0;
    while i < 4 {
        arr_sum = arr_sum + arr[i as usize];
        i = i + 1;
    }

    let mut v64: Vec<f64> = Vec::new();
    v64.push(1.25);
    v64.push(2.75);
    v64.push(pt.x);
    let v64_sum: f64 = v64[0] + v64[1] + v64[2];

    let mut v32: Vec<f32> = Vec::new();
    v32.push(0.5f32);
    v32.push(pt.y);
    let v32_sum: f32 = v32[0] + v32[1];

    println!("{} {} {} {}", pt.tag, pt.x, pt.y, pt.z);
    println!("{} {} {}", arr_sum, v64_sum, v32_sum);

    return pt.tag + (arr_sum as i32) + (v64_sum as i32);
}
"#;
    assert_float_five_way_plus_rustc("structs_arrays_vecs", src, 29);
}

#[test]
fn test_float_parity_5_mixed_abi_nonleaf_calls_and_display_fmt() {
    let src = r#"
fn helper(k: i32, v: f64, w: f32) -> f64 {
    return (k as f64) + v * 2.0 + (w as f64);
}

fn mix(a: i32, b: f64, c: i32, d: f32, e: f64) -> f64 {
    let t1: f64 = helper(a, b, d);
    let t2: f64 = helper(c, e, d);
    println!("mid={} {}", t1, t2);
    return t1 + t2 + b - e;
}

fn mix_many(
    i0: i32,
    f0: f64,
    f1: f32,
    i1: i32,
    f2: f64,
    f3: f64,
    f4: f32,
    f5: f64,
    i2: i32,
) -> f64 {
    let sub: f64 = mix(i0, f0, i1, f1, f2);
    return sub + f3 + (f4 as f64) + f5 + (i2 as f64);
}

fn main() -> i32 {
    let live_a: f64 = 11.5;
    let live_b: f32 = 3.25f32;
    let r1: f64 = mix(2, 1.5, 4, 0.5f32, 3.0);
    let r2: f64 = mix_many(1, 2.0, 1.5f32, 3, 4.0, 5.5, 2.5f32, 6.0, 7);

    let d_int: f64 = 2.0;
    let d_frac: f64 = 2.5;
    let d_nz: f64 = -0.0;
    let d_nan: f64 = 0.0 / 0.0;
    let d_pinf: f64 = 1.0 / 0.0;
    let d_ninf: f64 = -1.0 / 0.0;

    println!("{}", live_a);
    println!("{}", live_b);
    println!("{}", r1);
    println!("{}", r2);
    println!("{}", d_int);
    println!("{}", d_frac);
    println!("{}", d_nz);
    println!("{}", d_nan);
    println!("{}", d_pinf);
    println!("{}", d_ninf);

    return (r1 as i32) + (r2 as i32);
}
"#;
    assert_float_five_way_plus_rustc("mixed_abi_and_display", src, 52);
}

#[test]
fn test_float_parity_6_sema_rejects_mixed_float_and_int_ops() {
    let bad_cases = [
        ("f32_plus_f64", "fn main() -> i32 { let a: f32 = 1.0f32; let b: f64 = 2.0; let c: f64 = a + b; return 0; }"),
        ("i32_plus_f64", "fn main() -> i32 { let a: i32 = 1; let b: f64 = 2.0; let c: f64 = a + b; return 0; }"),
        ("f64_plus_i32", "fn main() -> i32 { let a: f64 = 2.0; let b: i32 = 1; let c: f64 = a + b; return 0; }"),
        ("f32_cmp_f64", "fn main() -> i32 { let a: f32 = 1.0f32; let b: f64 = 1.0; if a == b { return 1; } return 0; }"),
        ("assign_f64_to_f32", "fn main() -> i32 { let a: f64 = 1.0; let b: f32 = a; return 0; }"),
        ("bitand_f64", "fn main() -> i32 { let a: f64 = 1.0; let b: f64 = 2.0; let c: f64 = a & b; return 0; }"),
    ];

    for (tag, src) in bad_cases {
        let mut table = PodParser::parse_module(src).unwrap_or_else(|e| panic!("{tag}: parse error: {e:?}"));
        populate_ast_view_masks(&mut table);
        let rep = SemaAnalyzer::analyze(&table);
        assert!(
            !rep.is_ok(),
            "{tag}: expected sema rejection for mixed/invalid float op, got ok"
        );
    }
}

#[test]
fn test_float_parity_7_high_fp_register_pressure_and_spills() {
    let src = r#"
fn dyn_f(k: i32) -> f64 {
    println!("k={}", k);
    return (k as f64) * 0.5 + 1.0;
}

fn step_acc(k: i32, x: f64) -> f64 {
    return x + (k as f64) * 0.25;
}

fn main() -> i32 {
    let f0: f64 = dyn_f(0);
    let f1: f64 = dyn_f(1);
    let f2: f64 = dyn_f(2);
    let f3: f64 = dyn_f(3);
    let f4: f64 = dyn_f(4);
    let f5: f64 = dyn_f(5);
    let f6: f64 = dyn_f(6);
    let f7: f64 = dyn_f(7);
    let f8: f64 = dyn_f(8);
    let f9: f64 = dyn_f(9);
    let f10: f64 = dyn_f(10);
    let f11: f64 = dyn_f(11);
    let f12: f64 = dyn_f(12);
    let f13: f64 = dyn_f(13);

    let mid: f64 = step_acc(4, f0);
    let sum_lo: f64 = f0 + f1 + f2 + f3 + f4 + f5 + f6;
    let sum_hi: f64 = f7 + f8 + f9 + f10 + f11 + f12 + f13;
    let total: f64 = mid + sum_lo + sum_hi;

    println!("{} {} {} {}", mid, sum_lo, sum_hi, total);
    return total as i32;
}
"#;
    assert_float_five_way_plus_rustc("fp_spills_and_calls", src, 61);
}

