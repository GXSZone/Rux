//! # Rux Wave A6-Part2 Optimization 5-Way + `rustc -O` Parity Suite
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (cleaned up from `%TEMP%`)
//! 6. Host `rustc -O` reference binary (when `rustc` is available)

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer, MirModule, MirVecOp, MirVm};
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
            "rux_a6_parity_{}_{}_{}",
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
    assert!(sema.is_ok(), "{name}: sema diagnostics: {:?}", sema.diagnostics);

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (mir_o0, mir_o2)
}

fn verify_five_way_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) -> MirModule {
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);

    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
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
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    let guard = TempDirGuard::new(name);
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

    if let Ok(ver) = Command::new("rustc").arg("--version").output() {
        if ver.status.success() {
            let wrapped = format!(
                "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports)]\n{}\nfn main() {{ std::process::exit(__rux_test_entry()); }}\n",
                rux_src.replacen("fn main() -> i32", "fn __rux_test_entry() -> i32", 1)
            );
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
                Some(ret_o0),
                "{name}: rustc -O exit mismatch (rustc={:?}, rux={})",
                rc_run.status.code(),
                ret_o0
            );
            assert_eq!(
                rc_run.stdout.as_slice(),
                out_o0.as_bytes(),
                "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
                String::from_utf8_lossy(&rc_run.stdout)
            );
        }
    }

    mir_o2
}

#[test]
fn test_bench_parity_1_magic_div_and_pow2_extremes() {
    let src = r#"
#[inline(never)]
fn eval_const_div_rem(x: i32) -> i32 {
    let d7 = x / 7;
    let r7 = x % 7;
    let r13 = x % 13;
    let dn7 = x / -7;
    let rn11 = x % -11;
    let d8 = x / 8;
    let r8 = x % 8;
    let d16 = x / 16;
    let r16 = x % 16;
    let dn8 = x / -8;
    let rn16 = x % -16;
    println!("{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        x, d7, r7, r13, dn7, rn11, d8, r8, d16, r16, dn8, rn16);
    (d7 ^ r13) + (dn7 ^ rn11) + (d8 ^ r8) + (d16 ^ r16) + dn8 + rn16 + r7
}

fn main() -> i32 {
    let mut inputs: Vec<i32> = Vec::new();
    inputs.push(0);
    inputs.push(1);
    inputs.push(-1);
    inputs.push(7);
    inputs.push(-7);
    inputs.push(8);
    inputs.push(-8);
    inputs.push(13);
    inputs.push(-13);
    inputs.push(16);
    inputs.push(-16);
    inputs.push(1234567);
    inputs.push(-1234567);
    inputs.push(2147483647);
    inputs.push(-2147483648);

    let mut acc: i32 = 0;
    let mut i: i32 = 0;
    while i < inputs.len() as i32 {
        acc = (acc ^ eval_const_div_rem(inputs[i as usize])) + (i & 3);
        i += 1;
    }
    println!("acc={}", acc);
    (acc & 63) + 1
}
"#;

    let (_, mir_o2) = compile_mir_pair("magic_div_check", src);
    let eval_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("eval_const_div_rem"))
        .expect("eval_const_div_rem in MIR");
    assert!(
        !eval_fn.insts.iter().any(|inst| matches!(
            inst,
            MirInst::BinOp {
                op: rux::core::BinaryOp::Div | rux::core::BinaryOp::Rem,
                ..
            }
        )),
        "expected all constant Div/Rem in eval_const_div_rem to be strength-reduced"
    );

    let (expected_exit, _, _) = MirVm::execute_audited(&mir_o2, &[]).unwrap();
    verify_five_way_plus_rustc("magic_div_extremes", src, expected_exit);
}

#[test]
fn test_bench_parity_2_short_loop_unroll_and_reg_reuse() {
    let src = r#"
#[inline(never)]
fn fib_loop_40(seed: i32) -> i32 {
    let mut a: i32 = seed & 127;
    let mut b: i32 = (seed + 1) & 127;
    let mut i: i32 = 0;
    while i < 40 {
        let next = (a + b) & 1073741823;
        a = b;
        b = next;
        i += 1;
    }
    b
}

fn fib_const_fold_40() -> i32 {
    let mut a: i32 = 1;
    let mut b: i32 = 2;
    let mut i: i32 = 0;
    while i < 40 {
        let next = (a + b) & 1073741823;
        a = b;
        b = next;
        i += 1;
    }
    b
}

fn main() -> i32 {
    let mut sum: i32 = fib_const_fold_40();
    let mut k: i32 = 0;
    while k < 25 {
        let f = fib_loop_40(k * 7 + 3);
        sum = (sum + f) & 1073741823;
        k += 1;
    }
    println!("fib_sum={}", sum);
    (sum % 97) + 5
}
"#;

    let (mir_o0, mir_o2) = compile_mir_pair("unroll_check", src);
    let (expected_exit, _, _) = MirVm::execute_audited(&mir_o0, &[]).unwrap();
    let fib_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("fib_loop_40"))
        .expect("fib_loop_40 in MIR");
    assert!(
        !fib_fn
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::Jump { .. } | MirInst::JumpIfZero { .. })),
        "expected 40-iter fib_loop_40 to be fully unrolled, got {:?}",
        fib_fn.insts
    );

    verify_five_way_plus_rustc("short_loop_unroll", src, expected_exit);
}

#[test]
fn test_bench_parity_3_licm_bce_select_and_fused_iter() {
    let src = r#"
#[inline(never)]
fn process_vec(v: &mut Vec<i32>, bias: i32, thresh: i32) -> i32 {
    let fused: i32 = v
        .iter()
        .copied()
        .map(|x| x * 3 + 1)
        .filter(|&x| (x & 3) != 0)
        .sum();

    let mut acc: i32 = 0;
    let mut i: usize = 0;
    while i < v.len() {
        let val = v[i];
        let picked = if val > thresh {
            val * 2 + bias
        } else {
            val - bias
        };
        acc = (acc + picked) & 1073741823;
        v[i] = picked ^ 17;
        i += 1;
    }

    let mut j: usize = 0;
    let mut check: i32 = 0;
    while j < v.len() {
        let cur = v[j];
        let step = if (cur & 1) == 0 { cur + 5 } else { cur - 3 };
        check = (check + step) & 1073741823;
        j += 1;
    }

    println!("fused={} acc={} check={}", fused, acc, check);
    fused ^ acc ^ check
}

fn main() -> i32 {
    let mut data: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < 128 {
        data.push((i * 19 - 350) % 101);
        i += 1;
    }
    let r1 = process_vec(&mut data, 11, 15);
    let r2 = process_vec(&mut data, -7, 40);
    let total = r1 ^ r2;
    println!("total={}", total);
    (total & 127) + 2
}
"#;

    let (mir_o0, mir_o2) = compile_mir_pair("licm_bce_select_check", src);
    let (expected_exit, _, _) = MirVm::execute_audited(&mir_o0, &[]).unwrap();
    let proc_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("process_vec"))
        .expect("process_vec in MIR");
    assert!(
        proc_fn
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::VecOp(MirVecOp::GetUnchecked { .. }))),
        "expected BCE GetUnchecked in process_vec, got {:?}",
        proc_fn.insts
    );
    assert!(
        proc_fn
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::Select { .. })),
        "expected branchless Select in process_vec"
    );

    verify_five_way_plus_rustc("licm_bce_select", src, expected_exit);
}

#[test]
fn test_bench_parity_4_vec_push_shrink_wrap_11plus_live_regs() {
    let src = r#"
struct Pair {
    a: i32,
    b: i32,
}

#[inline(never)]
fn leaf_grow_12_live(n: i32) -> i32 {
    let mut v: Vec<i32> = Vec::new();
    let mut r0: i32 = 101;
    let mut r1: i32 = 202;
    let mut r2: i32 = 303;
    let mut r3: i32 = 404;
    let mut r4: i32 = 505;
    let mut r5: i32 = 606;
    let mut r6: i32 = 707;
    let mut r7: i32 = 808;
    let mut r8: i32 = 909;
    let mut r9: i32 = 1010;
    let mut r10: i32 = 1111;
    let mut r11: i32 = 1212;

    let mut i: i32 = 0;
    while i < n {
        let elem = (i * 13 + r0) ^ (r5 + r11);
        v.push(elem);
        r0 = (r0 + i + 1) & 1073741823;
        r1 = r1 ^ (elem & 255);
        r2 = (r2 + (r1 & 15)) & 1073741823;
        r3 = (r3 - (i & 7)) & 1073741823;
        r4 = r4 ^ (r2 + 3);
        r5 = (r5 + (r3 & 31)) & 1073741823;
        r6 = (r6 + (r4 & 63)) & 1073741823;
        r7 = r7 ^ (r5 + i);
        r8 = (r8 + (r6 & 127)) & 1073741823;
        r9 = (r9 - (r7 & 15)) & 1073741823;
        r10 = r10 ^ (r8 + 9);
        r11 = (r11 + (r9 & 31)) & 1073741823;
        i += 1;
    }

    let mut vec_xor: i32 = 0;
    let mut j: usize = 0;
    while j < v.len() {
        vec_xor = vec_xor ^ v[j];
        j += 1;
    }

    let live_sum = (r0 + r1 + r2 + r3 + r4 + r5) ^ (r6 + r7 + r8 + r9 + r10 + r11);
    live_sum ^ vec_xor ^ (v.len() as i32)
}

#[inline(never)]
fn leaf_push_slots_grow(n: i32) -> i32 {
    let mut pv: Vec<Pair> = Vec::new();
    let mut s0: i32 = 17;
    let mut s1: i32 = 31;
    let mut s2: i32 = 47;
    let mut s3: i32 = 73;
    let mut s4: i32 = 97;
    let mut s5: i32 = 131;
    let mut s6: i32 = 167;
    let mut s7: i32 = 199;
    let mut i: i32 = 0;
    while i < n {
        pv.push(Pair { a: i + s0, b: (i * 3) ^ s7 });
        s0 = (s0 + 1) & 1073741823;
        s1 = s1 ^ (i & 31);
        s2 = (s2 + (s1 & 7)) & 1073741823;
        s3 = (s3 - (s2 & 3)) & 1073741823;
        s4 = s4 ^ (s3 + 5);
        s5 = (s5 + (s4 & 15)) & 1073741823;
        s6 = s6 ^ (s5 + 11);
        s7 = (s7 + (s6 & 7)) & 1073741823;
        i += 1;
    }
    let mut acc: i32 = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) & 1073741823;
    let mut k: usize = 0;
    while k < pv.len() {
        acc = (acc + (pv[k].a ^ pv[k].b)) & 1073741823;
        k += 1;
    }
    acc
}

fn main() -> i32 {
    let a = leaf_grow_12_live(1200);
    let b = leaf_push_slots_grow(400);
    println!("a={} b={}", a, b);
    ((a ^ b) & 127) + 3
}
"#;

    let (mir_o0, _) = compile_mir_pair("vec_push_shrink_wrap_check", src);
    let (expected_exit, _, _) = MirVm::execute_audited(&mir_o0, &[]).unwrap();
    verify_five_way_plus_rustc("vec_push_shrink_wrap", src, expected_exit);
}

#[test]
fn test_bench_parity_5_hashmap_slotfield_scale_collision() {
    let src = r#"
use std::collections::HashMap;

#[inline(never)]
fn run_hashmap_workload(count: i32) -> i32 {
    let mut map: HashMap<i32, i32> = HashMap::new();
    let mut i: i32 = 0;
    while i < count {
        let key = (i * 17 + 5) ^ ((i & 7) * 1024);
        let val = i * 3 - 11;
        map.insert(key, val);
        i += 1;
    }

    let mut u: i32 = 0;
    while u < count {
        if (u & 3) == 0 {
            let key = (u * 17 + 5) ^ ((u & 7) * 1024);
            map.insert(key, u * 11 + 7);
        }
        u += 1;
    }

    let mut hits: i32 = 0;
    let mut misses: i32 = 0;
    let mut sum: i32 = 0;
    let mut q: i32 = 0;
    while q < count {
        let key = (q * 17 + 5) ^ ((q & 7) * 1024);
        let v = map.get(&key).copied().unwrap_or(-999999);
        if v != -999999 {
            hits += 1;
            sum = (sum + v) & 1073741823;
        }
        let miss_key = key + 1;
        if !map.contains_key(&miss_key) {
            misses += 1;
        }
        q += 1;
    }

    println!("len={} hits={} misses={} sum={}", map.len(), hits, misses, sum);
    sum ^ hits ^ misses ^ (map.len() as i32)
}

fn main() -> i32 {
    let r1 = run_hashmap_workload(600);
    let r2 = run_hashmap_workload(129);
    let res = r1 ^ r2;
    println!("res={}", res);
    (res & 127) + 4
}
"#;

    let (mir_o0, mir_o2) = compile_mir_pair("hashmap_slotfield_check", src);
    let (expected_exit, _, _) = MirVm::execute_audited(&mir_o0, &[]).unwrap();
    let hm_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("run_hashmap_workload"))
        .expect("run_hashmap_workload in MIR");
    assert!(
        hm_fn
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::VecOp(MirVecOp::GetSlotField { .. }))),
        "expected GetSlotField in run_hashmap_workload"
    );
    assert!(
        hm_fn
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::VecOp(MirVecOp::SetSlotField { .. }))),
        "expected SetSlotField in run_hashmap_workload"
    );

    verify_five_way_plus_rustc("hashmap_slotfield_scale", src, expected_exit);
}
