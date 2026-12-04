//! # Rux Phase D 8-Benchmark Parity & Baseline Timing Harness (`bench_suite_d_test`)
//!
//! Compares Rux O2 (`MirVm(O2)`, `Arm64VerifierVm(O2)`, `HostJit(O2)`, and Native Binary)
//! against host `rustc -O` for exact stdout/exit parity and records median timing ratios
//! across all 8 Phase D benchmark kernels:
//! 1. `arith_fib`
//! 2. `arith_mat4`
//! 3. `bench_call`
//! 4. `arith_sieve`
//! 5. `bench_vec`
//! 6. `bench_iter`
//! 7. `arith_div`
//! 8. `bench_hashmap`
//!
//! Note: Wave D0 asserts exact semantic parity + valid timing sample collection;
//! Wave D1 enforces the `rux_time <= rustc_O_time * 1.00` speed parity gate.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

const SAMPLE_RUNS: usize = 5;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_d_bench_{}_{}_{}",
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

struct BenchReport {
    rux_median_ns: u128,
    rustc_median_ns: u128,
    ratio: f64,
    rux_samples: usize,
    rustc_samples: usize,
}

fn median_ns(samples: &mut [u128]) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn compile_o2_mir(name: &str, src: &str) -> MirModule {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "{name}: sema errors: {:?}", sema.diagnostics);
    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let (_, _, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    MirLowerer::lower_module(&table, OptLevel::O2)
}

fn time_executable(exe: &PathBuf, expected_exit: i32, expected_stdout: &[u8], name: &str) -> Vec<u128> {
    let mut times = Vec::with_capacity(SAMPLE_RUNS);
    for run in 0..SAMPLE_RUNS {
        let t0 = Instant::now();
        let out = Command::new(exe)
            .output()
            .unwrap_or_else(|e| panic!("{name}: run #{run} failed: {e}"));
        let elapsed = t0.elapsed().as_nanos();
        assert_eq!(out.status.code(), Some(expected_exit), "{name}: exit mismatch on run #{run}");
        assert_eq!(
            out.stdout.as_slice(),
            expected_stdout,
            "{name}: stdout mismatch on run #{run}"
        );
        times.push(elapsed);
    }
    times
}

fn verify_bench_parity_and_baseline(name: &str, rux_src: &str) -> BenchReport {
    let mir_o2 = compile_o2_mir(name, rux_src);

    let (ret_mir, out_mir, audit_mir) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_mir.live_allocs, 0, "{name}: MirVm(O2) leaked heap");

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link err: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec err: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_mir, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        out_mir.as_bytes(),
        "{name}: HostJit stdout mismatch"
    );

    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link err: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm err: {e}"));
    assert_eq!(arm_rep.live_mmap_allocs, 0, "{name}: Arm64VerifierVm leaked heap");
    assert_eq!(arm_rep.exit_code, ret_mir, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_mir.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch"
    );

    let guard = TempDirGuard::new(name);
    let mut rux_samples = Vec::new();
    let mut rustc_samples = Vec::new();

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link err: {e}"));
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit err: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE err: {e}"));
        rux_samples = time_executable(&pe_path, ret_mir, out_mir.as_bytes(), name);
    }

    if let Ok(ver) = Command::new("rustc").arg("--version").output() {
        if ver.status.success() {
            let wrapped = format!(
                "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports)]\n{}\nfn main() {{ std::process::exit(__rux_bench_entry()); }}\n",
                rux_src.replacen("fn main() -> i32", "fn __rux_bench_entry() -> i32", 1)
            );
            let rs_path = guard.path.join(format!("{name}_ref.rs"));
            let rc_exe = guard
                .path
                .join(if cfg!(windows) { format!("{name}_ref.exe") } else { format!("{name}_ref") });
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
                .unwrap_or_else(|e| panic!("{name}: rustc compile err: {e}"));
            assert!(
                compile.status.success(),
                "{name}: rustc -O compile failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
            rustc_samples = time_executable(&rc_exe, ret_mir, out_mir.as_bytes(), name);
        }
    }

    assert_eq!(rux_samples.len(), SAMPLE_RUNS, "{name}: expected {SAMPLE_RUNS} rux samples");
    assert_eq!(rustc_samples.len(), SAMPLE_RUNS, "{name}: expected {SAMPLE_RUNS} rustc samples");

    let rux_med = median_ns(&mut rux_samples);
    let rustc_med = median_ns(&mut rustc_samples);
    let ratio = (rux_med as f64) / (rustc_med.max(1) as f64);
    assert!(ratio.is_finite() && ratio > 0.0, "{name}: invalid timing ratio {ratio}");

    println!(
        "[bench_suite_d] {name}: rux_med={}us rustc_med={}us ratio={ratio:.2}x samples={SAMPLE_RUNS}",
        rux_med / 1_000,
        rustc_med / 1_000
    );

    BenchReport {
        rux_median_ns: rux_med,
        rustc_median_ns: rustc_med,
        ratio,
        rux_samples: rux_samples.len(),
        rustc_samples: rustc_samples.len(),
    }
}

#[test]
fn test_d_bench_1_arith_fib() {
    let src = r#"
#[inline(never)]
fn fib_iter(n: i32) -> i32 {
    let mut a: i32 = 0;
    let mut b: i32 = 1;
    let mut i: i32 = 0;
    while i < n {
        let next = (a + b) & 1073741823;
        a = b;
        b = next;
        i += 1;
    }
    a
}

#[inline(never)]
fn fib_rec(n: i32) -> i32 {
    if n <= 1 { n } else { (fib_rec(n - 1) + fib_rec(n - 2)) & 1073741823 }
}

fn main() -> i32 {
    let mut acc: i32 = 0;
    let mut k: i32 = 0;
    while k < 2000 {
        acc = (acc + fib_iter(30 + (k & 7))) & 1073741823;
        k += 1;
    }
    let r = fib_rec(16);
    println!("arith_fib={} rec={}", acc, r);
    ((acc ^ r) & 63) + 1
}
"#;
    let rep = verify_bench_parity_and_baseline("arith_fib", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
    assert!(rep.rux_median_ns > 0 && rep.rustc_median_ns > 0 && rep.ratio > 0.0);
}

#[test]
fn test_d_bench_2_arith_mat4() {
    let src = r#"
#[inline(never)]
fn mat4_bench(rounds: i32) -> i32 {
    let mut a: Vec<i32> = Vec::new();
    let mut b: Vec<i32> = Vec::new();
    let mut c: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < 16 {
        a.push((i * 7 + 3) % 29);
        b.push((i * 11 + 5) % 31);
        c.push(0);
        i += 1;
    }
    let mut acc: i32 = 0;
    let mut iter: i32 = 0;
    while iter < rounds {
        let mut r: usize = 0;
        while r < 4 {
            let mut col: usize = 0;
            while col < 4 {
                let mut sum: i32 = 0;
                let mut k: usize = 0;
                while k < 4 {
                    sum = (sum + (a[r * 4 + k] + (iter & 7)) * b[k * 4 + col]) & 1073741823;
                    k += 1;
                }
                c[r * 4 + col] = sum;
                col += 1;
            }
            r += 1;
        }
        acc = (acc + (c[0] ^ c[5] ^ c[10] ^ c[15])) & 1073741823;
        iter += 1;
    }
    acc ^ (a.len() as i32) ^ (b.len() as i32) ^ (c.len() as i32)
}

fn main() -> i32 {
    let acc = mat4_bench(250);
    println!("arith_mat4={}", acc);
    (acc & 63) + 2
}
"#;
    let rep = verify_bench_parity_and_baseline("arith_mat4", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_3_bench_call() {
    let src = r#"
fn mix_leaf(a: i32, b: i32, c: i32, d: i32) -> i32 {
    ((a ^ b) + (c * 3 - d)) & 1073741823
}

#[inline(never)]
fn call_kernel(n: i32) -> i32 {
    let mut x: i32 = 17;
    let mut y: i32 = 31;
    let mut i: i32 = 0;
    while i < n {
        let t = mix_leaf(x, y, i, i ^ 0x5A);
        x = (y + (t & 255)) & 1073741823;
        y = (t ^ (x >> 2)) & 1073741823;
        i += 1;
    }
    x ^ y
}

fn main() -> i32 {
    let res = call_kernel(25000);
    println!("bench_call={}", res);
    (res & 63) + 3
}
"#;
    let rep = verify_bench_parity_and_baseline("bench_call", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_4_arith_sieve() {
    let src = r#"
#[inline(never)]
fn run_sieve(limit: usize) -> i32 {
    let mut flags: Vec<i32> = Vec::new();
    let mut i: usize = 0;
    while i <= limit {
        flags.push(1);
        i += 1;
    }
    flags[0] = 0;
    flags[1] = 0;
    let mut p: usize = 2;
    while p * p <= limit {
        if flags[p] != 0 {
            let mut m = p * p;
            while m <= limit {
                flags[m] = 0;
                m += p;
            }
        }
        p += 1;
    }
    let mut count: i32 = 0;
    let mut sum: i32 = 0;
    let mut k: usize = 2;
    while k <= limit {
        if flags[k] != 0 {
            count += 1;
            sum = (sum + (k as i32)) & 1073741823;
        }
        k += 1;
    }
    println!("sieve_count={} sum={}", count, sum);
    sum ^ count
}

fn main() -> i32 {
    let res = run_sieve(8000);
    println!("arith_sieve={}", res);
    (res & 63) + 4
}
"#;
    let rep = verify_bench_parity_and_baseline("arith_sieve", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_5_bench_vec() {
    let src = r#"
#[inline(never)]
fn vec_kernel(n: i32) -> i32 {
    let mut v: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < n {
        v.push((i * 13 + 7) % 1009);
        i += 1;
    }
    let mut pass: i32 = 0;
    let mut acc: i32 = 0;
    while pass < 16 {
        let mut idx: usize = 0;
        while idx < v.len() {
            let cur = v[idx];
            let next = if (cur & 1) == 0 { cur * 3 + 5 } else { cur - 7 };
            v[idx] = next & 65535;
            acc = (acc + next) & 1073741823;
            idx += 1;
        }
        pass += 1;
    }
    acc ^ (v.len() as i32)
}

fn main() -> i32 {
    let res = vec_kernel(1024);
    println!("bench_vec={}", res);
    (res & 63) + 5
}
"#;
    let rep = verify_bench_parity_and_baseline("bench_vec", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_6_bench_iter() {
    let src = r#"
#[inline(never)]
fn iter_kernel(v: &Vec<i32>, rounds: i32) -> i32 {
    let mut total: i32 = 0;
    let mut r: i32 = 0;
    while r < rounds {
        let s: i32 = v
            .iter()
            .copied()
            .map(|x| x * 3 + 1)
            .filter(|&x| (x & 3) != 0)
            .sum();
        total = (total + s) & 1073741823;
        r += 1;
    }
    total
}

fn main() -> i32 {
    let mut v: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < 512 {
        v.push((i * 19 - 250) % 97);
        i += 1;
    }
    let res = iter_kernel(&v, 24);
    println!("bench_iter={}", res);
    (res & 63) + 6
}
"#;
    let rep = verify_bench_parity_and_baseline("bench_iter", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_7_arith_div() {
    let src = r#"
#[inline(never)]
fn div_kernel(n: i32) -> i32 {
    let mut acc: i32 = 0;
    let mut i: i32 = -n;
    while i < n {
        let x = i * 37 + 11;
        let q7 = x / 7;
        let r13 = x % 13;
        let qn7 = x / -7;
        let r16 = x % 16;
        acc = (acc ^ (q7 + r13 + qn7 + r16)) & 1073741823;
        i += 1;
    }
    acc
}

fn main() -> i32 {
    let res = div_kernel(10000);
    println!("arith_div={}", res);
    (res & 63) + 7
}
"#;
    let rep = verify_bench_parity_and_baseline("arith_div", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}

#[test]
fn test_d_bench_8_bench_hashmap() {
    let src = r#"
use std::collections::HashMap;

#[inline(never)]
fn hm_kernel(count: i32) -> i32 {
    let mut map: HashMap<i32, i32> = HashMap::new();
    let mut i: i32 = 0;
    while i < count {
        let key = (i * 17 + 5) ^ ((i & 7) * 1024);
        map.insert(key, i * 3 - 11);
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
    let mut sum: i32 = 0;
    let mut q: i32 = 0;
    while q < count {
        let key = (q * 17 + 5) ^ ((q & 7) * 1024);
        let v = map.get(&key).copied().unwrap_or(-999999);
        if v != -999999 {
            hits += 1;
            sum = (sum + v) & 1073741823;
        }
        q += 1;
    }
    println!("hm_len={} hits={} sum={}", map.len(), hits, sum);
    sum ^ hits ^ (map.len() as i32)
}

fn main() -> i32 {
    let res = hm_kernel(800);
    println!("bench_hashmap={}", res);
    (res & 63) + 8
}
"#;
    let rep = verify_bench_parity_and_baseline("bench_hashmap", src);
    assert_eq!(rep.rux_samples, SAMPLE_RUNS);
    assert_eq!(rep.rustc_samples, SAMPLE_RUNS);
}
