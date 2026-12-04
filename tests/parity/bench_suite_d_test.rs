//! # Rux Phase D 8-Benchmark 6-Way Parity, Timing & Size Guard (`bench_suite_d_test`)
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across all 6 ways:
//! 1. `MirVm(O0)` (ground-truth semantics)
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Native executable built via `rux build --opt --no-cache`
//! 6. Host `rustc -O` reference executable
//!
//! Covers 8 hot workloads (`arith_fib`, `arith_mat4`, `bench_call`, `arith_sieve`,
//! `bench_vec`, `bench_iter`, `arith_div`, `bench_hashmap`), records 5-run median
//! wall-clock timing ratios (`rux_med / rustc_med`) with opt-in strict gating
//! (`RUX_D1_STRICT_SPEED=1` -> `<= 1.05x`, baseline -> `<= 4.00x`), and guards
//! release binary sizes for `samples/{showcase.rs,telemetry_engine,rpn_calc}`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use rux::core::{OptLevel, TargetTriple};
use rux::emit::JitExecutor;
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

const SAMPLE_RUNS: usize = 5;
const STRICT_RATIO_LIMIT: f64 = 1.05;
const BASELINE_RATIO_LIMIT: f64 = 4.00;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);
static TIMING_LOCK: Mutex<()> = Mutex::new(());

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

fn exe_filename(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

fn strict_speed_enabled() -> bool {
    std::env::var("RUX_D1_STRICT_SPEED")
        .ok()
        .as_deref()
        == Some("1")
}

fn compile_mir_pair(name: &str, src: &str) -> (MirModule, MirModule) {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "{name}: sema errors: {:?}", sema.diagnostics);
    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (mir_o0, mir_o2)
}

fn build_rux_native(name: &str, src_path: &Path, out_exe: &Path) -> u64 {
    let build = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--opt",
            "--no-cache",
            "--out",
            out_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("{name}: failed to invoke `rux build`: {e}"));
    assert!(
        build.status.success(),
        "{name}: `rux build --opt --no-cache` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    fs::metadata(out_exe)
        .unwrap_or_else(|e| panic!("{name}: missing built executable {}: {e}", out_exe.display()))
        .len()
}

fn build_rustc_ref(name: &str, rux_src: &str, rs_path: &Path, out_exe: &Path) {
    let ver = Command::new("rustc")
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("{name}: failed to invoke `rustc --version`: {e}"));
    assert!(ver.status.success(), "{name}: `rustc --version` failed");

    let wrapped = format!(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports)]\n{}\nfn main() {{ std::process::exit(__rux_bench_entry()); }}\n",
        rux_src.replacen("fn main() -> i32", "fn __rux_bench_entry() -> i32", 1)
    );
    fs::write(rs_path, wrapped).expect("write rustc reference source");

    let compile = Command::new("rustc")
        .args([
            "--edition=2021",
            "-O",
            rs_path.to_str().unwrap(),
            "-o",
            out_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("{name}: rustc compile err: {e}"));
    assert!(
        compile.status.success(),
        "{name}: rustc -O compile failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
}

fn run_checked_once(
    exe: &Path,
    expected_exit: i32,
    expected_stdout: &[u8],
    label: &str,
    run_idx: Option<usize>,
) -> u128 {
    let t0 = Instant::now();
    let out = Command::new(exe)
        .output()
        .unwrap_or_else(|e| panic!("{label}: exec failed ({run_idx:?}): {e}"));
    let elapsed = t0.elapsed().as_nanos();
    assert_eq!(
        out.status.code(),
        Some(expected_exit),
        "{label}: exit mismatch on run {run_idx:?} (stderr={})",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.stdout.as_slice(),
        expected_stdout,
        "{label}: stdout mismatch on run {run_idx:?}\nexpected:\n{}\ngot:\n{}",
        String::from_utf8_lossy(expected_stdout),
        String::from_utf8_lossy(&out.stdout)
    );
    elapsed
}

fn measure_pair_medians(
    name: &str,
    rux_exe: &Path,
    rc_exe: &Path,
    expected_exit: i32,
    expected_stdout: &[u8],
) -> (Vec<u128>, Vec<u128>) {
    // Serialize subprocess timing across parallel cargo test threads to avoid
    // cold-start AV scans and CPU oversubscription skewing wall-clock ratios.
    let _guard = TIMING_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let rux_label = format!("{name}[rux-native]");
    let rc_label = format!("{name}[rustc-O]");

    let _ = run_checked_once(rux_exe, expected_exit, expected_stdout, &rux_label, None);
    let _ = run_checked_once(rc_exe, expected_exit, expected_stdout, &rc_label, None);

    let mut rux_samples = Vec::with_capacity(SAMPLE_RUNS);
    let mut rustc_samples = Vec::with_capacity(SAMPLE_RUNS);
    for run in 0..SAMPLE_RUNS {
        rux_samples.push(run_checked_once(
            rux_exe,
            expected_exit,
            expected_stdout,
            &rux_label,
            Some(run),
        ));
        rustc_samples.push(run_checked_once(
            rc_exe,
            expected_exit,
            expected_stdout,
            &rc_label,
            Some(run),
        ));
    }
    (rux_samples, rustc_samples)
}

fn verify_bench_parity_and_baseline(name: &str, rux_src: &str) -> BenchReport {
    let (mir_o0, mir_o2) = compile_mir_pair(name, rux_src);

    // Way 1: MirVm(O0) ground-truth semantics.
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");

    // Way 2: MirVm(O2) semantic parity.
    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch vs O0");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch vs O0\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    // Way 3: HostJit(O2) parity.
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link err: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec err: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: HostJit stdout mismatch"
    );

    // Way 4: Arm64VerifierVm(O2) parity.
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link err: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm err: {e}"));
    assert_eq!(arm_rep.live_mmap_allocs, 0, "{name}: Arm64VerifierVm leaked heap");
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch"
    );

    // Ways 5 & 6: Native executable via `rux build --opt --no-cache` vs `rustc -O`.
    let guard = TempDirGuard::new(name);
    let rux_rs = guard.path.join(format!("{name}_rux.rs"));
    let rux_exe = guard.path.join(exe_filename(&format!("{name}_rux")));
    fs::write(&rux_rs, rux_src).expect("write rux benchmark source");
    let rux_bytes = build_rux_native(name, &rux_rs, &rux_exe);

    let rc_rs = guard.path.join(format!("{name}_ref.rs"));
    let rc_exe = guard.path.join(exe_filename(&format!("{name}_ref")));
    build_rustc_ref(name, rux_src, &rc_rs, &rc_exe);

    let (mut rux_samples, mut rustc_samples) =
        measure_pair_medians(name, &rux_exe, &rc_exe, ret_o0, out_o0.as_bytes());
    assert_eq!(rux_samples.len(), SAMPLE_RUNS, "{name}: expected {SAMPLE_RUNS} rux samples");
    assert_eq!(rustc_samples.len(), SAMPLE_RUNS, "{name}: expected {SAMPLE_RUNS} rustc samples");

    let rux_med = median_ns(&mut rux_samples);
    let rustc_med = median_ns(&mut rustc_samples);
    let ratio = (rux_med as f64) / (rustc_med.max(1) as f64);
    assert!(ratio.is_finite() && ratio > 0.0, "{name}: invalid timing ratio {ratio}");

    let strict = strict_speed_enabled();
    let max_ratio = if strict { STRICT_RATIO_LIMIT } else { BASELINE_RATIO_LIMIT };
    println!(
        "[bench_suite_d] {name}: rux_med={}us rustc_med={}us ratio={ratio:.3}x limit={max_ratio:.2}x strict={strict} rux_bytes={rux_bytes} samples={SAMPLE_RUNS}",
        rux_med / 1_000,
        rustc_med / 1_000
    );
    assert!(
        ratio <= max_ratio,
        "{name}: timing ratio {ratio:.3}x exceeded limit {max_ratio:.2}x (rux_med={}us, rustc_med={}us, strict={strict})",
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
    assert!(rep.rux_median_ns > 0 && rep.rustc_median_ns > 0 && rep.ratio > 0.0);
}

#[test]
fn test_d_bench_9_release_sample_size_guard() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let guard = TempDirGuard::new("release_sample_sizes");
    let cases = [
        ("samples/showcase.rs", "showcase", 2048u64),
        ("samples/telemetry_engine", "telemetry_engine", 4608u64),
        ("samples/rpn_calc", "rpn_calc", 8704u64),
    ];

    for (rel_input, stem, max_bytes) in cases {
        let input_path = manifest_dir.join(rel_input);
        let out_path = guard.path.join(exe_filename(stem));
        let size = build_rux_native(stem, &input_path, &out_path);
        println!(
            "[bench_suite_d] sample_size {rel_input}: {size} B (limit <= {max_bytes} B)"
        );
        assert!(
            size <= max_bytes,
            "`{rel_input}` release binary size {size} B exceeded budget {max_bytes} B"
        );
    }
}
