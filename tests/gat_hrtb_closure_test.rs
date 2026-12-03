//! # Rux Wave B2 End-to-End GAT, HRTB, Closure, Tuple & Bare Fn-Ptr Parity Suite
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (in `%TEMP%`, auto-cleaned)
//! 6. Host `rustc -O` reference binary
//!
//! Also checks source-level negative diagnostics (`E0107`, `E0277`, `E0312`,
//! `E0499`, `E0502`, `E0382`, `E0596`, `E0308`) and zero regression of
//! `Vec::iter().copied().filter().map().sum()` single-loop fusion.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer, SemaReport};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_b2_parity_{}_{}_{}",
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

fn compile_checked(name: &str, src: &str) -> (AstTable, MirModule, MirModule) {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: expected clean sema, got diagnostics: {:?}",
        sema.diagnostics
    );
    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (table, mir_o0, mir_o2)
}

fn analyze_source(name: &str, src: &str) -> SemaReport {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    SemaAnalyzer::analyze(&table)
}

fn assert_diag(name: &str, src: &str, expected_code: &str) {
    let rep = analyze_source(name, src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == expected_code),
        "{name}: expected diagnostic {expected_code}, got {:?}",
        rep.diagnostics
    );
}

fn adapt_for_rustc(src: &str) -> String {
    let mut out = String::from(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports)]\n",
    );
    out.push_str(src);
    if out.contains("fn main() -> i32") {
        out = out.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1);
        out.push_str("\nfn main() { std::process::exit(__rux_entry()); }\n");
    }
    out
}

fn verify_six_way_parity(name: &str, src: &str, expected_exit: i32) -> (AstTable, MirModule) {
    let (table, mir_o0, mir_o2) = compile_checked(name, src);

    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(
        ret_o2, ret_o0,
        "{name}: MirVm(O2) exit mismatch\nO0 stdout:\n{out_o0}\nO2 stdout:\n{out_o2}"
    );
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

    let guard = TempDirGuard::new(name);
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin =
            emit_binary(&pe_img, 0, 0).unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));
        let pe_out = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
        assert_eq!(
            pe_out.status.code(),
            Some(ret_o0),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_out.stderr)
        );
        assert_eq!(
            pe_out.stdout.as_slice(),
            out_o0.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{out_o0}\nPE:\n{}",
            String::from_utf8_lossy(&pe_out.stdout)
        );
    }

    let rs_path = guard.path.join("ref.rs");
    let rc_exe = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });
    fs::write(&rs_path, adapt_for_rustc(src)).expect("write ref.rs");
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
    let rc_out = Command::new(&rc_exe)
        .output()
        .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
    assert_eq!(
        rc_out.status.code(),
        Some(ret_o0),
        "{name}: rustc -O exit mismatch (rustc={:?}, rux={})",
        rc_out.status.code(),
        ret_o0
    );
    assert_eq!(
        rc_out.stdout.as_slice(),
        out_o0.as_bytes(),
        "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
        String::from_utf8_lossy(&rc_out.stdout)
    );

    (table, mir_o2)
}

#[test]
fn test_1_gat_projections_where_bounds_and_negative_diagnostics() {
    let src = r#"
trait LendingIter {
    type Item<'a> where Self: 'a;
    fn base_val(&self) -> i32;
}

trait ContainerGat {
    type Slot<'a, U> where Self: 'a;
    fn kind_id(&self) -> i32;
}

struct Bag {
    v: i32,
}

impl LendingIter for Bag {
    type Item<'a> = &'a i32 where Self: 'a;
    fn base_val(&self) -> i32 {
        self.v
    }
}

impl ContainerGat for Bag {
    type Slot<'a, U> = Vec<U> where Self: 'a;
    fn kind_id(&self) -> i32 {
        self.v + 7
    }
}

fn read_lending_item<T: LendingIter + 'static>(src: &T, item: <T as LendingIter>::Item<'static>) -> i32
where
    T: LendingIter,
{
    src.base_val() + 10
}

fn count_slot(c: &Bag, xs: <Bag as ContainerGat>::Slot<'static, i32>) -> i32 {
    c.kind_id() + (xs.len() as i32)
}

fn pass_gat<T: ContainerGat + 'static>(c: &T, _xs: <T as ContainerGat>::Slot<'static, i32>) -> i32 {
    c.kind_id()
}

fn main() -> i32 {
    let b = Bag { v: 15 };
    let r = read_lending_item(&b, &42);
    let v = vec![10, 20, 30];
    let c = count_slot(&b, v);
    let p = pass_gat(&b, vec![1, 2]);
    println!("gat={} {} {}", r, c, p);
    (r + c + p) % 100
}
"#;
    verify_six_way_parity("gat_positive", src, 72);

    // Negative GAT cases: E0107 (missing GAT args) & E0277 (impl adds `where Self: 'static` on borrowed holder).
    let neg_e0107_missing = r#"
trait Wrap {
    type Out<'a, U> where Self: 'a;
}
struct Boxed {}
impl Wrap for Boxed {
    type Out<'a, U> = Vec<U> where Self: 'a;
}
fn bad_missing(x: <Boxed as Wrap>::Out<'static>) -> usize {
    x.len()
}
fn main() -> i32 { 0 }
"#;
    assert_diag("gat_neg_e0107_missing", neg_e0107_missing, "E0107");

    let neg_e0107_extra = r#"
trait PlainAssoc {
    type Out;
}
struct PlainBox {}
impl PlainAssoc for PlainBox {
    type Out = i32;
}
fn bad_extra(x: <PlainBox as PlainAssoc>::Out<i32>) -> i32 {
    x
}
fn main() -> i32 { 0 }
"#;
    assert_diag("gat_neg_e0107_extra", neg_e0107_extra, "E0107");

    let neg_e0277_strict = r#"
trait StrictLend {
    type Item<'a> where Self: 'a;
}
struct BorrowedView {
    r: &i32,
}
impl StrictLend for BorrowedView {
    type Item<'a> = i32 where Self: 'static;
}
fn main() -> i32 { 0 }
"#;
    assert_diag("gat_neg_e0277_strict", neg_e0277_strict, "E0277");
}

#[test]
fn test_2_hrtb_generic_calls_and_negative_diagnostics() {
    let src = r#"
trait RefMapper<'a> {
    fn map_ref(&self, x: &'a i32) -> i32;
}

struct ScaleMapper {
    k: i32,
}

impl<'a> RefMapper<'a> for ScaleMapper {
    fn map_ref(&self, x: &'a i32) -> i32 {
        (*x) * self.k
    }
}

fn run_trait_hrtb<M>(m: &M, v: &i32) -> i32
where
    for<'a> M: RefMapper<'a>,
{
    m.map_ref(v)
}

fn run_fn_hrtb<F: for<'a> Fn(&'a i32) -> i32>(f: F, v: &i32) -> i32 {
    f(v)
}

fn main() -> i32 {
    let mapper = ScaleMapper { k: 3 };
    let val: i32 = 11;
    let a = run_trait_hrtb(&mapper, &val);
    let b = run_fn_hrtb(|p| *p + 9, &val);
    println!("hrtb={} {}", a, b);
    a + b
}
"#;
    verify_six_way_parity("hrtb_positive", src, 53);

    // Negative HRTB E0312: lifetime escaping `for<'a>` scope.
    let neg_e0312 = r#"
fn bad_escape<F>(f: F) -> &'static i32
where
    for<'a> F: Fn(&'a i32) -> &'a i32,
{
    let local: i32 = 5;
    f(&local)
}
fn main() -> i32 { 0 }
"#;
    assert_diag("hrtb_neg_e0312", neg_e0312, "E0312");

    // Negative HRTB E0277: `'static`-only impl passed to `for<'a>` bound.
    let neg_e0277 = r#"
trait RefHandler<'a> {
    fn handle(&self, x: &'a i32) -> i32;
}
struct StaticOnly {}
impl RefHandler<'static> for StaticOnly
where
    Self: 'static,
{
    fn handle(&self, x: &'static i32) -> i32 {
        *x
    }
}
fn accept_hrtb<H>(h: &H, v: &i32) -> i32
where
    for<'a> H: RefHandler<'a>,
{
    h.handle(v)
}
fn main() -> i32 {
    let s = StaticOnly {};
    let v: i32 = 7;
    accept_hrtb(&s, &v)
}
"#;
    assert_diag("hrtb_neg_e0277", neg_e0277, "E0277");
}

#[test]
fn test_3_real_closures_capture_modes_hof_and_borrow_conflicts() {
    let src = r#"
struct Vec2 {
    x: i32,
    y: i32,
}

fn apply_mut<F: FnMut(i32) -> i32>(mut f: F, init: i32) -> i32 {
    let first = f(init);
    f(first)
}

fn apply_once<F: FnOnce() -> i32>(f: F) -> i32 {
    f()
}

fn consume_vec(v: Vec<i32>) -> i32 {
    let mut sum: i32 = 0;
    for x in v {
        sum += x;
    }
    sum
}

fn main() -> i32 {
    let base: i32 = 5;
    let scale: f64 = 1.5;
    let pt = Vec2 { x: 2, y: 4 };
    let label = String::from("ok");
    let tag = (3, 2.0);
    let read_fn = |d: i32| -> i32 {
        let f_part = ((scale * tag.1) as i32);
        base + pt.x + pt.y + (label.len() as i32) + f_part + d
    };
    let r_fn = read_fn(1) + read_fn(2);

    let mut acc: i32 = 10;
    let mut log_vec: Vec<i32> = Vec::new();
    let hof_res = apply_mut(
        |step: i32| -> i32 {
            acc += step;
            log_vec.push(acc);
            acc
        },
        3,
    );

    let mut owned_s = String::from("zero");
    owned_s.push_str("g");
    let owned_v = vec![4, 5, 6];
    let r_once = apply_once(move || -> i32 {
        (owned_s.len() as i32) + consume_vec(owned_v)
    });

    println!("clo={} {} {} {}", r_fn, acc, hof_res, r_once);
    (r_fn + acc + hof_res + r_once + (log_vec.len() as i32)) % 100
}
"#;
    verify_six_way_parity("closures_multi_type", src, 9);

    // Negative E0499: second mutable borrow while FnMut closure holds ByMutRef loan.
    let neg_e0499 = r#"
fn main() {
    let mut x: i32 = 10;
    let mut c = || {
        x += 1;
    };
    let r2 = &mut x;
    *r2 += 2;
    c();
}
"#;
    assert_diag("closure_neg_e0499", neg_e0499, "E0499");

    // Negative E0502: shared borrow while FnMut closure holds ByMutRef loan.
    let neg_e0502 = r#"
fn main() {
    let mut x: i32 = 10;
    let mut c = || {
        x += 1;
    };
    let r = &x;
    println!("{}", *r);
    c();
}
"#;
    assert_diag("closure_neg_e0502", neg_e0502, "E0502");

    // Negative E0382: using non-Copy String after move closure, and calling FnOnce twice.
    let neg_e0382 = r#"
fn consume(s: String) -> usize { s.len() }
fn main() {
    let s = String::from("abc");
    let c = move || -> usize { consume(s) };
    let _a = c();
    let _b = c();
}
"#;
    assert_diag("closure_neg_e0382", neg_e0382, "E0382");

    // Negative E0596: calling FnMut closure through immutable `let`.
    let neg_e0596 = r#"
fn main() {
    let mut x: i32 = 1;
    let c = || {
        x += 1;
    };
    c();
}
"#;
    assert_diag("closure_neg_e0596", neg_e0596, "E0596");
}

#[test]
fn test_4_general_tuples_destructuring_bare_fn_ptrs_and_iter_fuse() {
    let src = r#"
fn add_i32(a: i32, b: i32) -> i32 {
    a + b
}

fn sub_i32(a: i32, b: i32) -> i32 {
    a - b
}

fn mix_fp_i64(a: i32, b: f64, c: i64, d: f64, e: i32) -> f64 {
    (a as f64) + b * 2.0 + (c as f64) - d + (e as f64)
}

fn apply_fp(cb: fn(i32, i32) -> i32, x: i32, y: i32) -> i32 {
    cb(x, y)
}

fn iter_pipeline(n: i32) -> i32 {
    let mut xs: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < n {
        xs.push((i * 5 + 1) % 23 - 5);
        i += 1;
    }
    xs.iter()
        .copied()
        .filter(|&x| x > 0)
        .map(|x| x * 2 + 1)
        .sum()
}

fn main() -> i32 {
    let single = (11,);
    let pair: (i32, f64) = (7, 2.5);
    let triple: (i32, &str, bool) = (10, "rux", true);
    let quad: (i32, i64, f64, String) = (4, 100, 1.5, String::from("b2"));

    let (mut tx, ts, tflag) = triple;
    let (qa, qb, qc, qs) = quad;
    if tflag {
        tx += single.0 + pair.0 + qa + (qs.len() as i32);
    }

    let op_named: fn(i32, i32) -> i32 = add_i32;
    let op_zero_cap: fn(i32, i32) -> i32 = |a, b| a * b + 1;
    let r1 = op_named(tx, 5);
    let r2 = apply_fp(op_zero_cap, 3, 4);

    let ops = (add_i32, sub_i32);
    let mut loop_sum: i32 = 0;
    let mut k: i32 = 0;
    while k < 4 {
        loop_sum += (ops.0)(k, 2) + (ops.1)(k + 5, 1);
        k += 1;
    }

    let fp_mix: fn(i32, f64, i64, f64, i32) -> f64 = mix_fp_i64;
    let mixed = fp_mix(2, pair.1, qb, qc, 3);
    let mixed_scaled = (mixed * 10.0) as i32;

    let fused = iter_pipeline(12);
    println!("tup={} {} {} {} {} {}", ts, r1, r2, loop_sum, mixed_scaled, fused);
    (r1 + r2 + loop_sum + mixed_scaled + fused) % 100
}
"#;
    let (_table, mir_o2) = verify_six_way_parity("tuple_fnptr_iter_fuse", src, 7);

    // Negative E0308: capturing closure cannot coerce to bare `fn(...)`.
    let neg_e0308 = r#"
fn main() -> i32 {
    let captured: i32 = 9;
    let f: fn(i32) -> i32 = |x| x + captured;
    f(1)
}
"#;
    assert_diag("fnptr_neg_e0308_capture", neg_e0308, "E0308");

    // Verify `Vec::iter().copied().filter().map().sum()` single-loop fusion stays intact.
    let iter_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("iter_pipeline"))
        .expect("iter_pipeline in MIR");
    assert!(
        !iter_fn.callees.iter().any(|c| c.contains("closure")),
        "iter_fuse regression: unexpected closure callee in {:?}",
        iter_fn.callees
    );
    assert!(
        !iter_fn.insts.iter().any(|inst| matches!(
            inst,
            MirInst::Call { callee_idx, .. }
                if iter_fn
                    .callees
                    .get(*callee_idx as usize)
                    .is_some_and(|c| c.contains("closure"))
        )),
        "iter_fuse regression: unexpected closure Call in MIR"
    );
}
