//! # Rux Wave B1 End-to-End Trait Solver, Projection, Coherence & Operator Parity Suite
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (cleaned up from `%TEMP%`)
//! 6. Host `rustc -O` reference binary
//!
//! Also verifies end-to-end negative diagnostics from Rux source (`E0046`, `E0117`,
//! `E0119`, `E0184`, `E0210`, `E0275`, `E0277`) and `bench_iter`-style 0-regression fusion.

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
            "rux_b1_trait_parity_{}_{}_{}",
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

fn adapt_rux_traits_for_rustc(src: &str) -> String {
    let mut out = String::from(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports)]\n\
         use std::ops::{Add, Sub};\n\
         use std::cmp::Ordering;\n",
    );
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;
    let mut in_partial_ord_impl = false;
    let mut brace_depth = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("#[lang =") {
            i += 1;
            if i < lines.len() && lines[i].trim().starts_with("trait ") {
                let mut d = 0usize;
                while i < lines.len() {
                    for ch in lines[i].chars() {
                        if ch == '{' {
                            d += 1;
                        } else if ch == '}' {
                            d = d.saturating_sub(1);
                        }
                    }
                    i += 1;
                    if d == 0 {
                        break;
                    }
                }
            }
            continue;
        }
        if trimmed.starts_with("impl PartialOrd for ") {
            in_partial_ord_impl = true;
            brace_depth = 0;
        }
        if in_partial_ord_impl {
            for ch in lines[i].chars() {
                if ch == '{' {
                    brace_depth += 1;
                } else if ch == '}' {
                    brace_depth = brace_depth.saturating_sub(1);
                }
            }
            let replaced = lines[i].replace(
                "fn lt(&self, other: &Self) -> bool",
                "fn partial_cmp(&self, other: &Self) -> Option<Ordering>",
            );
            if replaced != lines[i] {
                out.push_str(&replaced);
                out.push('\n');
                out.push_str("        if self.x != other.x { return Some(self.x.cmp(&other.x)); }\n");
                out.push_str("        Some(self.y.cmp(&other.y))\n");
                // Skip body lines until matching closing brace of `fn lt`
                let mut fn_d = 1usize;
                i += 1;
                while i < lines.len() && fn_d > 0 {
                    for ch in lines[i].chars() {
                        if ch == '{' {
                            fn_d += 1;
                        } else if ch == '}' {
                            fn_d = fn_d.saturating_sub(1);
                        }
                    }
                    if fn_d == 0 {
                        out.push_str(lines[i]);
                        out.push('\n');
                    }
                    i += 1;
                }
                if brace_depth == 0 {
                    in_partial_ord_impl = false;
                }
                continue;
            }
            if brace_depth == 0 {
                in_partial_ord_impl = false;
            }
        }
        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    if out.contains("fn main() -> i32") {
        out = out.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1);
        out.push_str("fn main() { std::process::exit(__rux_entry()); }\n");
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
    assert_eq!(arm_rep.live_mmap_allocs, 0, "{name}: Arm64VerifierVm leaked heap");
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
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
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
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

    let ver = Command::new("rustc")
        .arg("--version")
        .output()
        .expect("rustc must be available for 6-way parity");
    assert!(ver.status.success(), "rustc --version failed");

    let rs_path = guard.path.join("ref.rs");
    let rc_exe = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });
    fs::write(&rs_path, adapt_rux_traits_for_rustc(src)).expect("write ref.rs");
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
fn test_trait_parity_1_required_default_override_and_assoc_projections() {
    let src = r#"
trait Measurable {
    type Item;
    fn raw(&self) -> Self::Item;
    fn to_i32(&self) -> i32;
    fn score(&self) -> i32 {
        self.to_i32() * 2 + 1
    }
}

struct Meter {
    val: i32,
}

impl Measurable for Meter {
    type Item = i32;
    fn raw(&self) -> Self::Item {
        self.val
    }
    fn to_i32(&self) -> i32 {
        self.val
    }
}

struct Scaled {
    val: i64,
}

impl Measurable for Scaled {
    type Item = i64;
    fn raw(&self) -> Self::Item {
        self.val * 10
    }
    fn to_i32(&self) -> i32 {
        self.raw() as i32
    }
    fn score(&self) -> i32 {
        self.to_i32() + 7
    }
}

fn read_proj_generic<T: Measurable>(x: &T) -> T::Item {
    x.raw()
}

fn accept_meter_item(v: <Meter as Measurable>::Item) -> i32 {
    v + 3
}

fn main() -> i32 {
    let m = Meter { val: 14 };
    let s = Scaled { val: 3 };
    let m_raw: <Meter as Measurable>::Item = read_proj_generic(&m);
    let s_raw: <Scaled as Measurable>::Item = read_proj_generic(&s);
    let m_score = m.score();
    let s_score = s.score();
    let adjusted = accept_meter_item(m_raw);
    println!("m={} s={} ms={} ss={} adj={}", m_raw, s_raw, m_score, s_score, adjusted);
    (m_score + s_score + adjusted) & 63
}
"#;
    verify_six_way_parity("trait_req_default_override_proj", src, (29 + 37 + 17) & 63);
}

#[test]
fn test_trait_parity_2_generic_inline_where_and_supertrait_entailment() {
    let src = r#"
trait BaseId {
    fn base_id(&self) -> i32;
}

trait Weighted: BaseId {
    fn weight(&self) -> i32;
    fn weighted_total(&self) -> i32 {
        self.base_id() * self.weight()
    }
}

struct Node {
    id: i32,
    w: i32,
}

impl BaseId for Node {
    fn base_id(&self) -> i32 {
        self.id + 2
    }
}

impl Weighted for Node {
    fn weight(&self) -> i32 {
        self.w + 1
    }
}

fn eval_inline<T: Weighted>(n: &T) -> i32 {
    n.base_id() + n.weighted_total()
}

fn eval_where<T>(n: &T, bias: i32) -> i32
where
    T: Weighted,
{
    n.weight() * 3 + n.base_id() + bias
}

fn main() -> i32 {
    let n1 = Node { id: 5, w: 4 };
    let n2 = Node { id: 8, w: 2 };
    let a = eval_inline(&n1);
    let b = eval_where(&n2, 6);
    println!("a={} b={}", a, b);
    (a + b) & 127
}
"#;
    // n1: base_id=7, weight=5, weighted_total=35 => a = 42
    // n2: base_id=10, weight=3 => b = 9 + 10 + 6 = 25
    verify_six_way_parity("trait_generic_where_supertrait", src, (42 + 25) & 127);
}

#[test]
fn test_trait_parity_3_lang_operator_overloading_and_clone() {
    let src = r#"
#[lang = "add"]
trait Add {
    type Output;
    fn add(self, rhs: Self) -> Self::Output;
}

#[lang = "sub"]
trait Sub {
    type Output;
    fn sub(self, rhs: Self) -> Self::Output;
}

#[lang = "eq"]
trait PartialEq {
    fn eq(&self, other: &Self) -> bool;
}

#[lang = "partial_ord"]
trait PartialOrd {
    fn lt(&self, other: &Self) -> bool;
    fn le(&self, other: &Self) -> bool {
        self.lt(other) || !other.lt(self)
    }
    fn gt(&self, other: &Self) -> bool {
        other.lt(self)
    }
    fn ge(&self, other: &Self) -> bool {
        !self.lt(other)
    }
}

#[lang = "clone"]
trait Clone {
    fn clone(&self) -> Self;
}

struct Vec2 {
    x: i32,
    y: i32,
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, rhs: Self) -> Vec2 {
        Vec2 { x: self.x + rhs.x, y: self.y + rhs.y }
    }
}

impl Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, rhs: Self) -> Vec2 {
        Vec2 { x: self.x - rhs.x, y: self.y - rhs.y }
    }
}

impl PartialEq for Vec2 {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.y == other.y
    }
}

impl PartialOrd for Vec2 {
    fn lt(&self, other: &Self) -> bool {
        if self.x != other.x {
            return self.x < other.x;
        }
        self.y < other.y
    }
}

impl Clone for Vec2 {
    fn clone(&self) -> Self {
        Vec2 { x: self.x, y: self.y }
    }
}

fn main() -> i32 {
    let a = Vec2 { x: 10, y: 25 };
    let b = Vec2 { x: 4, y: 7 };
    let a_copy = a.clone();
    let sum = a + b.clone();
    let diff = a_copy.clone() - b.clone();
    let eq_same = a_copy == Vec2 { x: 10, y: 25 };
    let ne_diff = sum != diff;
    let is_lt = b < a_copy;
    let is_le = a_copy <= a_copy;
    let is_gt = sum > diff;
    let is_ge = diff >= b;
    let flags = (if eq_same { 1 } else { 0 })
        + (if ne_diff { 2 } else { 0 })
        + (if is_lt { 4 } else { 0 })
        + (if is_le { 8 } else { 0 })
        + (if is_gt { 16 } else { 0 })
        + (if is_ge { 32 } else { 0 });
    println!(
        "sum=({},{}) diff=({},{}) flags={}",
        sum.x, sum.y, diff.x, diff.y, flags
    );
    (sum.x + sum.y + diff.x + diff.y + flags) & 127
}
"#;
    // sum=(14,32), diff=(6,18), flags=1+2+4+8+16+32=63 => (14+32+6+18+63)=133 => 133 & 127 = 5
    verify_six_way_parity("trait_lang_ops_clone", src, (14 + 32 + 6 + 18 + 63) & 127);
}

#[test]
fn test_trait_parity_4_impl_trait_return_position() {
    let src = r#"
trait Accumulator {
    fn step(&self, delta: i32) -> i32;
    fn double_step(&self, delta: i32) -> i32 {
        self.step(delta) + self.step(delta)
    }
}

struct LinearAcc {
    base: i32,
    scale: i32,
}

impl Accumulator for LinearAcc {
    fn step(&self, delta: i32) -> i32 {
        self.base + delta * self.scale
    }
}

fn make_acc(seed: i32, flag: bool) -> impl Accumulator {
    if flag {
        return LinearAcc { base: seed + 1, scale: 3 };
    }
    LinearAcc { base: seed, scale: 2 }
}

fn main() -> i32 {
    let a = make_acc(5, true);
    let b = make_acc(5, false);
    let r1 = a.step(4);
    let r2 = a.double_step(2);
    let r3 = b.double_step(3);
    println!("r1={} r2={} r3={}", r1, r2, r3);
    (r1 + r2 + r3) & 127
}
"#;
    // a=(6,3): r1=6+12=18, r2=(6+6)*2=24; b=(5,2): r3=(5+6)*2=22 => 18+24+22=64
    verify_six_way_parity("trait_impl_trait_rpit", src, 64);
}

#[test]
fn test_trait_parity_5_bench_iter_zero_regression() {
    let src = r#"
#[inline(never)]
fn iter_pipeline(n: i32) -> i32 {
    let mut xs: Vec<i32> = Vec::new();
    let mut i: i32 = 0;
    while i < n {
        xs.push((i * 7 + 3) % 97 - 20);
        i += 1;
    }
    xs.iter()
        .copied()
        .filter(|&x| x > 0)
        .map(|x| x * 3 + 1)
        .sum()
}

fn main() -> i32 {
    let total: i32 = iter_pipeline(200);
    println!("iter_total={}", total);
    (total % 101) + 7
}
"#;
    let (table, mir_o2) = verify_six_way_parity("trait_bench_iter_zero_regression", src, 41);
    let _ = table;
    let iter_fn = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name.contains("iter_pipeline"))
        .expect("iter_pipeline in MIR");
    assert!(
        !iter_fn.callees.iter().any(|c| c.contains("closure")),
        "iter_fuse hot path regressed: unexpected closure call in {:?}",
        iter_fn.callees
    );
    assert!(
        !iter_fn.insts.iter().any(|inst| matches!(
            inst,
            MirInst::Call { callee_idx, .. }
                if iter_fn
                    .callees
                    .get(*callee_idx as usize)
                    .is_some_and(|c| c.contains("iter") || c.contains("map") || c.contains("filter"))
        )),
        "iter_fuse hot path regressed: unfused iterator calls remain in MIR"
    );
}

#[test]
fn test_trait_negative_diagnostics_end_to_end() {
    // 1. E0046: Missing required method and missing associated type in impl.
    let e0046_src = r#"
trait Spec {
    type Output;
    fn must_impl(&self) -> i32;
}
struct Target {
    x: i32,
}
impl Spec for Target {}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0046", e0046_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0046"),
        "expected E0046, got {:?}",
        rep.diagnostics
    );

    // 2. E0117 & E0210: Orphan rules on external traits.
    let e0117_src = r#"
impl ExternalTrait for i32 {
    fn ping(&self) -> i32 { *self }
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0117", e0117_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0117"),
        "expected E0117, got {:?}",
        rep.diagnostics
    );

    let e0210_src = r#"
impl<T> ExternalTrait for T {
    fn ping(&self) -> i32 { 1 }
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0210", e0210_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0210"),
        "expected E0210, got {:?}",
        rep.diagnostics
    );

    // 3. E0119: Conflicting / overlapping impls (blanket + concrete).
    let e0119_src = r#"
trait Tag {
    fn tag(&self) -> i32;
}
struct Alpha {
    v: i32,
}
impl<T> Tag for T {
    fn tag(&self) -> i32 { 1 }
}
impl Tag for Alpha {
    fn tag(&self) -> i32 { 2 }
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0119", e0119_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0119"),
        "expected E0119, got {:?}",
        rep.diagnostics
    );

    // 4. E0184: Copy + Drop conflict (both #[derive(Copy)] and explicit impl Copy).
    let e0184_derive_src = r#"
#[derive(Copy, Clone)]
struct DerivedBad {
    x: i32,
}
impl Drop for DerivedBad {
    fn drop(&mut self) {}
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0184_derive", e0184_derive_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0184"),
        "expected E0184 for #[derive(Copy)] + impl Drop, got {:?}",
        rep.diagnostics
    );

    let e0184_explicit_src = r#"
struct ExplicitBad {
    x: i32,
}
impl Copy for ExplicitBad {}
impl Drop for ExplicitBad {
    fn drop(&mut self) {}
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0184_explicit", e0184_explicit_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0184"),
        "expected E0184 for impl Copy + impl Drop, got {:?}",
        rep.diagnostics
    );

    // 5. E0275: Cyclic trait obligation / recursion limit overflow.
    let e0275_src = r#"
trait Cycle {
    fn tick(&self) -> i32;
}
struct LoopNode {
    v: i32,
}
impl<T> Cycle for Vec<T>
where
    Vec<Vec<T>>: Cycle,
{
    fn tick(&self) -> i32 { 1 }
}
fn probe(v: Vec<LoopNode>) -> i32
where
    Vec<LoopNode>: Cycle,
{
    0
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0275", e0275_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0275"),
        "expected E0275, got {:?}",
        rep.diagnostics
    );

    // 6. E0277: Unsatisfied bound at call site, missing supertrait, and invalid RPIT.
    let e0277_call_src = r#"
trait Printable {
    fn code(&self) -> i32;
}
struct Missing {
    v: i32,
}
fn need_print<T: Printable>(x: &T) -> i32 {
    x.code()
}
fn main() -> i32 {
    let m = Missing { v: 1 };
    need_print(&m)
}
"#;
    let rep = analyze_source("neg_e0277_call", e0277_call_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0277"),
        "expected E0277 at generic call site, got {:?}",
        rep.diagnostics
    );

    let e0277_super_src = r#"
trait Root {
    fn r(&self) -> i32;
}
trait Child: Root {
    fn c(&self) -> i32;
}
struct Plain {
    v: i32,
}
impl Child for Plain {
    fn c(&self) -> i32 { self.v }
}
fn use_child(p: &Plain) -> i32
where
    Plain: Child,
{
    0
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0277_super", e0277_super_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0277"),
        "expected E0277 for missing supertrait, got {:?}",
        rep.diagnostics
    );

    let e0277_rpit_src = r#"
trait MarkerTrait {
    fn mark(&self) -> i32;
}
struct NoMarker {
    v: i32,
}
fn bad_rpit() -> impl MarkerTrait {
    NoMarker { v: 7 }
}
fn main() -> i32 { 0 }
"#;
    let rep = analyze_source("neg_e0277_rpit", e0277_rpit_src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0277"),
        "expected E0277 for bad impl Trait return, got {:?}",
        rep.diagnostics
    );
}
