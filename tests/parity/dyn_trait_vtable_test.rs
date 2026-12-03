//! # Rux Wave B3 End-to-End `dyn Trait`, 16B Fat-Pointer & PIC VTable Parity Suite
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (emitted to `%TEMP%` and cleaned up)
//! 6. Host `rustc -O` reference binary
//!
//! Also validates `VTableMeta` / `MirVTable` slots (`drop_fn`, scalar `__vtable_m_*` thunks),
//! zero bloat when `dyn Trait` is unused, and source diagnostics (`E0038`, `E0277`, `E0596`, `E0308`).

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
            "rux_b3_parity_{}_{}_{}",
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
fn test_b3_parity_1_multi_concrete_scalar_mut_default_override_and_coercions() {
    let src = r#"
trait Meter {
    fn score(&self) -> i32;
    fn boost(&mut self, delta: i32) -> i32;
    fn weighted(&self, factor: i32) -> i32 {
        self.score() * factor + 5
    }
}

struct Gauge {
    base: i32,
    bias: i32,
}

impl Meter for Gauge {
    fn score(&self) -> i32 {
        self.base + self.bias
    }
    fn boost(&mut self, delta: i32) -> i32 {
        self.base += delta;
        self.score()
    }
}

struct Pulse {
    raw: i32,
}

impl Meter for Pulse {
    fn score(&self) -> i32 {
        self.raw * 2
    }
    fn boost(&mut self, delta: i32) -> i32 {
        self.raw += delta + 1;
        self.raw
    }
    fn weighted(&self, factor: i32) -> i32 {
        self.raw * factor + 100
    }
}

impl Meter for i32 {
    fn score(&self) -> i32 {
        *self + 3
    }
    fn boost(&mut self, delta: i32) -> i32 {
        *self += delta * 2;
        *self
    }
}

fn eval_shared(m: &dyn Meter, factor: i32) -> i32 {
    m.score() + m.weighted(factor)
}

fn eval_mut(m: &mut dyn Meter, delta: i32) -> i32 {
    let after = m.boost(delta);
    after + m.score()
}

fn main() -> i32 {
    let mut g = Gauge { base: 4, bias: 2 };
    let mut p = Pulse { raw: 7 };
    let mut n: i32 = 5;

    let rg_imp: &dyn Meter = &g;
    let rp_exp = &p as &dyn Meter;
    let rn_exp = &n as &dyn Meter;

    let s1 = eval_shared(rg_imp, 2);
    let s2 = eval_shared(rp_exp, 3);
    let s3 = eval_shared(rn_exp, 4);

    let mg_imp: &mut dyn Meter = &mut g;
    let m1 = eval_mut(mg_imp, 3);
    let m2 = eval_mut(&mut p as &mut dyn Meter, 2);
    let m3 = eval_mut(&mut n, 4);

    let after_g = g.score();
    let after_p = p.score();
    let after_n = n.score();

    println!(
        "m={} {} {} | {} {} {} | {} {} {}",
        s1, s2, s3, m1, m2, m3, after_g, after_p, after_n
    );
    (s1 + s2 + s3 + m1 + m2 + m3 + after_g + after_p + after_n) % 100
}
"#;
    let (_table, mir_o2) = verify_six_way_parity("multi_concrete_scalar_mut", src, 25);
    assert!(
        mir_o2
            .vtables
            .iter()
            .any(|vt| vt.methods.iter().any(|m| m.starts_with("__vtable_m_"))),
        "expected synthesized scalar __vtable_m_* thunks for i32 impl"
    );
    assert!(
        mir_o2.functions.iter().any(|f| f
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::VTableAddr { .. }))),
        "expected MirInst::VTableAddr in lowered MIR"
    );
    assert!(
        mir_o2.functions.iter().any(|f| f
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::VTableLoadMethod { .. }))),
        "expected MirInst::VTableLoadMethod in lowered MIR"
    );
}

#[test]
fn test_b3_parity_2_assoc_type_binding_and_auto_trait_send() {
    let src = r#"
trait Transform<T> {
    type Output;
    fn apply(&self, input: T, scale: f64) -> Self::Output;
}

struct Affine {
    offset: i64,
}

impl Transform<i32> for Affine {
    type Output = i64;
    fn apply(&self, input: i32, scale: f64) -> Self::Output {
        self.offset + ((input as f64) * scale) as i64
    }
}

struct Doubler {
    k: i64,
}

impl Transform<i32> for Doubler {
    type Output = i64;
    fn apply(&self, input: i32, scale: f64) -> Self::Output {
        (input as i64) * self.k + (scale as i64)
    }
}

fn run_send(t: &(dyn Transform<i32, Output = i64> + Send), x: i32, s: f64) -> i64 {
    t.apply(x, s)
}

fn run_plain(t: &dyn Transform<i32, Output = i64>, x: i32, s: f64) -> i64 {
    t.apply(x, s)
}

fn main() -> i32 {
    let a = Affine { offset: 15 };
    let d = Doubler { k: 3 };

    let ta: &(dyn Transform<i32, Output = i64> + Send) = &a;
    let td: &(dyn Transform<i32, Output = i64> + Send) = &d;

    let r1 = run_send(ta, 4, 2.5);
    let r2 = run_send(td, 6, 3.0);
    let r3 = run_plain(ta as &dyn Transform<i32, Output = i64>, 8, 1.5);

    println!("assoc={} {} {}", r1, r2, r3);
    ((r1 + r2 + r3) % 100) as i32
}
"#;
    verify_six_way_parity("assoc_type_auto_send", src, 73);
}

#[test]
fn test_b3_parity_3_fat_ptr_params_sret_structs_and_vec_containers() {
    let src = r#"
trait Node {
    fn val(&self, bias: i32) -> i32;
    fn add_to(&mut self, v: i32);
}

struct Leaf {
    w: i32,
}

impl Node for Leaf {
    fn val(&self, bias: i32) -> i32 {
        self.w + bias
    }
    fn add_to(&mut self, v: i32) {
        self.w += v;
    }
}

struct Branch {
    left: i32,
    right: i32,
}

impl Node for Branch {
    fn val(&self, bias: i32) -> i32 {
        self.left * 2 + self.right + bias
    }
    fn add_to(&mut self, v: i32) {
        self.left += v;
    }
}

struct SlotBox<'a> {
    primary: &'a dyn Node,
    tag: i32,
}

struct MutSlotBox<'a> {
    target: &'a mut dyn Node,
    extra: i32,
}

fn pick_node<'a>(
    flag: i32,
    x: f64,
    first: &'a dyn Node,
    y: i64,
    second: &'a dyn Node,
) -> &'a dyn Node {
    if flag > 0 && x > 0.0 && y > 0 {
        first
    } else {
        second
    }
}

fn eval_mixed(prefix: i32, scale: f64, n: &dyn Node, tail: i64) -> i32 {
    prefix + (scale as i32) + n.val(tail as i32)
}

fn main() -> i32 {
    let a = Leaf { w: 10 };
    let b = Branch { left: 4, right: 5 };
    let mut c = Leaf { w: 20 };

    let chosen1 = pick_node(1, 2.5, &a, 3, &b);
    let chosen2 = pick_node(0, 2.5, &a, 3, &b);
    let holder = SlotBox {
        primary: chosen2,
        tag: 6,
    };

    let mut mbox = MutSlotBox {
        target: &mut c,
        extra: 5,
    };
    mbox.target.add_to(mbox.extra);

    let mut items: Vec<&dyn Node> = Vec::new();
    items.push(&a);
    items.push(&b);
    items.push(chosen1);

    let items2: Vec<&dyn Node> = vec![&a, &b, &c];

    let mut sum: i32 = 0;
    let mut i: usize = 0;
    while i < items.len() {
        sum += items[i].val(1);
        i += 1;
    }
    let mut j: usize = 0;
    while j < items2.len() {
        sum += items2[j].val(2);
        j += 1;
    }

    let mix = eval_mixed(3, 4.0, holder.primary, 2) + holder.tag;
    println!("vec={} mix={} c={}", sum, mix, c.w);
    (sum + mix + c.w) % 100
}
"#;
    verify_six_way_parity("fat_ptr_sret_struct_vec", src, 43);
}

#[test]
fn test_b3_parity_4_drop_vtable_slot_and_zero_bloat_when_unused() {
    let src_drop = r#"
trait Resource {
    fn id(&self) -> i32;
}

struct Guarded {
    code: i32,
}

impl Drop for Guarded {
    fn drop(&mut self) {
        println!("drop:{}", self.code);
    }
}

impl Resource for Guarded {
    fn id(&self) -> i32 {
        self.code
    }
}

struct Bagged {
    items: Vec<i32>,
}

impl Resource for Bagged {
    fn id(&self) -> i32 {
        self.items[0] + (self.items.len() as i32)
    }
}

struct Plain {
    v: i32,
}

impl Resource for Plain {
    fn id(&self) -> i32 {
        self.v
    }
}

fn read_id(r: &dyn Resource) -> i32 {
    r.id()
}

fn main() -> i32 {
    let total: i32 = {
        let g = Guarded { code: 11 };
        let b = Bagged { items: vec![7, 8] };
        let p = Plain { v: 5 };
        read_id(&g) + read_id(&b) + read_id(&p)
    };
    println!("res={}", total);
    total
}
"#;
    let (_t_drop, mir_drop) = verify_six_way_parity("drop_vtable_slot", src_drop, 25);
    assert_eq!(mir_drop.vtables.len(), 3);
    assert_eq!(
        mir_drop
            .vtables
            .iter()
            .find(|v| v.symbol_name.contains("Guarded"))
            .and_then(|v| v.drop_fn.as_deref()),
        Some("Guarded::drop")
    );
    assert!(
        mir_drop
            .vtables
            .iter()
            .find(|v| v.symbol_name.contains("Bagged"))
            .and_then(|v| v.drop_fn.as_deref())
            .is_some_and(|n| n.starts_with("__vtable_drop_in_place_")),
        "expected __vtable_drop_in_place_* for Bagged with drop field"
    );
    assert_eq!(
        mir_drop
            .vtables
            .iter()
            .find(|v| v.symbol_name.contains("Plain"))
            .and_then(|v| v.drop_fn.as_deref()),
        None
    );

    // Zero-bloat verification when `dyn Trait` is completely unused.
    let src_unused = r#"
trait Calc {
    fn calc(&self) -> i32 { 19 }
}

struct BoxVal {
    x: i32,
}

impl Calc for BoxVal {}

fn main() -> i32 {
    let b = BoxVal { x: 4 };
    let v = vec![1, 2, 3];
    let s: i32 = v.iter().copied().sum();
    let res = b.calc() + s + b.x;
    println!("plain={}", res);
    res
}
"#;
    let (table_unused, mir_unused) = verify_six_way_parity("zero_bloat_unused_dyn", src_unused, 29);
    assert!(table_unused.cold.pools().dyn_traits.is_empty());
    assert!(table_unused.cold.pools().vtable_specs.is_empty());
    assert!(table_unused.cold.pools().dyn_calls.is_empty());
    assert!(mir_unused.vtables.is_empty());
    assert!(
        !mir_unused
            .functions
            .iter()
            .any(|f| f.symbol_name.starts_with("__vtable_")),
        "no __vtable_* functions should exist when dyn Trait is unused"
    );
}

#[test]
fn test_b3_negative_diagnostics_object_safety_bounds_mut_and_type_mismatch() {
    // E0038: returning bare `Self`.
    let e0038_ret_self = r#"
trait Cloner {
    fn dup(&self) -> Self;
}
fn take(_: &dyn Cloner) {}
fn main() {}
"#;
    assert_diag("e0038_ret_self", e0038_ret_self, "E0038");

    // E0038: generic method without `where Self: Sized`.
    let e0038_gen_method = r#"
trait GenericMethod {
    fn run<T>(&self, x: T) -> i32;
}
fn take(_: &dyn GenericMethod) {}
fn main() {}
"#;
    assert_diag("e0038_gen_method", e0038_gen_method, "E0038");

    // E0038: by-value `self` receiver.
    let e0038_by_val = r#"
trait ByVal {
    fn consume(self) -> i32;
}
fn take(_: &dyn ByVal) {}
fn main() {}
"#;
    assert_diag("e0038_by_val", e0038_by_val, "E0038");

    // E0038: `Self: Sized` supertrait.
    let e0038_sized_super = r#"
trait SizedOnly: Sized {
    fn ping(&self) -> i32;
}
fn take(_: &dyn SizedOnly) {}
fn main() {}
"#;
    assert_diag("e0038_sized_super", e0038_sized_super, "E0038");

    // E0038: unbound associated type in `dyn Trait`.
    let e0038_unbound_assoc = r#"
trait Assoc {
    type Item;
    fn get(&self) -> Self::Item;
}
fn take(_: &dyn Assoc) {}
fn main() {}
"#;
    assert_diag("e0038_unbound_assoc", e0038_unbound_assoc, "E0038");

    // E0277: concrete type does not implement trait.
    let e0277_missing_impl = r#"
trait Speak {
    fn speak(&self) -> i32;
}
struct Rock { w: i32 }
fn main() {
    let r = Rock { w: 1 };
    let _d: &dyn Speak = &r;
}
"#;
    assert_diag("e0277_missing_impl", e0277_missing_impl, "E0277");

    // E0277: concrete type with `*const i32` is `!Send`, coerced to `dyn Speak + Send`.
    let e0277_not_send = r#"
trait Speak {
    fn speak(&self) -> i32;
}
struct RawHolder {
    ptr: *const i32,
}
impl Speak for RawHolder {
    fn speak(&self) -> i32 { 1 }
}
fn main() {
    let x: i32 = 1;
    let h = RawHolder { ptr: &x as *const i32 };
    let _d: &(dyn Speak + Send) = &h;
}
"#;
    assert_diag("e0277_not_send", e0277_not_send, "E0277");

    // E0596: `&T` coerced to `&mut dyn Trait` (both implicit and `as`), and `&dyn` calling `&mut self`.
    let e0596_imm_to_mut = r#"
trait Bump {
    fn bump(&mut self);
}
struct Val { x: i32 }
impl Bump for Val {
    fn bump(&mut self) { self.x += 1; }
}
fn main() {
    let v = Val { x: 1 };
    let _d: &mut dyn Bump = &v;
}
"#;
    assert_diag("e0596_imm_to_mut", e0596_imm_to_mut, "E0596");

    let e0596_as_dyn_to_mut = r#"
trait Bump {
    fn bump(&mut self);
}
struct Val { x: i32 }
impl Bump for Val {
    fn bump(&mut self) { self.x += 1; }
}
fn main() {
    let v = Val { x: 1 };
    let d: &dyn Bump = &v;
    let _m = d as &mut dyn Bump;
}
"#;
    assert_diag("e0596_as_dyn_to_mut", e0596_as_dyn_to_mut, "E0596");

    let e0596_mut_call_on_shared = r#"
trait Bump {
    fn bump(&mut self);
}
struct Val { x: i32 }
impl Bump for Val {
    fn bump(&mut self) { self.x += 1; }
}
fn main() {
    let v = Val { x: 1 };
    let d: &dyn Bump = &v;
    d.bump();
}
"#;
    assert_diag("e0596_mut_call_on_shared", e0596_mut_call_on_shared, "E0596");

    // E0308: non-pointer coerced to `&dyn Trait` and `*const T` coerced to `*mut dyn Trait`.
    let e0308_val_to_dyn = r#"
trait Speak {
    fn speak(&self) -> i32;
}
struct Val { x: i32 }
impl Speak for Val {
    fn speak(&self) -> i32 { self.x }
}
fn main() {
    let v = Val { x: 7 };
    let _d: &dyn Speak = v;
}
"#;
    assert_diag("e0308_val_to_dyn", e0308_val_to_dyn, "E0308");

    let e0308_raw_const_to_mut = r#"
trait Speak {
    fn speak(&self) -> i32;
}
struct Val { x: i32 }
impl Speak for Val {
    fn speak(&self) -> i32 { self.x }
}
fn main() {
    let v = Val { x: 7 };
    let p: *const Val = &v as *const Val;
    let _d: *mut dyn Speak = p;
}
"#;
    assert_diag("e0308_raw_const_to_mut", e0308_raw_const_to_mut, "E0308");
}
