//! # Rux Wave A5 True `#![no_std]` Core Subset 5-Way + `rustc -O` Golden Parity Suite
//!
//! Verifies end-to-end byte-for-byte stdout and exit-code equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (emitted to `%TEMP%` and cleaned up)
//! 6. Host `rustc 1.95.0 -O` reference binary
//!
//! Also validates `AstColdMeta` encapsulation (`no_std`, `lang_items`, `inline`, `cold`, `cfg`),
//! O2 inlining and optimization preservation (`BlackBox`, `MemCopy`), `#[lang = "manually_drop"]`
//! `needs_drop` suppression, `f64`/pointer `transmute`, `E0512`/`E0133` diagnostics, and `abort()`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::cold_meta::{CrateAttrQuery, InlineHint, LangItem};
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirIntrinsicOp, MirLowerer, MirModule, MirVm};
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
            "rux_a5_core_subset_{}_{}_{}",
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

fn compile_checked(name: &str, src: &str) -> (rux::core::pod_ast::AstTable, MirModule, MirModule) {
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

fn assert_five_way_rux(name: &str, mir_o0: &MirModule, mir_o2: &MirModule, expected_exit: i32) -> (i32, String) {
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    let arm_img = StaticLinker::link_standalone(mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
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

    let jit_img =
        StaticLinker::link_host_jit(mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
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
        let guard = TempDirGuard::new(name);
        let pe_img =
            StaticLinker::link_standalone(mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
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

    (ret_o0, out_o0)
}

fn adapt_no_std_source_for_rustc(src: &str) -> String {
    let mut out = String::from(
        "#![allow(unused)]\n\
         #[inline(always)] fn __rustc_likely(b: bool) -> bool { b }\n\
         #[inline(always)] fn __rustc_unlikely(b: bool) -> bool { b }\n",
    );
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "#![no_std]"
            || trimmed == "#![allow(unused)]"
            || trimmed.starts_with("#[lang =")
            || trimmed == "use core::intrinsics::{likely, unlikely};"
        {
            continue;
        }
        let rewritten = line
            .replace("unlikely(", "__rustc_unlikely(")
            .replace(" likely(", " __rustc_likely(")
            .replace("(likely(", "(__rustc_likely(");
        out.push_str(&rewritten);
        out.push('\n');
    }
    if out.contains("fn main() -> i32") {
        out = out.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1);
        out.push_str("fn main() { std::process::exit(__rux_entry()); }\n");
    }
    out
}

fn verify_rustc_golden(name: &str, rux_src: &str, expected_ret: i32, expected_out: &str) {
    let Ok(ver) = Command::new("rustc").arg("--version").output() else {
        panic!("rustc must be installed for golden parity verification");
    };
    assert!(ver.status.success(), "rustc --version failed");

    let guard = TempDirGuard::new(&format!("{name}_rustc"));
    let rs_path = guard.path.join("ref.rs");
    let exe_path = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });

    let adapted = adapt_no_std_source_for_rustc(rux_src);
    fs::write(&rs_path, adapted).expect("write adapted rustc ref.rs");

    let compile = Command::new("rustc")
        .args([
            "--edition=2021",
            "-O",
            rs_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("{name}: rustc invocation failed: {e}"));
    assert!(
        compile.status.success(),
        "{name}: rustc -O failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe_path)
        .output()
        .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
    assert_eq!(
        run.status.code(),
        Some(expected_ret),
        "{name}: rustc -O exit code mismatch"
    );
    assert_eq!(
        run.stdout.as_slice(),
        expected_out.as_bytes(),
        "{name}: rustc -O stdout mismatch\nRux:\n{expected_out}\nrustc:\n{}",
        String::from_utf8_lossy(&run.stdout)
    );
}

#[test]
fn test_core_subset_sample_five_way_plus_rustc_golden_parity() {
    let sample_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join("core_subset")
        .join("src")
        .join("main.rs");
    let src = fs::read_to_string(&sample_path).expect("read samples/core_subset/src/main.rs");

    let (table, mir_o0, mir_o2) = compile_checked("core_subset_sample", &src);

    // Verify AstColdMeta encapsulation and parsed attributes.
    assert!(table.cold.query_crate_attr(CrateAttrQuery::NoStd));
    assert_eq!(
        table.cold.lang_item(LangItem::Sized).map(|s| table.symbols.resolve(s)),
        Some("CoreSized")
    );
    assert_eq!(
        table.cold.lang_item(LangItem::Copy).map(|s| table.symbols.resolve(s)),
        Some("CoreCopy")
    );
    assert_eq!(
        table
            .cold
            .lang_item(LangItem::ManuallyDrop)
            .map(|s| table.symbols.resolve(s)),
        Some("CoreManuallyDrop")
    );
    let fn_idx = |name: &str| {
        table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == name)
            .unwrap_or_else(|| panic!("missing fn `{name}`"))
    };
    assert_eq!(table.cold.fn_attrs(fn_idx("fast_mix32")).inline_hint, InlineHint::Always);
    assert_eq!(table.cold.fn_attrs(fn_idx("noinline_accum64")).inline_hint, InlineHint::Never);
    let cold_idx = fn_idx("cold_fallback");
    assert_eq!(table.cold.fn_attrs(cold_idx).inline_hint, InlineHint::Never);
    assert!(table.cold.fn_attrs(cold_idx).is_cold);
    assert_eq!(
        table
            .functions
            .iter()
            .filter(|f| table.symbols.resolve(f.name) == "arch_supported_tag")
            .count(),
        1,
        "#[cfg] must keep exactly one host-matching arch_supported_tag"
    );

    // Verify O2 inlining and intrinsic preservation on MIR.
    let main_mir = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name == "main")
        .expect("main MIR function");
    assert!(
        !main_mir.callees.iter().any(|c| c == "fast_mix32")
            || !main_mir.insts.iter().any(|inst| {
                matches!(inst, MirInst::Call { callee_idx, .. }
                    if main_mir.callees.get(*callee_idx as usize).map(|s| s.as_str()) == Some("fast_mix32"))
            }),
        "#[inline(always)] fast_mix32 must be inlined in O2"
    );
    assert!(
        main_mir.insts.iter().any(|inst| {
            matches!(inst, MirInst::Call { callee_idx, .. }
                if main_mir.callees.get(*callee_idx as usize).map(|s| s.as_str()) == Some("noinline_accum64"))
        }),
        "#[inline(never)] noinline_accum64 must NOT be inlined"
    );
    assert!(
        main_mir
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::Intrinsic(MirIntrinsicOp::BlackBox { .. }))),
        "black_box must survive O2 optimization"
    );
    let mem_mir = mir_o2
        .functions
        .iter()
        .find(|f| f.symbol_name == "exercise_mem_and_asm")
        .expect("exercise_mem_and_asm MIR function");
    assert!(
        mem_mir
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::Intrinsic(MirIntrinsicOp::MemCopy { nonoverlapping: false, .. }))),
        "overlapping core::ptr::copy must survive O2 optimization"
    );

    let (ret, out) = assert_five_way_rux("core_subset_sample", &mir_o0, &mir_o2, 0);
    assert!(out.starts_with("core_subset cell="), "unexpected output: {out}");
    verify_rustc_golden("core_subset_sample", &src, ret, &out);
}

#[test]
fn test_core_subset_transmute_f64_ptr_and_bit_intrinsics_five_way() {
    let src = r#"
#![no_std]
#![allow(unused)]

use core::hint::black_box;
use core::intrinsics::{bswap, ctlz, ctpop, cttz, rotate_left, rotate_right};
use core::mem::transmute;

fn main() {
    let d: f64 = -2.25f64;
    let d_bits: u64 = unsafe { transmute::<f64, u64>(d) };
    let d_back: f64 = unsafe { transmute::<u64, f64>(d_bits) };
    let d_back_bits: u64 = unsafe { transmute::<f64, u64>(d_back) };

    let mut local_val: i32 = 77;
    let raw_p: *mut i32 = &raw mut local_val;
    let addr: usize = unsafe { transmute::<*mut i32, usize>(raw_p) };
    let round_p: *mut i32 = unsafe { transmute::<usize, *mut i32>(addr) };
    unsafe {
        *round_p = 123;
    }

    let z32: u32 = black_box(0u32);
    let z64: u64 = black_box(0u64);
    let v32: u32 = black_box(0x8000_0001u32);
    let v64: u64 = black_box(0x0102_0304_0506_0708u64);

    let c0 = ctlz(z32);
    let t0 = cttz(z64);
    let p0 = ctpop(z32);
    let p64 = ctpop(v64);
    let sw32 = bswap(v32);
    let rl = rotate_left(v32, 3);
    let rr = rotate_right(rl, 3);

    println!(
        "f64=({},{}) ptr={} bits=({},{},{},{},{},{})",
        d_bits,
        d_back_bits,
        local_val,
        c0,
        t0,
        p0,
        p64,
        sw32,
        rr
    );
}
"#;
    let (_, mir_o0, mir_o2) = compile_checked("f64_ptr_bitops", src);
    let (ret, out) = assert_five_way_rux("f64_ptr_bitops", &mir_o0, &mir_o2, 0);

    let rustc_equiv = r#"
use core::hint::black_box;
use core::mem::transmute;

fn main() {
    let d: f64 = -2.25f64;
    let d_bits: u64 = unsafe { transmute::<f64, u64>(d) };
    let d_back: f64 = unsafe { transmute::<u64, f64>(d_bits) };
    let d_back_bits: u64 = unsafe { transmute::<f64, u64>(d_back) };

    let mut local_val: i32 = 77;
    let raw_p: *mut i32 = &raw mut local_val;
    let addr: usize = unsafe { transmute::<*mut i32, usize>(raw_p) };
    let round_p: *mut i32 = unsafe { transmute::<usize, *mut i32>(addr) };
    unsafe {
        *round_p = 123;
    }

    let z32: u32 = black_box(0u32);
    let z64: u64 = black_box(0u64);
    let v32: u32 = black_box(0x8000_0001u32);
    let v64: u64 = black_box(0x0102_0304_0506_0708u64);

    let c0 = z32.leading_zeros();
    let t0 = z64.trailing_zeros();
    let p0 = z32.count_ones();
    let p64 = v64.count_ones();
    let sw32 = v32.swap_bytes();
    let rl = v32.rotate_left(3);
    let rr = rl.rotate_right(3);

    println!(
        "f64=({},{}) ptr={} bits=({},{},{},{},{},{})",
        d_bits,
        d_back_bits,
        local_val,
        c0,
        t0,
        p0,
        p64,
        sw32,
        rr
    );
}
"#;
    verify_rustc_golden("f64_ptr_bitops", rustc_equiv, ret, &out);
}

#[test]
fn test_core_subset_manually_drop_lang_item_suppresses_needs_drop() {
    let src = r#"
#![no_std]

#[lang = "manually_drop"]
struct ManualBox {
    owned: String,
}

fn main() {
    let a = if core::mem::needs_drop::<ManualBox>() { 1 } else { 0 };
    let b = if core::mem::needs_drop::<String>() { 1 } else { 0 };
    println!("md={} str={}", a, b);
}
"#;
    let (_, mir_o0, mir_o2) = compile_checked("manually_drop_lang", src);
    let (_, out) = assert_five_way_rux("manually_drop_lang", &mir_o0, &mir_o2, 0);
    assert_eq!(out, "md=0 str=1\n");
}

#[test]
fn test_core_subset_e0512_transmute_size_mismatch_and_e0133_unsafe_gate() {
    let bad_size_src = r#"
use core::mem::transmute;

unsafe fn bad_sizes(x: u32, arr: [u8; 3]) -> u64 {
    let a: u64 = transmute::<u32, u64>(x);
    let b: u32 = transmute::<[u8; 3], u32>(arr);
    a + (b as u64)
}
"#;
    let mut table = PodParser::parse_module(bad_size_src).expect("parse bad_size_src");
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(!sema.is_ok(), "mismatched transmute sizes must fail sema");
    let e0512_count = sema
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0512")
        .count();
    assert_eq!(
        e0512_count, 2,
        "expected two E0512 diagnostics, got {:?}",
        sema.diagnostics
    );

    let unsafe_gate_src = r#"
use core::mem::transmute;
use core::ptr::{copy_nonoverlapping, write_bytes};

fn safe_calls(src: *const u8, dst: *mut u8, x: u32) -> f32 {
    copy_nonoverlapping(src, dst, 4);
    write_bytes(dst, 0u8, 4);
    let f: f32 = transmute::<u32, f32>(x);
    if x == 0 {
        core::intrinsics::abort();
    }
    f
}
"#;
    let mut table_u = PodParser::parse_module(unsafe_gate_src).expect("parse unsafe_gate_src");
    populate_ast_view_masks(&mut table_u);
    let sema_u = SemaAnalyzer::analyze(&table_u);
    assert!(!sema_u.is_ok(), "safe calls to unsafe intrinsics must fail sema");
    let e0133_count = sema_u
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0133")
        .count();
    assert!(
        e0133_count >= 4,
        "expected at least 4 E0133 diagnostics (copy_nonoverlapping, write_bytes, transmute, abort), got {:?}",
        sema_u.diagnostics
    );
}

#[test]
fn test_core_subset_abort_intrinsic_controlled_nonzero_exit_five_way() {
    let src = r#"
#![no_std]

fn main() {
    let flag: i32 = core::hint::black_box(1);
    if flag != 0 {
        unsafe {
            core::intrinsics::abort();
        }
    }
}
"#;
    let (_, mir_o0, mir_o2) = compile_checked("abort_controlled_exit", src);
    let (ret, out) = assert_five_way_rux("abort_controlled_exit", &mir_o0, &mir_o2, 101);
    assert_eq!(ret, 101);
    assert!(out.is_empty());
}
