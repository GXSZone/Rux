//! # Rux Wave B5 / Phase B End-to-End Integration & 6-Way Golden Parity Suite
//!
//! Exercises the `#![no_std]` `samples/serde_subset` crate and out-of-process `RUXTS01`
//! procedural macro RPC across all 6 execution backends:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe`
//! 6. Host `rustc -O` reference binary
//!
//! Also verifies zero-bloat guarantees (`proc_macro_defs == 0`, `async_machines == 0`,
//! `vtable_specs == 0`) on plain modules and zero-CRT size of a Rux-compiled `RUXTS01`
//! helper binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use rux::core::cold_meta::{CrateAttrQuery, LangItem};
use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::macro_exp::proc_bridge::{
    decode_ruxts01, encode_ruxts01, invoke_proc_macro_process, resolve_proc_macro_plugin_exe,
};
use rux::syntax::macro_exp::tt::TokenStream;
use rux::syntax::macro_exp::MacroExpander;
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);
static ENV_RPC_LOCK: Mutex<()> = Mutex::new(());

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_b5_phase_b_{}_{}_{}",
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

struct EnvVarGuard {
    keys: Vec<String>,
}

impl EnvVarGuard {
    fn new() -> Self {
        Self { keys: Vec::new() }
    }

    fn set(&mut self, key: &str, val: &Path) {
        std::env::set_var(key, val);
        self.keys.push(key.to_string());
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        for key in &self.keys {
            std::env::remove_var(key);
        }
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

fn strip_no_std_lang_preamble(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut skip_lang_item = false;
    let mut brace_depth = 0usize;
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "#![no_std]" || trimmed == "#![allow(unused)]" {
            continue;
        }
        if trimmed.starts_with("#[lang =") {
            skip_lang_item = true;
            brace_depth = 0;
            continue;
        }
        if skip_lang_item {
            brace_depth += line.matches('{').count();
            brace_depth = brace_depth.saturating_sub(line.matches('}').count());
            if line.contains('}') && brace_depth == 0 {
                skip_lang_item = false;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn adapt_for_rustc(src: &str) -> String {
    let stripped = strip_no_std_lang_preamble(src);
    let mut expander = MacroExpander::new();
    let expanded = expander
        .expand_source_macros(&stripped)
        .unwrap_or_else(|e| panic!("MacroExpander adapt_for_rustc failed: {e:?}"));

    let mut out = String::from(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports, unused_unsafe)]\n\
         use std::future::Future;\n\
         use std::pin::Pin;\n\
         use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};\n\
         fn __rux_raw_waker_new(data: *const (), vtable: *const RawWakerVTable) -> RawWaker {\n\
             RawWaker::new(data, unsafe { &*vtable })\n\
         }\n",
    );
    let patched = expanded
        .replace("RawWaker::new(", "__rux_raw_waker_new(")
        .replace("RawWaker :: new (", "__rux_raw_waker_new(");
    out.push_str(&patched);
    if out.contains("fn main() -> i32") {
        out = out.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1);
        out.push_str("\nfn main() { std::process::exit(__rux_entry()); }\n");
    }
    out
}

fn verify_six_way_parity(
    name: &str,
    src: &str,
    rustc_src: &str,
    expected_exit: i32,
) -> (AstTable, MirModule) {
    let (table, mir_o0, mir_o2) = compile_checked(name, src);

    // 1. MirVm(O0)
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(
        ret_o0, expected_exit,
        "{name}: MirVm(O0) exit mismatch (stdout={out_o0:?})"
    );

    // 2. MirVm(O2)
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

    // 5. Standalone native Win64 PE .exe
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

    // 6. Host `rustc -O` reference binary
    let rs_path = guard.path.join("ref.rs");
    let rc_exe = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });
    fs::write(&rs_path, rustc_src).expect("write ref.rs");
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
        "{name}: rustc -O failed:\n{}\n--- adapted source ---\n{}",
        String::from_utf8_lossy(&compile.stderr),
        rustc_src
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
fn test_phase_b_serde_subset_six_way_golden_parity() {
    let sample_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join("serde_subset")
        .join("src")
        .join("main.rs");
    let src = fs::read_to_string(&sample_path).expect("read samples/serde_subset/src/main.rs");
    let rustc_src = adapt_for_rustc(&src);

    // Expected values:
    // ser_scores: hdr(3 non-skip fields) + Telemetry(1) + InternalDiag(skipped => 0) = 4
    // hrtb_hdr_score: 3 * 10 + 4 = 34; hrtb_op_score: 1 * 10 + 6 = 16; de_op_ser: 1
    // encoded_hdr: (2*16 + 5*4 + 3) ^ 15 = 55 ^ 15 = 56
    // gat: peek0=11, w0=11, w1=22, rem_after=2
    // dyn: stack_sink(8*1 + 10*2 = 28 => s1=8, s2=28), owned_sink(18 + 20 => o1=18, o2=38), counts=2+2 => 96
    // clo: accum_res = 14 + 20 = 34; move_res = 5*3 + 7 = 22
    // pipe: 2*3+1 + 4*3+1 + 6*3+1 = 7 + 13 + 19 = 39
    // async: decode_stage(2 + 4 + 5) = 11; tail(5*2+3 + 7 + 3) = 23 => async_val=34, wake_hits=3
    // sum = 4 + 34 + 16 + 1 + 56 + 11 + 11 + 22 + 2 + 98 + 34 + 22 + 39 + 34 + 3 = 387 => % 100 = 87
    let (table, mir_o2) = verify_six_way_parity("serde_subset", &src, &rustc_src, 87);

    assert!(table.cold.query_crate_attr(CrateAttrQuery::NoStd));
    assert_eq!(
        table.cold.lang_item(LangItem::Sized).map(|s| table.symbols.resolve(s)),
        Some("CoreSized")
    );
    assert!(
        !table.cold.pools().async_machines.is_empty(),
        "serde_subset must compile async state machines"
    );
    assert!(
        !table.cold.pools().vtable_specs.is_empty() && !mir_o2.vtables.is_empty(),
        "serde_subset must compile dyn WriteSink vtables"
    );
    assert!(
        table
            .trait_impls
            .iter()
            .any(|ti| table.symbols.resolve(ti.trait_name) == "Serialize"),
        "derived Serialize impl must be present in AstTable"
    );
    assert!(
        table
            .trait_impls
            .iter()
            .any(|ti| table.symbols.resolve(ti.trait_name) == "Deserialize"),
        "derived Deserialize impl must be present in AstTable"
    );
}

#[test]
fn test_phase_b_out_of_process_ruxts01_rpc_and_rux_tiny_plugin_exe() {
    let _lock = ENV_RPC_LOCK.lock().unwrap();
    let guard = TempDirGuard::new("rpc");

    // 1. Compile a tiny zero-CRT RUXTS01 helper binary using Rux itself and verify its compact PE size.
    let rux_helper_src = r#"
#![no_std]
fn write_u32_le(buf: &mut [u8; 34], off: usize, v: u32) {
    buf[off] = (v & 0xFF) as u8;
    buf[off + 1] = ((v >> 8) & 0xFF) as u8;
    buf[off + 2] = ((v >> 16) & 0xFF) as u8;
    buf[off + 3] = ((v >> 24) & 0xFF) as u8;
}

fn main() -> i32 {
    let mut frame: [u8; 34] = [0u8; 34];
    // Magic: "RUXTS01\0"
    frame[0] = 82; frame[1] = 85; frame[2] = 88; frame[3] = 84;
    frame[4] = 83; frame[5] = 48; frame[6] = 49; frame[7] = 0;
    // token_count = 1, string_bytes = 0
    write_u32_le(&mut frame, 8, 1);
    write_u32_le(&mut frame, 12, 0);
    // Punct ';' (kind=2, flags=0, payload_a=';')
    frame[16] = 2;
    write_u32_le(&mut frame, 26, 59);
    (frame[0] as i32) + (frame[8] as i32) + (frame[16] as i32) + (frame[26] as i32) - 100
}
"#;
    let (_, _, helper_mir) = compile_checked("rux_tiny_ruxts01_helper", rux_helper_src);
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&helper_mir, TargetTriple::X86_64Windows, OptLevel::O2)
                .expect("link tiny RUXTS01 helper PE");
        let pe_bin = emit_binary(&pe_img, 0, 0).expect("emit tiny RUXTS01 helper PE");
        assert!(
            pe_bin.bytes.len() <= 3584,
            "tiny Rux zero-CRT helper PE should stay compact (<= 3584 B), got {} B",
            pe_bin.bytes.len()
        );
        let helper_exe = guard.path.join("rux_tiny_helper.exe");
        write_binary_to_file(&pe_bin, &helper_exe).expect("write helper exe");
        let out = Command::new(&helper_exe).output().expect("run helper exe");
        assert_eq!(out.status.code(), Some(82 + 1 + 2 + 59 - 100));
    }

    // 2. Compile an out-of-process stdin/stdout RUXTS01 plugin binary that derives `WireTag`
    //    on any struct and transforms `#[stamp_tag]` functions end-to-end.
    let plugin_rs = guard.path.join("wire_tag_plugin.rs");
    let plugin_exe = guard.path.join(if cfg!(windows) {
        "wire_tag_plugin.exe"
    } else {
        "wire_tag_plugin"
    });
    let plugin_src = r#"
use std::io::{Read, Write};

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn push_ident(recs: &mut Vec<u8>, strs: &mut Vec<u8>, s: &str) {
    let off = strs.len() as u32;
    let len = s.len() as u32;
    strs.extend_from_slice(s.as_bytes());
    recs.push(1);
    recs.push(0);
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&off.to_le_bytes());
    recs.extend_from_slice(&len.to_le_bytes());
}

fn push_punct(recs: &mut Vec<u8>, ch: char, joint: bool) {
    recs.push(2);
    recs.push(if joint { 1 } else { 0 });
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&(ch as u32).to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
}

fn push_lit_int(recs: &mut Vec<u8>, strs: &mut Vec<u8>, s: &str) {
    let off = strs.len() as u32;
    let len = s.len() as u32;
    strs.extend_from_slice(s.as_bytes());
    recs.push(3);
    recs.push(0);
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&off.to_le_bytes());
    recs.extend_from_slice(&len.to_le_bytes());
}

fn push_group(recs: &mut Vec<u8>, delim: u8, child_count: u32) {
    recs.push(0);
    recs.push(delim);
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
    recs.extend_from_slice(&child_count.to_le_bytes());
    recs.extend_from_slice(&0u32.to_le_bytes());
}

fn main() {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf).unwrap();
    assert_eq!(&buf[0..8], b"RUXTS01\0");
    let count = read_u32(&buf, 8) as usize;
    let str_len = read_u32(&buf, 12) as usize;
    let rec_base = 16;
    let str_base = rec_base + count * 18;
    let str_tbl = std::str::from_utf8(&buf[str_base..str_base + str_len]).unwrap();

    // Extract struct name following `struct` keyword.
    let mut struct_name = "Unknown".to_string();
    for idx in 0..count {
        let r = &buf[rec_base + idx * 18..rec_base + (idx + 1) * 18];
        if r[0] == 1 {
            let off = read_u32(r, 10) as usize;
            let len = read_u32(r, 14) as usize;
            let lex = &str_tbl[off..off + len];
            if lex == "struct" && idx + 1 < count {
                let nr = &buf[rec_base + (idx + 1) * 18..rec_base + (idx + 2) * 18];
                let noff = read_u32(nr, 10) as usize;
                let nlen = read_u32(nr, 14) as usize;
                struct_name = str_tbl[noff..noff + nlen].to_string();
                break;
            }
        }
    }

    // Emit: `impl WireTag for <struct_name> { fn wire_tag(&self) -> i32 { let bonus = 7; bonus + 35 } }`
    let mut recs = Vec::new();
    let mut strs = Vec::new();
    push_ident(&mut recs, &mut strs, "impl");
    push_ident(&mut recs, &mut strs, "WireTag");
    push_ident(&mut recs, &mut strs, "for");
    push_ident(&mut recs, &mut strs, &struct_name);
    push_group(&mut recs, 1, 7); // `{ ... }`
    push_ident(&mut recs, &mut strs, "fn");
    push_ident(&mut recs, &mut strs, "wire_tag");
    push_group(&mut recs, 0, 2); // `(&self)`
    push_punct(&mut recs, '&', false);
    push_ident(&mut recs, &mut strs, "self");
    push_punct(&mut recs, '-', true);
    push_punct(&mut recs, '>', false);
    push_ident(&mut recs, &mut strs, "i32");
    push_group(&mut recs, 1, 8); // `{ let bonus = 7; bonus + 35 }`
    push_ident(&mut recs, &mut strs, "let");
    push_ident(&mut recs, &mut strs, "bonus");
    push_punct(&mut recs, '=', false);
    push_lit_int(&mut recs, &mut strs, "7");
    push_punct(&mut recs, ';', false);
    push_ident(&mut recs, &mut strs, "bonus");
    push_punct(&mut recs, '+', false);
    push_lit_int(&mut recs, &mut strs, "35");

    let out_count = (recs.len() / 18) as u32;
    let out_str_len = strs.len() as u32;
    let mut out = Vec::with_capacity(16 + recs.len() + strs.len());
    out.extend_from_slice(b"RUXTS01\0");
    out.extend_from_slice(&out_count.to_le_bytes());
    out.extend_from_slice(&out_str_len.to_le_bytes());
    out.extend_from_slice(&recs);
    out.extend_from_slice(&strs);
    std::io::stdout().write_all(&out).unwrap();
}
"#;
    fs::write(&plugin_rs, plugin_src).expect("write wire_tag_plugin.rs");
    let rustc = option_env!("RUSTC").unwrap_or("rustc");
    let st = Command::new(rustc)
        .args([
            "--edition=2021",
            "-O",
            plugin_rs.to_str().unwrap(),
            "-o",
            plugin_exe.to_str().unwrap(),
        ])
        .status()
        .expect("compile wire_tag_plugin");
    assert!(st.success(), "rustc failed compiling wire_tag_plugin");

    // Verify direct RUXTS01 RPC call via invoke_proc_macro_process.
    let probe_in = TokenStream::from_source("struct SensorFrame { id: i32 }").unwrap();
    let probe_out = invoke_proc_macro_process(&plugin_exe, &probe_in).expect("RPC call");
    let wire_roundtrip = decode_ruxts01(&encode_ruxts01(&probe_out)).expect("roundtrip wire");
    assert!(wire_roundtrip
        .to_source_string()
        .contains("impl WireTag for SensorFrame"));

    // Wire `RUX_PROC_MACRO_WIRETAG` into full Rux `PodParser::parse_module` -> 6-way execution!
    let mut env_guard = EnvVarGuard::new();
    env_guard.set("RUX_PROC_MACRO_WIRETAG", &plugin_exe);
    assert_eq!(
        resolve_proc_macro_plugin_exe("WireTag").as_deref(),
        Some(plugin_exe.as_path())
    );

    let rux_rpc_src = r#"
trait WireTag {
    fn wire_tag(&self) -> i32;
}

#[derive(WireTag)]
struct TelemetryUnit {
    code: i32,
}

fn main() -> i32 {
    let bonus = 100;
    let u = TelemetryUnit { code: 5 };
    let tag = u.wire_tag();
    let total = bonus + tag + u.code;
    println!("rpc_tag={} total={}", tag, total);
    total % 100
}
"#;

    let rustc_rpc_src = r#"
#![allow(unused)]
trait WireTag {
    fn wire_tag(&self) -> i32;
}
struct TelemetryUnit {
    code: i32,
}
impl WireTag for TelemetryUnit {
    fn wire_tag(&self) -> i32 {
        let bonus = 7;
        bonus + 35
    }
}
fn __rux_entry() -> i32 {
    let bonus = 100;
    let u = TelemetryUnit { code: 5 };
    let tag = u.wire_tag();
    let total = bonus + tag + u.code;
    println!("rpc_tag={} total={}", tag, total);
    total % 100
}
fn main() { std::process::exit(__rux_entry()); }
"#;
    // Notice `let bonus = 100` in caller must NOT be shadowed by `let bonus = 7` inside `wire_tag`
    // because RUXTS01 hygiene isolates synthesized bindings (`bonus__hyg_*`).
    verify_six_way_parity("ruxts01_out_of_proc_derive", rux_rpc_src, rustc_rpc_src, 47);
}

#[test]
fn test_phase_b_zero_bloat_plain_module() {
    let plain_src = r#"
struct Counter {
    val: i32,
}

impl Counter {
    fn step(&mut self, delta: i32) -> i32 {
        self.val += delta;
        self.val
    }
}

fn main() -> i32 {
    let mut c = Counter { val: 10 };
    let r = c.step(32);
    println!("plain={}", r);
    r
}
"#;
    let (table, _mir_o0, mir_o2) = compile_checked("plain_zero_bloat", plain_src);
    let pools = table.cold.pools();
    assert!(
        pools.proc_macro_defs.is_empty(),
        "plain module must pay 0 proc_macro_defs allocations, got {}",
        pools.proc_macro_defs.len()
    );
    assert!(
        pools.async_machines.is_empty(),
        "plain module must pay 0 async_machines allocations, got {}",
        pools.async_machines.len()
    );
    assert!(
        pools.vtable_specs.is_empty(),
        "plain module must pay 0 vtable_specs allocations, got {}",
        pools.vtable_specs.len()
    );
    assert!(
        mir_o2.vtables.is_empty(),
        "plain module must pay 0 MirModule vtables, got {}",
        mir_o2.vtables.len()
    );

    let (ret, out, audit) = MirVm::execute_audited(&mir_o2, &[]).expect("execute plain");
    assert_eq!(ret, 42);
    assert_eq!(out, "plain=42\n");
    assert_eq!(audit.live_allocs, 0);
}
