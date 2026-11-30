//! # Rux End-to-End Pipeline Verification Suite
//!
//! Validates:
//! 1. 16B `#[repr(C)]` POD AST zero-deserialization OS `mmap` round-trip equivalence;
//! 2. 8-thread lock-free `ConcurrentPodArena` + `ThreadLocalSlab(64)` allocation;
//! 3. Polonius NLL last-use release + `BitSet256` field-level disjoint mutable borrows;
//! 4. On-demand target compilation (`OptLevel::O2` MIR folding/DCE, linear-scan RegAlloc, and 64-bit ICF);
//! 5. Inter-procedural calls, recursion, `struct` fields, fixed-size arrays, and native signed `print`/`println`
//!    across `MirVm`, host W^X `JitExecutor`, `Arm64VerifierVm` (including stdout capture), and standalone OS binaries;
//! 6. 56B resident signature incremental watermark database Early Cutoff and live `rux lsp` stdio session.

use std::io::Cursor;
use std::sync::Arc;
use std::thread;

use rux::core::hash::sha256;
use rux::core::mmap::MmapAstView;
use rux::core::pod_ast::ExprView;
use rux::core::slab_arena::{ArenaPhase, ConcurrentPodArena};
use rux::core::{ExprId, OptLevel, Span, StmtId, TargetTriple, TypeId};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::isa::emit_function_object;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::SemaAnalyzer;
use rux::service::{IncrementalDatabase, JsonVal, LspServer};
use rux::syntax::PodParser;

#[test]
fn test_pod_ast_zero_serde_os_mmap_and_lock_free_slab() {
    let src = r#"
        struct Pair { a: i32, b: i32 }
        fn calc(x: i32, y: i32) -> i32 {
            let p: Pair = Pair { a: x, b: y };
            return p.a * p.b + 9;
        }
    "#;
    let table = PodParser::parse_module(src).unwrap();
    let (expr_cnt, stmt_cnt, _) = table.pod.footprint();
    let snap_path = std::env::temp_dir().join("rux_pod_mmap.ruxast");
    let view = MmapAstView::write_and_map(&table.pod, &snap_path).unwrap();

    for i in 0..expr_cnt {
        let id = ExprId(i as u32);
        assert_eq!(view.get_expr(id), table.pod.expr_node(id));
    }
    for i in 0..stmt_cnt {
        let sid = StmtId(i as u32);
        assert_eq!(view.get_stmt(sid), table.pod.stmt_node(sid).map(|(v, _)| v));
    }
    drop(view);
    let _ = std::fs::remove_file(&snap_path);

    let arena = Arc::new(ConcurrentPodArena::with_prewarmed_chunks(2));
    let mut handles = Vec::new();
    for t in 0..8 {
        let a = Arc::clone(&arena);
        handles.push(thread::spawn(move || {
            let mut slab = a.thread_slab();
            let mut out = Vec::new();
            for i in 0..512 {
                let v = t * 1000 + i;
                let id = slab.alloc_expr(ExprView::IntLit(v), Span::new(0, 4));
                out.push((id, v));
            }
            out
        }));
    }
    let mut pairs = Vec::new();
    for h in handles {
        pairs.extend(h.join().unwrap());
    }
    arena.seal_for_reading();
    assert_eq!(arena.current_phase(), ArenaPhase::ReadPhase);
    for (id, v) in pairs {
        assert_eq!(arena.get_expr(id), ExprView::IntLit(v));
    }
}

#[test]
fn test_polonius_nll_split_field_borrows_and_violation_detection() {
    let ok_src = r#"
        struct Vec3 { x: i32, y: i32, z: i32 }
        fn ok_fn() -> i32 {
            let mut v: Vec3 = Vec3 { x: 1, y: 2, z: 3 };
            let rx: &mut i32 = &mut v.x;
            let ry: &mut i32 = &mut v.y;
            *rx = 10;
            *ry = 20;
            // NLL automatically releases rx/ry after their last dereference, allowing full struct access.
            return v.x + v.y + v.z;
        }
    "#;
    let ok_tbl = PodParser::parse_module(ok_src).unwrap();
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(ok_rep.is_ok(), "Expected OK, got {:?}", ok_rep.diagnostics);
    assert_eq!(ok_rep.split_field_loans, 2);

    let err_src = r#"
        struct Vec2 { x: i32, y: i32 }
        fn bad_fn() -> i32 {
            let mut v: Vec2 = Vec2 { x: 1, y: 2 };
            let r1: &mut i32 = &mut v.x;
            let r2: &mut i32 = &mut v.x;
            return *r1 + *r2;
        }
    "#;
    let err_tbl = PodParser::parse_module(err_src).unwrap();
    let err_rep = SemaAnalyzer::analyze(&err_tbl);
    assert!(err_rep.diagnostics.iter().any(|d| d.code == "E0499"));
}

#[test]
fn test_icf_folding_and_nist_sha256_vector() {
    let digest_hex: String = sha256(b"abc").iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        digest_hex,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let src = "fn lerp<T>(a: T, b: T) -> T { return a + b * 2; }";
    let tbl = PodParser::parse_module(src).unwrap();
    let f = &tbl.functions[0];
    let m1 = MirLowerer::lower_function(&tbl, f, TypeId::I32, OptLevel::O2);
    let m2 = MirLowerer::lower_function(&tbl, f, TypeId::I64, OptLevel::O2);
    let o1 = emit_function_object(&m1, TargetTriple::X86_64Windows, OptLevel::O2);
    let o2 = emit_function_object(&m2, TargetTriple::X86_64Windows, OptLevel::O2);
    let (_, offsets, icf) = StaticLinker::fold_identical_objects(&[o1, o2], 16);
    assert_eq!(icf.total_functions, 2);
    assert_eq!(icf.unique_functions, 1);
    assert_eq!(icf.folded_functions, 1);
    assert_eq!(offsets["lerp$mono_i32"], offsets["lerp$mono_i64"]);
}

#[test]
fn test_full_pipeline_4_targets_native_exe_stdout_jit_arm64_and_lsp() {
    let src = r#"
        struct Vec3 {
            x: i32,
            y: i32,
            z: i32,
        }

        fn fib_rec(n: i32) -> i32 {
            if n <= 1 {
                return n;
            } else {
                return fib_rec(n - 1) + fib_rec(n - 2);
            }
        }

        fn combine4(a: i32, b: i32, c: i32, d: i32) -> i32 {
            return a + b + c + d;
        }

        fn main(n: i32, scale: i32) -> i32 {
            let mut v: Vec3 = Vec3 { x: 0, y: 0, z: 7 };
            let rx: &mut i32 = &mut v.x;
            let ry: &mut i32 = &mut v.y;
            *rx = fib_rec(n);
            *ry = scale * 5;

            let mut arr: [i32; 4] = [2, 4, 6, 8];
            let mut i: i32 = 0;
            let mut sum: i32 = 0;
            while i < 4 {
                sum = sum + arr[i];
                i = i + 1;
            }

            let neg: i32 = -42;
            let total: i32 = combine4(v.x, v.y, v.z, sum);
            println!("fib={}", v.x);
            println!("neg={}", neg);
            println!("total={}", total);
            return total;
        }
    "#;

    let table = PodParser::parse_module(src).unwrap();
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "Sema errors: {:?}", sema.diagnostics);

    let mir_mod = MirLowerer::lower_module(&table, OptLevel::O2);
    let expected_out = "fib=55\nneg=-42\ntotal=102\n";

    // 1. Reference MIR VM check
    let (vm_ret, vm_out) = MirVm::execute(&mir_mod, &[10, 4]);
    assert_eq!(vm_ret, 102);
    assert_eq!(vm_out, expected_out);

    // 2. Host physical CPU W^X JIT execution + stdout capture
    let jit_img =
        StaticLinker::link_host_jit(&mir_mod, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, jit_out, _) = JitExecutor::execute(&jit_img, 10, 4).unwrap();
    assert_eq!(jit_ret, 102);
    assert_eq!(jit_out, expected_out);

    // 3. AArch64 standalone linked image + bit-accurate verifier VM with Linux `svc #0` stdout check
    let arm_img =
        StaticLinker::link_standalone(&mir_mod, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (arm_ret, arm_out) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 10, 4).unwrap();
    assert_eq!(arm_ret, 102);
    assert_eq!(arm_out, expected_out);

    // 4. All 4 OS binary containers + live Windows PE32+ child-process execution
    for target in TargetTriple::ALL {
        let img = StaticLinker::link_standalone(&mir_mod, target, OptLevel::O2).unwrap();
        let bin = emit_binary(&img, 10, 4).unwrap();
        match target {
            TargetTriple::X86_64Windows => {
                assert_eq!(&bin.bytes[0..2], b"MZ");
                #[cfg(windows)]
                {
                    let exe_path = std::env::temp_dir().join("rux_axiom_e2e.exe");
                    write_binary_to_file(&bin, &exe_path).unwrap();
                    let proc_out = std::process::Command::new(&exe_path)
                        .output()
                        .expect("Run emitted Windows PE32+");
                    assert_eq!(proc_out.status.code(), Some(102));
                    assert_eq!(String::from_utf8_lossy(&proc_out.stdout), expected_out);
                    let _ = std::fs::remove_file(&exe_path);
                }
            }
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
                assert_eq!(&bin.bytes[0..4], b"\x7FELF");
            }
            TargetTriple::AArch64MacOS => {
                assert_eq!(
                    u32::from_le_bytes([bin.bytes[0], bin.bytes[1], bin.bytes[2], bin.bytes[3]]),
                    0xFEED_FACF
                );
            }
        }
    }

    // 5. Incremental watermark database Early Cutoff verification
    let mut db = IncrementalDatabase::with_memory_budget(32 * 1024);
    for i in 0..30 {
        let m = format!("m_{}", i);
        let s = format!("fn {}(x: i32) -> i32 {{ return x * {} + 3; }}", m, i + 1);
        db.set_module_source(&m, &s).unwrap();
        let _ = db
            .query_linked_image(&m, TargetTriple::X86_64Linux, OptLevel::O2)
            .unwrap();
    }
    assert!(db.memory_report().total_resident_bytes <= 32 * 1024);
    let changed = db
        .set_module_source(
            "m_0",
            "// Comment-only edit\nfn m_0(x: i32) -> i32 { return x * 1 + 3; }",
        )
        .unwrap();
    assert!(!changed);
    assert_eq!(db.metrics().early_cutoffs, 1);

    // 6. Zero-dependency LSP server stdio session check on `.rs` URI
    let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    let open = format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///e2e.rs","text":{}}}}}}}"#,
        JsonVal::Str(src.to_string()).to_json_string()
    );
    let hover = r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///e2e.rs"},"position":{"line":7,"character":12}}}"#;
    let exit = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    let wire = format!(
        "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
        init.len(),
        init,
        open.len(),
        open,
        hover.len(),
        hover,
        exit.len(),
        exit
    );

    let mut rdr = Cursor::new(wire.clone().into_bytes());
    let mut resp_buf = Vec::new();
    let mut lsp = LspServer::new();
    lsp.run_session(&mut rdr, &mut resp_buf).unwrap();
    let resp_str = String::from_utf8(resp_buf).unwrap();
    assert!(resp_str.contains("fib_rec"));

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rux"))
        .arg("lsp")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(wire.as_bytes())
            .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("fib_rec"));
}
