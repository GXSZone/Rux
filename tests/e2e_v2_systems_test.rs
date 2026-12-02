//! # Rux Systems Capabilities & Golden Parity Verification Suite
//!
//! Covers all four major compiler evolutions:
//! 1. **4-Way Deterministic Differential Fuzzing (`verify`)**:
//!    `MirVm(O0) == MirVm(O2) == Host JIT(O2) == Arm64VerifierVm(AArch64 O2)` across high-spill random programs.
//! 2. **Algebraic Data Types (`enum` + Exhaustive `match` `E0004`) & Packed `&[u8]` Byte Slices**:
//!    Compile-time exhaustiveness diagnostics + full execution of `samples/self_lexer.rs`.
//! 3. **Multi-Module Project DAG Parallel Parsing, `interface_hash` Salsa Early Cutoff & Cross-File LSP**:
//!    Parallel `std::thread::scope` module parsing, zero-recompile downstream cutoff on body-only edits,
//!    and cross-document `textDocument/definition` + `textDocument/hover`.
//! 4. **Zero-Libc Native OS Runtime & Dynamic CLI Argument Parsing**:
//!    Standalone native `.exe` dynamic `GetCommandLineA` signed integer CLI overrides plus zero-CRT
//!    `fs_write`, `fs_size`, `fs_read_byte`, and `os_alloc_page` syscalls/IAT calls.

use std::fs;
use std::io::Cursor;

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer, MirVm};
use rux::sema::{DiagnosticRenderer, SemaAnalyzer};
use rux::service::{IncrementalDatabase, JsonVal, LspServer};
use rux::syntax::PodParser;
use rux::verify::{DifferentialFuzzer, FuzzConfig};

#[test]
fn test_1_four_way_differential_fuzzing_engine() {
    let report = DifferentialFuzzer::run_suite(FuzzConfig {
        cases: 80,
        seed: 0x2026_1130_5A45_524F,
    })
    .expect("4-way differential fuzzing must pass with 100% semantic equivalence");

    assert_eq!(report.cases_run, 80);
    assert!(report.total_mir_insts_o0 >= report.total_mir_insts_o2);
    assert!(report.total_x86_bytes > 0);
    assert!(report.total_arm64_bytes > 0);
    assert!(report.spill_functions_exercised > 0);
}

#[test]
fn test_2_algebraic_enums_exhaustive_match_and_self_hosting_lexer() {
    // 2a. Non-exhaustive enum match must trigger compile-time error E0004
    let non_exhaustive_src = r#"
        enum Shape {
            Circle(i32),
            Rect(i32, i32),
            Empty,
        }
        fn area(s: Shape) -> i32 {
            let res: i32 = match s {
                Shape::Circle(r) => r * r * 3,
                Shape::Rect(w, h) => w * h,
            };
            return res;
        }
    "#;
    let bad_tbl = PodParser::parse_module(non_exhaustive_src).unwrap();
    let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0004"),
        "Expected E0004 non-exhaustive match diagnostic, got {:?}",
        bad_rep.diagnostics
    );

    // 2b. Self-hosting lexical scanner (`samples/self_lexer.rs`) 4-way execution equivalence
    let lexer_src = fs::read_to_string("samples/self_lexer.rs").expect("Read samples/self_lexer.rs");
    let tbl = PodParser::parse_module(&lexer_src).expect("Parse self_lexer.rs");
    let sema = SemaAnalyzer::analyze(&tbl);
    assert!(sema.is_ok(), "Sema errors in self_lexer.rs: {:?}", sema.diagnostics);

    let mir_o2 = MirLowerer::lower_module(&tbl, OptLevel::O2);
    let (vm_ret, vm_out) = MirVm::execute(&mir_o2, &[0, 0]);

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_ret, vm_ret);
    assert_eq!(jit_out, vm_out);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (arm_ret, arm_out) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap();
    assert_eq!(arm_ret, vm_ret);
    assert_eq!(arm_out, vm_out);
    assert!(vm_out.contains("Tokens scanned: 10"));
}

#[test]
fn test_3_multi_module_dag_parallel_parse_cross_module_cutoff_and_lsp() {
    let math_v1 = r#"
        fn scale_add(x: i32, y: i32) -> i32 {
            return x * 3 + y;
        }
    "#;
    let util_v1 = r#"
        fn clamp_pos(v: i32) -> i32 {
            if v < 0 {
                return 0;
            } else {
                return v + 5;
            }
        }
    "#;
    let app_main = r#"
        mod math;
        use util::clamp_pos;

        fn main(a: i32, b: i32) -> i32 {
            let raw: i32 = math::scale_add(a, b);
            return clamp_pos(raw);
        }
    "#;

    let mut db = IncrementalDatabase::new();
    db.set_sources_parallel(&[("math", math_v1), ("util", util_v1), ("main", app_main)]);
    assert!(db.metrics().parallel_parses >= 3);

    let img_v1 = db
        .query_project_linked_image("main", TargetTriple::AArch64Linux, OptLevel::O2)
        .expect("Link multi-module project v1");
    let ret_v1 = Arm64VerifierVm::execute_at(&img_v1.code, img_v1.entry_offset, 10, 4).unwrap();
    // scale_add(10, 4) = 34 -> clamp_pos(34) = 39
    assert_eq!(ret_v1, 39);

    // Body-only edit in `math`: signature `(x: i32, y: i32) -> i32` is unchanged (`interface_hash` invariant!),
    // so `main` and `util` must hit cross-module Salsa Early Cutoff without recompiling!
    let math_v2 = r#"
        fn scale_add(x: i32, y: i32) -> i32 {
            return x * 10 + y;
        }
    "#;
    db.set_module_source("math", math_v2).unwrap();
    let img_v2 = db
        .query_project_linked_image("main", TargetTriple::AArch64Linux, OptLevel::O2)
        .expect("Incremental re-link after body-only upstream edit");
    let ret_v2 = Arm64VerifierVm::execute_at(&img_v2.code, img_v2.entry_offset, 10, 4).unwrap();
    // scale_add(10, 4) = 104 -> clamp_pos(104) = 109
    assert_eq!(ret_v2, 109);
    assert!(
        db.metrics().cross_module_cutoffs >= 1,
        "Expected downstream module `main` to hit cross-module interface_hash early cutoff, got {:?}",
        db.metrics()
    );

    // Cross-document LSP Go-to-Definition & Hover from `file:///ws/src/main.rs` into `file:///ws/src/math/mod.rs`
    let lsp_math = "pub fn scale_add(x: i32, y: i32) -> i32 {\n    return x * 10 + y;\n}\n";
    let lsp_main = "mod math;\nfn main(a: i32, b: i32) -> i32 {\n    return math::scale_add(a, b);\n}\n";

    let msgs = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#.to_string(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///ws/src/math/mod.rs","text":{}}}}}}}"#,
            JsonVal::Str(lsp_math.to_string()).to_json_string()
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///ws/src/main.rs","text":{}}}}}}}"#,
            JsonVal::Str(lsp_main.to_string()).to_json_string()
        ),
        // Line 2, col 18 is inside `scale_add` of `math::scale_add(a, b)`
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///ws/src/main.rs"},"position":{"line":2,"character":18}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///ws/src/main.rs"},"position":{"line":2,"character":18}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"exit"}"#.to_string(),
    ];

    let mut wire = String::new();
    for m in &msgs {
        wire.push_str(&format!("Content-Length: {}\r\n\r\n{}", m.len(), m));
    }
    let mut rdr = Cursor::new(wire.into_bytes());
    let mut out_buf = Vec::new();
    let mut lsp = LspServer::new();
    lsp.run_session(&mut rdr, &mut out_buf).unwrap();
    let lsp_resp = String::from_utf8(out_buf).unwrap();
    assert!(
        lsp_resp.contains("file:///ws/src/math/mod.rs"),
        "Expected cross-file Go-to-Definition target `file:///ws/src/math/mod.rs`, got:\n{}",
        lsp_resp
    );
    assert!(
        lsp_resp.contains("scale_add"),
        "Expected cross-file Hover signature for `scale_add`, got:\n{}",
        lsp_resp
    );
}

#[test]
fn test_4_zero_libc_native_os_syscalls_and_dynamic_cli_args() {
    let tmp_file = std::env::temp_dir().join("rux_sys_io_probe.txt");
    let tmp_path_escaped = tmp_file.to_string_lossy().replace('\\', "/");
    let _ = fs::remove_file(&tmp_file);

    let sys_src = format!(
        r#"
        fn main(a: i32, b: i32) -> i32 {{
            let written: i32 = fs_write("{}", "RuxIO!");
            let fsize: i32 = fs_size("{}");
            let ch_o: i32 = fs_read_byte("{}", 4);
            let page: i32 = os_alloc_page(1024);
            let page_kb: i32 = page / 1024;
            // written=6, fsize=6, ch_o='O'(79), page_kb=4 => base = 6 + 6 + 79 + 4 = 95
            return written + fsize + ch_o + page_kb + a + b;
        }}
        "#,
        tmp_path_escaped, tmp_path_escaped, tmp_path_escaped
    );

    let tbl = PodParser::parse_module(&sys_src).expect("Parse sys_src");
    let sema = SemaAnalyzer::analyze(&tbl);
    assert!(sema.is_ok(), "Sema errors: {:?}", sema.diagnostics);
    let mir = MirLowerer::lower_module(&tbl, OptLevel::O2);

    // 1. MirVm & Host JIT check
    let (vm_ret, _) = MirVm::execute(&mir, &[10, 3]);
    assert_eq!(vm_ret, 108); // 95 + 10 + 3 = 108
    let _ = fs::remove_file(&tmp_file);

    let jit_img =
        StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, _, _) = JitExecutor::execute(&jit_img, 10, 3).unwrap();
    assert_eq!(jit_ret, 108);
    assert_eq!(fs::read_to_string(&tmp_file).unwrap(), "RuxIO!");
    let _ = fs::remove_file(&tmp_file);

    // 2. Emit all 4 standalone OS binaries (verifying Linux/macOS syscall & Win64 IAT generation)
    for target in TargetTriple::ALL {
        let img = StaticLinker::link_standalone(&mir, target, OptLevel::O2).unwrap();
        let bin = emit_binary(&img, 10, 3).unwrap();
        assert!(!bin.bytes.is_empty());

        #[cfg(windows)]
        if target == TargetTriple::X86_64Windows {
            let exe_path = std::env::temp_dir().join("rux_sys_cli_test.exe");
            write_binary_to_file(&bin, &exe_path).unwrap();

            // Run 1: No CLI args -> falls back to compile-time defaults (10, 3) => exit code 108
            let out_default = std::process::Command::new(&exe_path)
                .output()
                .expect("Execute standalone PE32+ without CLI args");
            assert_eq!(out_default.status.code(), Some(108));
            assert_eq!(fs::read_to_string(&tmp_file).unwrap(), "RuxIO!");

            // Run 2: Dynamic signed CLI args `30 -7` => 95 + 30 - 7 = 118
            let _ = fs::remove_file(&tmp_file);
            let out_cli = std::process::Command::new(&exe_path)
                .arg("30")
                .arg("-7")
                .output()
                .expect("Execute standalone PE32+ with dynamic CLI args");
            assert_eq!(out_cli.status.code(), Some(118));
            assert_eq!(fs::read_to_string(&tmp_file).unwrap(), "RuxIO!");

            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&tmp_file);
        }
    }
}

#[test]
fn test_5_causal_diagnostics_lsp_quickfix_and_super_optimizer() {
    // 5a. Polonius 3-point causal borrow chain ([1] loan origin -> [2] conflict -> [3] NLL release)
    let causal_src = r#"struct Vec2 { x: i32, y: i32 }
fn bad_borrow() -> i32 {
    let mut v: Vec2 = Vec2 { x: 1, y: 2 };
    let rx: &mut i32 = &mut v.x;
    v.x = 99;
    *rx = 10;
    return v.x;
}
"#;
    let c_tbl = PodParser::parse_module(causal_src).unwrap();
    let c_rep = SemaAnalyzer::analyze(&c_tbl);
    let e506 = c_rep
        .diagnostics
        .iter()
        .find(|d| d.code == "E0506")
        .expect("Expected E0506 causal conflict");
    assert_eq!(
        e506.labels.len(),
        3,
        "Expected 3 causal spans (origin, conflict, NLL release), got {:?}",
        e506.labels
    );
    let rendered = DiagnosticRenderer::render_sema("src/causal.rs", causal_src, e506);
    assert!(rendered.contains("--> src/causal.rs:"));
    assert!(rendered.contains("[1] mutable (`&mut`) borrow originates here"));
    assert!(rendered.contains("[2] conflicting field mutation occurs here"));
    assert!(rendered.contains("[3] borrow held by `rx` stays live until its last NLL use here"));
    assert!(rendered.contains("= help: Polonius NLL automatically releases `rx`"));

    // 5b. Damerau-Levenshtein typo suggestions & CodeFix generation
    let typo_src = r#"
        fn scale_add(x: i32, y: i32) -> i32 {
            let total: i32 = x + y;
            return totla;
        }
        fn caller() -> i32 {
            return scale_ad(3, 4);
        }
    "#;
    let t_tbl = PodParser::parse_module(typo_src).unwrap();
    let t_rep = SemaAnalyzer::analyze(&t_tbl);
    assert!(t_rep
        .diagnostics
        .iter()
        .any(|d| d.code == "E0425" && d.help.as_deref() == Some("did you mean local variable `total`?")));
    assert!(t_rep
        .diagnostics
        .iter()
        .any(|d| d.code == "E0425" && d.help.as_deref() == Some("did you mean function `scale_add`?")));

    // 5c. LSP `textDocument/codeAction` QuickFix for non-exhaustive `match` (`E0004`)
    let match_src = "enum Mode { Fast(i32), Safe }\nfn pick(m: Mode) -> i32 {\n    return match m { Mode::Fast(v) => v };\n}\n";
    let msgs = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#.to_string(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///ws/src/fix.rs","text":{}}}}}}}"#,
            JsonVal::Str(match_src.to_string()).to_json_string()
        ),
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///ws/src/fix.rs"},"range":{"start":{"line":2,"character":11},"end":{"line":2,"character":20}}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"exit"}"#.to_string(),
    ];
    let mut wire = String::new();
    for m in &msgs {
        wire.push_str(&format!("Content-Length: {}\r\n\r\n{}", m.len(), m));
    }
    let mut rdr = Cursor::new(wire.into_bytes());
    let mut out_buf = Vec::new();
    let mut lsp = LspServer::new();
    lsp.run_session(&mut rdr, &mut out_buf).unwrap();
    let resp = String::from_utf8(out_buf).unwrap();
    assert!(
        resp.contains("quickfix") && resp.contains("Mode::Safe => 0,"),
        "Expected LSP QuickFix inserting `Mode::Safe => 0,`, got:\n{}",
        resp
    );

    // 5d. Super-Optimizer: Compile-Time Pure Function Evaluation (CTFE) + Leaf Inlining + Branch Fusion
    let ctfe_src = r#"
        fn fib_pure(n: i32) -> i32 {
            if n <= 1 {
                return n;
            }
            return fib_pure(n - 1) + fib_pure(n - 2);
        }

        fn clamp_bit(x: i32) -> i32 {
            if x >= 10 && x <= 50 {
                return (x * 8) ^ 3;
            }
            return x & 15;
        }

        fn main(a: i32, b: i32) -> i32 {
            let c55: i32 = fib_pure(10);
            let dynamic: i32 = clamp_bit(a + b);
            return c55 + dynamic;
        }
    "#;
    let opt_tbl = PodParser::parse_module(ctfe_src).unwrap();
    assert!(SemaAnalyzer::analyze(&opt_tbl).is_ok());
    let mir_o2 = MirLowerer::lower_module(&opt_tbl, OptLevel::O2);
    let main_fn = &mir_o2.functions[mir_o2.entry_index];
    assert!(
        main_fn.opt_stats.const_eval_calls >= 1,
        "Expected `fib_pure(10)` to be evaluated at compile time via CTFE"
    );
    assert!(
        main_fn.opt_stats.inlined_calls >= 1,
        "Expected `clamp_bit` leaf helper to be automatically inlined into `main`"
    );
    assert!(
        !main_fn.insts.iter().any(|i| matches!(i, MirInst::Call { .. })),
        "Expected zero runtime `Call` instructions remaining in `main` after CTFE + inlining, got {:?}",
        main_fn.insts
    );

    // Verify 4-way semantic equivalence (`55 + ((12 + 8) * 8 ^ 3) = 55 + (160 ^ 3) = 55 + 163 = 218`)
    let (vm_ret, _) = MirVm::execute(&mir_o2, &[12, 8]);
    assert_eq!(vm_ret, 218);
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, _, _) = JitExecutor::execute(&jit_img, 12, 8).unwrap();
    assert_eq!(jit_ret, 218);
    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    assert_eq!(
        Arm64VerifierVm::execute_at(&arm_img.code, arm_img.entry_offset, 12, 8).unwrap(),
        218
    );
}

#[test]
fn test_6_rustc_drop_in_compatibility_and_view_borrow_superiority() {
    use rux::sema::populate_ast_view_masks;
    use std::process::Command;

    let tmp_dir = std::env::temp_dir().join("rux_rustc_parity_suite");
    let _ = fs::create_dir_all(&tmp_dir);

    // 6a. 5th-Way Official `rustc` Golden Equivalence across `.rs` samples + synthesized fuzz kernels
    let mut parity_sources: Vec<(String, String)> = vec![
        ("demo".into(), fs::read_to_string("samples/demo.rs").unwrap()),
        ("showcase".into(), fs::read_to_string("samples/showcase.rs").unwrap()),
        ("self_lexer".into(), fs::read_to_string("samples/self_lexer.rs").unwrap()),
    ];
    for fuzz_i in 0..4 {
        parity_sources.push((
            format!("fuzz_rs_{}", fuzz_i),
            DifferentialFuzzer::generate_standalone_rust(0x2026_1130_5255_5354, fuzz_i),
        ));
    }

    for (tag, rs_src) in &parity_sources {
        let rs_file = tmp_dir.join(format!("{}.rs", tag));
        fs::write(&rs_file, rs_src).unwrap();

        let mut z_tbl = PodParser::parse_module(rs_src)
            .unwrap_or_else(|e| panic!("Rux parse failed on `{}`: {:?}", tag, e));
        populate_ast_view_masks(&mut z_tbl);
        let z_sema = SemaAnalyzer::analyze(&z_tbl);
        assert!(
            z_sema.is_ok(),
            "Rux sema failed on `{}`: {:?}",
            tag,
            z_sema.diagnostics
        );

        let z_mir = MirLowerer::lower_module(&z_tbl, OptLevel::O2);
        let (_, vm_stdout) = MirVm::execute(&z_mir, &[0, 0]);

        #[cfg(windows)]
        {
            let z_img =
                StaticLinker::link_standalone(&z_mir, TargetTriple::X86_64Windows, OptLevel::O2)
                    .unwrap();
            let z_bin = emit_binary(&z_img, 0, 0).unwrap();
            let z_exe = tmp_dir.join(format!("{}_rux.exe", tag));
            write_binary_to_file(&z_bin, &z_exe).unwrap();

            let r_exe = tmp_dir.join(format!("{}_rustc.exe", tag));
            let r_comp = Command::new("rustc")
                .args(["-O", "-A", "warnings"])
                .arg(&rs_file)
                .arg("-o")
                .arg(&r_exe)
                .output()
                .expect("Invoke official `rustc`");
            assert!(
                r_comp.status.success(),
                "Official `rustc` failed compiling `{}`:\n{}",
                tag,
                String::from_utf8_lossy(&r_comp.stderr)
            );

            let z_out = Command::new(&z_exe).output().expect("Run Rux .exe");
            let r_out = Command::new(&r_exe).output().expect("Run rustc .exe");
            assert_eq!(z_out.status.code(), Some(0), "`{}` Rux exit code != 0", tag);
            assert_eq!(r_out.status.code(), Some(0), "`{}` rustc exit code != 0", tag);

            let z_stdout = String::from_utf8_lossy(&z_out.stdout).replace("\r\n", "\n");
            let r_stdout = String::from_utf8_lossy(&r_out.stdout).replace("\r\n", "\n");
            assert_eq!(
                z_stdout, r_stdout,
                "5th-Way `rustc` vs `rux` stdout mismatch on `{}`!",
                tag
            );
            assert_eq!(z_stdout, vm_stdout);

            let rustc_size = fs::metadata(&r_exe).unwrap().len();
            let rux_size = z_bin.bytes.len() as u64;
            assert!(
                rux_size <= 8192 && rustc_size > rux_size * 15,
                "Expected KB-class zero-CRT binary (`rux`={}B vs `rustc`={}B)",
                rux_size,
                rustc_size
            );
        }
    }

    // 6b. View-Mask Proof: `samples/view_borrow_killer.rs` rejected by `rustc` (`E0502`/`E0499`),
    //     safely proven & compiled into a working native executable by `rux`!
    let killer_src = fs::read_to_string("samples/view_borrow_killer.rs").unwrap();
    let mut k_tbl = PodParser::parse_module(&killer_src).unwrap();
    populate_ast_view_masks(&mut k_tbl);
    let k_sema = SemaAnalyzer::analyze(&k_tbl);
    assert!(
        k_sema.is_ok(),
        "Expected Rux View-Mask engine to accept disjoint method borrows, got {:?}",
        k_sema.diagnostics
    );
    assert_eq!(k_sema.interproc_view_borrows, 2);

    let r_killer_out = Command::new("rustc")
        .arg("--crate-type=bin")
        .arg("samples/view_borrow_killer.rs")
        .arg("-o")
        .arg(tmp_dir.join("killer_rustc_should_fail.exe"))
        .output()
        .expect("Invoke official `rustc` on view_borrow_killer.rs");
    let r_killer_stderr = String::from_utf8_lossy(&r_killer_out.stderr);
    assert!(
        !r_killer_out.status.success()
            && (r_killer_stderr.contains("E0502") || r_killer_stderr.contains("E0499")),
        "Expected official `rustc` to fail with whole-self lock-out E0502/E0499, got:\n{}",
        r_killer_stderr
    );

    let k_mir = MirLowerer::lower_module(&k_tbl, OptLevel::O2);
    let (k_ret, k_stdout) = MirVm::execute(&k_mir, &[0, 0]);
    assert_eq!(k_ret, 0);
    assert_eq!(k_stdout, "[View-Mask Borrow OK] cache = 60, hits = 3\n");

    #[cfg(windows)]
    {
        let k_img =
            StaticLinker::link_standalone(&k_mir, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        let k_bin = emit_binary(&k_img, 0, 0).unwrap();
        let k_exe = tmp_dir.join("view_borrow_killer_rux.exe");
        write_binary_to_file(&k_bin, &k_exe).unwrap();
        let k_run = Command::new(&k_exe).output().unwrap();
        assert_eq!(k_run.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&k_run.stdout).replace("\r\n", "\n"),
            "[View-Mask Borrow OK] cache = 60, hits = 3\n"
        );
    }

    // 6c. Soundness Proof: Transitive overlapping field mutation through `impl` methods MUST fail with `E0499`!
    let overlap_src = r#"
        struct Vault { secret: i32, audit_count: i32 }
        impl Vault {
            fn inner_wipe(&mut self) {
                self.secret = 0;
            }
            fn outer_dispatch(&mut self) {
                self.audit_count += 1;
                self.inner_wipe();
            }
        }
        fn main() {
            let mut v = Vault { secret: 42, audit_count: 0 };
            let r_sec: &mut i32 = &mut v.secret;
            v.outer_dispatch();
            *r_sec += 1;
        }
    "#;
    let ov_tbl = PodParser::parse_module(overlap_src).unwrap();
    let ov_rep = SemaAnalyzer::analyze(&ov_tbl);
    assert!(
        ov_rep.diagnostics.iter().any(|d| d.code == "E0499"),
        "Expected transitive View-Mask overlap on `v.secret` to report E0499, got {:?}",
        ov_rep.diagnostics
    );

    // 6d. Standard Cargo project layout (`Cargo.toml` + `src/main.rs` + `src/math/mod.rs`) CLI build & run
    let crate_dir = tmp_dir.join("sample_cargo_crate");
    let _ = fs::create_dir_all(crate_dir.join("src").join("math"));
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"sample_cargo_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        crate_dir.join("src").join("math").join("mod.rs"),
        "pub fn triple(x: i32) -> i32 { x * 3 }\n",
    )
    .unwrap();
    fs::write(
        crate_dir.join("src").join("main.rs"),
        "mod math;\nfn main() {\n    let v: i32 = math::triple(14);\n    println!(\"cargo_crate_val={}\", v);\n}\n",
    )
    .unwrap();

    let cli_run = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args(["run", crate_dir.to_str().unwrap(), "--opt"])
        .output()
        .expect("Run `rux run <cargo_crate_dir>`");
    assert!(
        cli_run.status.success(),
        "rux CLI failed on Cargo crate directory:\n{}",
        String::from_utf8_lossy(&cli_run.stderr)
    );
    assert!(String::from_utf8_lossy(&cli_run.stdout).contains("cargo_crate_val=42"));

    // 6e. 16-Bit High-Precision View-Mask (>= 8 fields) & Decoded LSP Field Hover
    let wide_src = concat!(
        "struct WideState {\n",
        "    f0: i32, f1: i32, f2: i32, f3: i32, f4: i32, f5: i32, f6: i32, f7: i32,\n",
        "    f8: i32, f9: i32, f10: i32, f11: i32, f12: i32, f13: i32,\n",
        "}\n",
        "impl WideState {\n",
        "    fn read_f12(&self) -> i32 { self.f12 }\n",
        "    fn bump_f13(&mut self, delta: i32) { self.f13 += delta; }\n",
        "}\n",
        "fn main() {\n",
        "    let mut w = WideState {\n",
        "        f0: 0, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 6, f7: 7,\n",
        "        f8: 8, f9: 9, f10: 10, f11: 11, f12: 12, f13: 13,\n",
        "    };\n",
        "    let r_f11: &mut i32 = &mut w.f11;\n",
        "    let v12: i32 = w.read_f12();\n",
        "    w.bump_f13(v12);\n",
        "    *r_f11 += 100;\n",
        "    println!(\"wide={} {}\", w.f11, w.f13);\n",
        "}\n",
    );
    let mut wide_tbl = PodParser::parse_module(wide_src).unwrap();
    populate_ast_view_masks(&mut wide_tbl);
    let wide_rep = SemaAnalyzer::analyze(&wide_tbl);
    assert!(
        wide_rep.is_ok() && wide_rep.interproc_view_borrows == 2,
        "Expected 16-bit View-Mask to prove disjointness on fields #11/#12/#13, got {:?}",
        wide_rep
    );
    let wide_mir = MirLowerer::lower_module(&wide_tbl, OptLevel::O2);
    let (_, wide_out) = MirVm::execute(&wide_mir, &[0, 0]);
    assert_eq!(wide_out, "wide=111 25\n");

    let lsp_msgs = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#.to_string(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///ws/wide.rs","text":{}}}}}}}"#,
            JsonVal::Str(wide_src.to_string()).to_json_string()
        ),
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///ws/wide.rs"},"position":{"line":14,"character":23}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"exit"}"#.to_string(),
    ];
    let mut lsp_wire = String::new();
    for m in &lsp_msgs {
        lsp_wire.push_str(&format!("Content-Length: {}\r\n\r\n{}", m.len(), m));
    }
    let mut lsp_out = Vec::new();
    LspServer::new()
        .run_session(&mut Cursor::new(lsp_wire.into_bytes()), &mut lsp_out)
        .unwrap();
    let lsp_resp = String::from_utf8(lsp_out).unwrap();
    assert!(
        lsp_resp.contains("16-Bit View-Mask Borrow") && lsp_resp.contains("[f12]"),
        "Expected LSP hover to decode 16-bit View-Mask field names, got:\n{}",
        lsp_resp
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_7_vec_heap_option_result_try_traits_and_cargo_rpn_showcase() {
    use rux::sema::populate_ast_view_masks;
    use std::process::Command;

    let tmp_dir = std::env::temp_dir().join("rux_p1_p4_systems_suite");
    let _ = fs::create_dir_all(&tmp_dir);

    // 7a. Multi-page OS heap `Vec<i32>` growth (2,500 elements -> 3 page doublings: 1024 -> 2048 -> 4096),
    //     sub-slicing `&bs[a..b]`, `Option`/`Result` + `?`, `if let`/`while let`, and static `trait` dispatch!
    let stress_src = r#"
trait Accumulator {
    fn fold_into(&mut self, data: &Vec<i32>) -> Result<i32, i32>;
}

struct StatsBox {
    count: i32,
    checksum: i32,
}

impl StatsBox {
    fn new() -> StatsBox {
        StatsBox { count: 0, checksum: 0 }
    }
}

fn parse_tag(tag: &[u8]) -> Result<i32, i32> {
    if tag.len() != 3 {
        return Err(11);
    }
    Ok((tag[0] as i32) + (tag[1] as i32) + (tag[2] as i32))
}

impl Accumulator for StatsBox {
    fn fold_into(&mut self, data: &Vec<i32>) -> Result<i32, i32> {
        let banner: &[u8] = b"HDR:RUX:END";
        let sub: &[u8] = &banner[4..7];
        let hdr_bias: i32 = parse_tag(sub)?;
        let mut sum: i32 = hdr_bias;
        for x in data {
            sum += x;
            self.count += 1;
        }
        self.checksum = sum;
        Ok(sum)
    }
}

fn main() {
    let mut v: Vec<i32> = Vec::new();
    let mut i: i32 = 1;
    while i <= 2500 {
        v.push((i * 3) & 255);
        i += 1;
    }
    v[0] = 100;
    v[1500] = 200;
    v[2499] = 300;

    let elem_ref: &i32 = &v[1500];
    let pinned: i32 = *elem_ref;

    let mut sb = StatsBox::new();
    let folded: i32 = sb.fold_into(&v).unwrap_or(-1);

    let mut pop_cnt: i32 = 0;
    let mut tail_sum: i32 = 0;
    while let Some(val) = v.pop() {
        if pop_cnt < 5 {
            tail_sum += val;
        }
        pop_cnt += 1;
    }

    println!(
        "vec_stress: folded={}, count={}, popped={}, tail5={}, pin={}",
        folded, sb.count, pop_cnt, tail_sum, pinned
    );
}
"#;

    let mut st_tbl = PodParser::parse_module(stress_src).expect("Parse stress_src");
    populate_ast_view_masks(&mut st_tbl);
    let st_sema = SemaAnalyzer::analyze(&st_tbl);
    assert!(st_sema.is_ok(), "Sema errors: {:?}", st_sema.diagnostics);

    let mir_o0 = MirLowerer::lower_module(&st_tbl, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&st_tbl, OptLevel::O2);
    let (ret_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (ret_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!((ret_o0, &out_o0), (ret_o2, &out_o2));

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (ret_arm, out_arm) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap();
    assert_eq!((ret_o2, &out_o2), (ret_arm, &out_arm));

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (ret_jit, out_jit, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!((ret_o2, &out_o2), (ret_jit, &out_jit));

    // 7b. Polonius 3-Point Causal Chain for `Vec` Reallocation Dangling Reference (`E0502`)
    let bad_vec_borrow = r#"
fn dangling_vec_ref() -> i32 {
    let mut v: Vec<i32> = vec![10, 20, 30];
    let r: &i32 = &v[0];
    v.push(40);
    return *r;
}
"#;
    let bv_tbl = PodParser::parse_module(bad_vec_borrow).unwrap();
    let bv_rep = SemaAnalyzer::analyze(&bv_tbl);
    let e502 = bv_rep
        .diagnostics
        .iter()
        .find(|d| d.code == "E0502")
        .expect("Expected Polonius E0502 when pushing to `Vec` while element reference `r` is live");
    assert_eq!(e502.labels.len(), 3);

    // 7c. Missing Trait Method Verification (`E0046`)
    let bad_trait_impl = r#"
trait Codec {
    fn encode(&self) -> i32;
    fn decode(&self, raw: i32) -> i32;
}
struct FastCodec { seed: i32 }
impl Codec for FastCodec {
    fn encode(&self) -> i32 { self.seed }
}
fn main() {}
"#;
    let bt_tbl = PodParser::parse_module(bad_trait_impl).unwrap();
    let bt_rep = SemaAnalyzer::analyze(&bt_tbl);
    assert!(
        bt_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "E0046" && d.message.contains("decode")),
        "Expected E0046 for missing trait method `decode`, got {:?}",
        bt_rep.diagnostics
    );

    // 7d. Multi-Module Real Rust Cargo Showcase (`samples/rpn_calc`) — `rux` vs Official `rustc` 5-Way Parity!
    #[cfg(windows)]
    {
        let rpn_rux_exe = tmp_dir.join("rpn_calc_rux.exe");
        let rux_build = Command::new(env!("CARGO_BIN_EXE_rux"))
            .args([
                "build",
                "samples/rpn_calc",
                "--opt",
                "--out",
                rpn_rux_exe.to_str().unwrap(),
            ])
            .output()
            .expect("Build `samples/rpn_calc` with `rux`");
        assert!(
            rux_build.status.success(),
            "`rux build samples/rpn_calc` failed:\n{}",
            String::from_utf8_lossy(&rux_build.stderr)
        );

        let rpn_rustc_exe = tmp_dir.join("rpn_calc_rustc.exe");
        let rustc_build = Command::new("rustc")
            .args([
                "-O",
                "-A",
                "warnings",
                "samples/rpn_calc/src/main.rs",
                "-o",
                rpn_rustc_exe.to_str().unwrap(),
            ])
            .output()
            .expect("Build `samples/rpn_calc` with official `rustc`");
        assert!(
            rustc_build.status.success(),
            "Official `rustc` failed on `samples/rpn_calc`:\n{}",
            String::from_utf8_lossy(&rustc_build.stderr)
        );

        let rux_run = Command::new(&rpn_rux_exe).output().expect("Run rpn_calc_rux.exe");
        let rustc_run = Command::new(&rpn_rustc_exe).output().expect("Run rpn_calc_rustc.exe");
        assert_eq!(rux_run.status.code(), Some(0));
        assert_eq!(rustc_run.status.code(), Some(0));

        let rux_stdout = String::from_utf8_lossy(&rux_run.stdout).replace("\r\n", "\n");
        let rustc_stdout = String::from_utf8_lossy(&rustc_run.stdout).replace("\r\n", "\n");
        assert_eq!(
            rux_stdout, rustc_stdout,
            "Multi-module Cargo crate `samples/rpn_calc` output diverged between `rux` and `rustc`!"
        );
        assert!(rux_stdout.contains("[RPN #1] result = 32"));
        assert!(rux_stdout.contains("[RPN #2] result = 441"));
        assert!(rux_stdout.contains("[RPN #3] result = 75"));
        assert!(rux_stdout.contains("[RPN Err] div_zero code = 302"));
        assert!(rux_stdout.contains("[RPN Err] underflow = 301, invalid_tok = 202"));

        let rux_exe_bytes = fs::metadata(&rpn_rux_exe).unwrap().len();
        let rustc_exe_bytes = fs::metadata(&rpn_rustc_exe).unwrap().len();
        assert!(
            rux_exe_bytes <= 16384 && rustc_exe_bytes >= rux_exe_bytes * 10,
            "Expected KB-class zero-CRT RPN calculator executable (`rux`={}B vs `rustc`={}B)",
            rux_exe_bytes,
            rustc_exe_bytes
        );

        // Also verify `stress_src` (2,500-element multi-page Vec) against official `rustc`!
        let stress_rs = tmp_dir.join("vec_stress.rs");
        let stress_rux_exe = tmp_dir.join("vec_stress_rux.exe");
        let stress_rustc_exe = tmp_dir.join("vec_stress_rustc.exe");
        fs::write(&stress_rs, stress_src).unwrap();
        let st_win_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        write_binary_to_file(&emit_binary(&st_win_img, 0, 0).unwrap(), &stress_rux_exe).unwrap();
        let st_rc = Command::new("rustc")
            .args(["-O", "-A", "warnings"])
            .arg(&stress_rs)
            .arg("-o")
            .arg(&stress_rustc_exe)
            .output()
            .unwrap();
        assert!(
            st_rc.status.success(),
            "rustc failed on vec_stress:\n{}",
            String::from_utf8_lossy(&st_rc.stderr)
        );
        let st_z_out = Command::new(&stress_rux_exe).output().unwrap();
        let st_r_out = Command::new(&stress_rustc_exe).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&st_z_out.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&st_r_out.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&st_z_out.stdout).replace("\r\n", "\n"),
            out_o2
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_8_high_vreg_u16_and_8_param_abi_parity() {
    let mut src = String::from(
        "fn dot8(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32) -> i32 {\n\
         \x20   return a * 2 + b * 3 + c * 5 + d * 7 + e * 11 + f * 13 + g * 17 + h * 19;\n\
         }\n\
         fn nonleaf8(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32) -> i32 {\n\
         \x20   let head: i32 = dot8(a, b, c, d, e, f, g, h);\n\
         \x20   return head + (e - f) * 3 + (g - h) * 5;\n\
         }\n\
         fn wide_vregs(seed: i32) -> i32 {\n",
    );
    // Generate > 280 simultaneously live scalar bindings so virtual register indices exceed `u8::MAX`!
    src.push_str("    let x0: i32 = seed + 1;\n");
    for i in 1..290 {
        src.push_str(&format!(
            "    let x{}: i32 = (x{} ^ {}) + 3;\n",
            i,
            i - 1,
            (i * 17) & 0xFF
        ));
    }
    src.push_str("    let mut acc: i32 = 0;\n");
    for i in (0..290).step_by(7) {
        src.push_str(&format!("    acc = acc ^ x{};\n", i));
    }
    src.push_str(
        "    return acc;\n\
         }\n\
         fn main() {\n\
         \x20   let s1: i32 = nonleaf8(1, 2, 3, 4, 5, 6, 7, 8);\n\
         \x20   let s2: i32 = nonleaf8(9, 8, 7, 6, 5, 4, 3, 2);\n\
         \x20   let w: i32 = wide_vregs(42);\n\
         \x20   println!(\"abi8={} {} wide={}\", s1, s2, w);\n\
         }\n",
    );

    let tbl = PodParser::parse_module(&src).expect("parse 8-param + u16 vreg test");
    let sema = SemaAnalyzer::analyze(&tbl);
    assert!(sema.is_ok(), "sema failed: {:?}", sema.diagnostics);

    let mir_o0 = MirLowerer::lower_module(&tbl, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&tbl, OptLevel::O2);
    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);

    let jit_img_o0 =
        StaticLinker::link_host_jit(&mir_o0, OptLevel::O0, JitExecutor::host_callbacks()).unwrap();
    let (_, jit_out_o0, _) = JitExecutor::execute(&jit_img_o0, 0, 0).unwrap();
    assert_eq!(jit_out_o0, out_o2);

    let jit_img_o2 =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (_, jit_out_o2, _) = JitExecutor::execute(&jit_img_o2, 0, 0).unwrap();
    assert_eq!(jit_out_o2, out_o2);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    assert_eq!(
        Arm64VerifierVm::execute_at(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap(),
        0
    );

    // Ensure SysV64 ELF64 linking succeeds cleanly too.
    let _linux_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Linux, OptLevel::O2).unwrap();

    #[cfg(windows)]
    {
        let tmp_dir = std::env::temp_dir().join("rux_stage_b_8param_u16");
        let _ = fs::create_dir_all(&tmp_dir);
        let rs_file = tmp_dir.join("p8.rs");
        let rux_exe = tmp_dir.join("p8_rux.exe");
        let rc_exe = tmp_dir.join("p8_rustc.exe");
        fs::write(&rs_file, &src).unwrap();

        let win_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        write_binary_to_file(&emit_binary(&win_img, 0, 0).unwrap(), &rux_exe).unwrap();

        let rc = std::process::Command::new("rustc")
            .args(["-O", "-A", "warnings"])
            .arg(&rs_file)
            .arg("-o")
            .arg(&rc_exe)
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );
        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn test_9_generic_vec_struct_and_zero_crt_string_parity() {
    let src = r#"
#[derive(Copy, Clone)]
struct Token {
    kind: i32,
    line: i32,
    val: i32,
}

fn inspect_pair(v: &Vec<Token>, s: &String) -> i32 {
    let last = v.len() - 1;
    v[last].val + (s.len() as i32)
}

fn main() {
    let mut tokens: Vec<Token> = Vec::new();
    for i in 0..1150 {
        tokens.push(Token {
            kind: i % 7,
            line: i / 10 + 1,
            val: i * 3 + 5,
        });
    }
    tokens[5] = Token { kind: 42, line: 9, val: 999 };

    let mut pre = vec![
        Token { kind: 1, line: 1, val: 10 },
        Token { kind: 2, line: 1, val: 20 },
        Token { kind: 3, line: 2, val: 30 },
    ];
    let mut pre_sum: i32 = 0;
    for item in &pre {
        pre_sum += item.val + item.kind;
    }

    let mut pop_acc: i32 = 0;
    while let Some(top) = pre.pop() {
        pop_acc = pop_acc * 100 + top.val;
    }

    let mut msg = String::from("Rux");
    msg.push(':');
    msg.push(' ');
    msg.push_str("Zero");
    let mut tail = String::new();
    tail.push_str("-CRT");
    msg.push_str(&tail);
    let bs = msg.as_bytes();
    println!(
        "msg=[{}] len={} b0={} b5={} last={}",
        msg,
        msg.len(),
        bs[0],
        msg.as_bytes()[5],
        msg.as_bytes()[msg.len() - 1]
    );

    let mut big = String::new();
    for k in 0..1200 {
        if k % 2 == 0 {
            big.push('A');
        } else {
            big.push('B');
        }
    }
    let big_len = big.len() as i32;
    let big_b0 = big.as_bytes()[0];
    let big_b1199 = big.as_bytes()[1199];
    big.clear();
    let cleared = if big.is_empty() { 1 } else { 0 };

    let summary = inspect_pair(&tokens, &msg);
    println!(
        "t5=({},{}) t1100=({},{}) pre={} pop={} big=({},{},{},{}) sum={}",
        tokens[5].kind,
        tokens[5].val,
        tokens[1100].kind,
        tokens[1100].val,
        pre_sum,
        pop_acc,
        big_len,
        big_b0,
        big_b1199,
        cleared,
        summary
    );
}
"#;

    let ast = PodParser::parse_module(src).expect("Parse generic Vec<Struct> + String sample");
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(sema.diagnostics.is_empty(), "Unexpected sema errors: {:?}", sema.diagnostics);

    let mir_o0 = MirLowerer::lower_module(&ast, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);
    assert!(out_o2.contains("msg=[Rux: Zero-CRT] len=13 b0=82 b5=90 last=84"), "got:\n{}", out_o2);
    assert!(out_o2.contains("t5=(42,999) t1100=(1,3305) pre=66 pop=302010 big=(1200,65,66,1) sum=3465"), "got:\n{}", out_o2);

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (_, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_out, out_o2);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    assert_eq!(
        Arm64VerifierVm::execute_at(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap(),
        0
    );

    #[cfg(windows)]
    {
        let tmp_dir = std::env::temp_dir().join("rux_stage_c_vec_string");
        let _ = fs::create_dir_all(&tmp_dir);
        let rs_file = tmp_dir.join("vs.rs");
        let rux_exe = tmp_dir.join("vs_rux.exe");
        let rc_exe = tmp_dir.join("vs_rustc.exe");
        fs::write(&rs_file, src).unwrap();

        let win_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        write_binary_to_file(&emit_binary(&win_img, 0, 0).unwrap(), &rux_exe).unwrap();

        let rc = std::process::Command::new("rustc")
            .args(["-O", "-A", "warnings"])
            .arg(&rs_file)
            .arg("-o")
            .arg(&rc_exe)
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );
        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    // Borrow checker safety: catch E0502 dangling borrow across Vec<Token>::push reallocation!
    let bad_src = r#"
struct Token { kind: i32, val: i32 }
fn main() {
    let mut v: Vec<Token> = Vec::new();
    v.push(Token { kind: 1, val: 10 });
    let elem_ref = &v[0];
    v.push(Token { kind: 2, val: 20 });
    println!("{}", *elem_ref);
}
"#;
    let bad_ast = PodParser::parse_module(bad_src).unwrap();
    let bad_sema = SemaAnalyzer::analyze(&bad_ast);
    assert!(
        bad_sema.diagnostics.iter().any(|d| d.code == "E0502"),
        "Expected E0502 for Vec<Token> reallocation while element borrow active, got {:?}",
        bad_sema.diagnostics
    );
}

#[test]
fn test_10_user_generics_monomorphization_and_closures_parity() {
    let src = r#"
#[derive(Copy, Clone)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Copy, Clone)]
struct Pair<A, B> {
    first: A,
    second: B,
}

#[derive(Copy, Clone)]
struct CellBox<T> {
    val: T,
}

impl<T> CellBox<T> {
    fn new(v: T) -> Self {
        CellBox { val: v }
    }
}

impl CellBox<i32> {
    fn doubled(&self) -> i32 {
        self.val * 2
    }
}

enum Outcome<T> {
    Empty,
    Ready(T),
}

fn eval_with_param(offset: i32) -> i32 {
    let shift = |x| x + offset * 2;
    shift(15)
}

fn main() {
    let b1 = CellBox::<i32>::new(21);
    let b2: CellBox<i32> = CellBox { val: 7 };
    let p_auto = Pair { first: 11, second: 31 };
    let p_nested: Pair<i32, Point> = Pair {
        first: 9,
        second: Point { x: 14, y: 26 },
    };

    let mut boxes: Vec<CellBox<i32>> = Vec::new();
    boxes.push(b1);
    boxes.push(b2);
    let box_sum = boxes[0].val + boxes[1].val + b1.doubled();

    let o_ok: Outcome<i32> = Outcome::Ready(55);
    let o_no = Outcome::<i32>::Empty;
    let v_ok = match o_ok {
        Outcome::Ready(v) => v + 5,
        Outcome::Empty => 0,
    };
    let v_no = match o_no {
        Outcome::Ready(v) => v,
        Outcome::Empty => -3,
    };

    let free_fn = |a: i32, b: i32| a * 3 + b;
    let block_fn = |x| {
        let t = x + 4;
        t * t
    };
    let immediate = (|z| z + 100)(23);

    let scale = 7;
    let bias = 13;
    let affine = |k| k * scale + bias;
    let moved_closure = move |m| m + scale;

    println!(
        "pair=({}, {}, {}) boxes={} outcome=({}, {}) closures=({}, {}, {}, {}, {}, {})",
        p_auto.first + p_auto.second,
        p_nested.first,
        p_nested.second.x + p_nested.second.y,
        box_sum,
        v_ok,
        v_no,
        free_fn(4, 5),
        block_fn(3),
        immediate,
        affine(6),
        moved_closure(8),
        eval_with_param(12)
    );
}
"#;

    let ast = PodParser::parse_module(src).expect("Parse generics + closures sample");
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.diagnostics.is_empty(),
        "Unexpected sema diagnostics: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&ast, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);
    assert!(
        out_o2.contains(
            "pair=(42, 9, 40) boxes=70 outcome=(60, -3) closures=(17, 49, 123, 55, 15, 39)"
        ),
        "Unexpected output:\n{}",
        out_o2
    );

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (_, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_out, out_o2);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    assert_eq!(
        Arm64VerifierVm::execute_at(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap(),
        0
    );

    #[cfg(windows)]
    {
        let tmp_dir = std::env::temp_dir().join("rux_stage_c_generics_closures");
        let _ = fs::create_dir_all(&tmp_dir);
        let rs_file = tmp_dir.join("gc.rs");
        let rux_exe = tmp_dir.join("gc_rux.exe");
        let rc_exe = tmp_dir.join("gc_rustc.exe");
        fs::write(&rs_file, src).unwrap();

        let win_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        write_binary_to_file(&emit_binary(&win_img, 0, 0).unwrap(), &rux_exe).unwrap();

        let rc = std::process::Command::new("rustc")
            .args(["-O", "-A", "warnings"])
            .arg(&rs_file)
            .arg("-o")
            .arg(&rc_exe)
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );
        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn test_11_telemetry_engine_full_stack_golden_parity() {
    let entry_path = std::path::Path::new("samples/telemetry_engine/src/main.rs");
    let main_src = fs::read_to_string(entry_path).unwrap();
    let codec_src = fs::read_to_string("samples/telemetry_engine/src/codec.rs").unwrap();

    let ast_codec = PodParser::parse_module(&codec_src).expect("Parse codec.rs");
    let ast_main = PodParser::parse_module(&main_src).expect("Parse main.rs");
    let sm_c = SemaAnalyzer::analyze(&ast_codec);
    let sm_m = SemaAnalyzer::analyze(&ast_main);
    assert!(sm_c.diagnostics.is_empty(), "codec sema: {:?}", sm_c.diagnostics);
    assert!(sm_m.diagnostics.is_empty(), "main sema: {:?}", sm_m.diagnostics);

    let modules = vec![
        ("codec".to_string(), ast_codec),
        ("main".to_string(), ast_main),
    ];
    let mir_o0 = MirLowerer::lower_program("main", &modules, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_program("main", &modules, OptLevel::O2);

    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);
    assert!(out_o2.contains("Telemetry[Rux]: OK (multi-page) len=31 b0=84 b9=91"));

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (_, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_out, out_o2);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    assert_eq!(
        Arm64VerifierVm::execute_at(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap(),
        0
    );

    #[cfg(windows)]
    {
        let tmp_dir = std::env::temp_dir().join("rux_stage_d_telemetry_engine");
        let _ = fs::create_dir_all(&tmp_dir);
        let rux_exe = tmp_dir.join("telemetry_rux.exe");
        let rc_exe = tmp_dir.join("telemetry_rustc.exe");

        let rux_build = std::process::Command::new(env!("CARGO_BIN_EXE_rux"))
            .args([
                "build",
                "samples/telemetry_engine",
                "--opt",
                "--out",
                rux_exe.to_str().unwrap(),
            ])
            .output()
            .expect("Build telemetry_engine with rux");
        assert!(
            rux_build.status.success(),
            "rux build failed:\n{}",
            String::from_utf8_lossy(&rux_build.stderr)
        );

        let rc = std::process::Command::new("rustc")
            .args(["-O", "-A", "warnings"])
            .arg(entry_path)
            .arg("-o")
            .arg(&rc_exe)
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );

        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(z_run.status.code(), Some(0));
        assert_eq!(r_run.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );

        let rux_bytes = fs::metadata(&rux_exe).unwrap().len();
        let rustc_bytes = fs::metadata(&rc_exe).unwrap().len();
        assert!(
            rux_bytes <= 24576 && rustc_bytes >= rux_bytes * 6,
            "Expected KB-class telemetry_engine binary (`rux`={}B vs `rustc`={}B)",
            rux_bytes,
            rustc_bytes
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn test_12_raii_drop_loop_reclamation_and_zero_leak() {
    use rux::mir::MirVecOp;

    let src = r#"
use std::collections::HashMap;

fn build_and_return_vec(seed: i32) -> Vec<i32> {
    let mut scratch: Vec<i32> = Vec::new();
    scratch.push(seed);
    scratch.push(seed + 1);
    let mut out: Vec<i32> = Vec::new();
    out.push(seed + 10);
    out.push(scratch[1] + 20);
    return out;
}

fn maybe_num(flag: i32) -> Option<i32> {
    if flag == 0 {
        return None;
    }
    Some(flag * 3)
}

fn check_try_early_drop(flag: i32) -> Option<i32> {
    let mut local_s = String::from("early_");
    local_s.push('!');
    let mut local_map: HashMap<i32, i32> = HashMap::new();
    local_map.insert(7, local_s.len() as i32);
    let v = maybe_num(flag)?;
    Some(v + local_map[&7])
}

fn main() {
    let mut acc: i32 = 0;
    let mut ret_len_sum: i32 = 0;
    let mut err_cnt: i32 = 0;

    for iter in 0..1000 {
        {
            let mut inner: Vec<i32> = Vec::new();
            inner.push(iter);
            inner.push(iter + 1);
            acc += inner[0] + inner[1];
        }

        let mut ov = String::from("first_short");
        ov = String::from("second_longer_str");
        acc += ov.len() as i32;

        if iter % 5 == 0 {
            let mut c_vec: Vec<i32> = Vec::new();
            c_vec.push(9);
            acc += c_vec[0];
            continue;
        }

        let got = build_and_return_vec(iter);
        ret_len_sum += got.len() as i32;
        acc += got[0] + got[1];

        let mut lm: HashMap<i32, i32> = HashMap::new();
        lm.insert(iter, iter * 2 + 1);
        acc += lm.get(&iter).copied().unwrap_or(0);

        if let Some(q) = check_try_early_drop(iter % 2) {
            acc += q;
        } else {
            err_cnt += 1;
        }

        if iter == 998 {
            let mut b_map: HashMap<String, i32> = HashMap::new();
            b_map.insert(String::from("stop"), 42);
            acc += b_map.get("stop").copied().unwrap_or(0);
            break;
        }
    }

    println!("raii_acc={} ret_len={} err_cnt={}", acc, ret_len_sum, err_cnt);
}
"#;

    let ast = PodParser::parse_module(src).expect("Parse RAII Drop stress test");
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.diagnostics.is_empty(),
        "Unexpected sema diagnostics in test_12: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&ast, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let free_count: usize = mir_o2
        .functions
        .iter()
        .map(|f| {
            f.insts
                .iter()
                .filter(|i| matches!(i, MirInst::VecOp(MirVecOp::Free { .. })))
                .count()
        })
        .sum();
    assert!(
        free_count >= 5,
        "Expected RAII lowering to emit MirVecOp::Free drops, got {}",
        free_count
    );

    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);
    assert!(out_o2.contains("raii_acc="), "Unexpected output:\n{}", out_o2);

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_ret, 0);
    assert_eq!(jit_out, out_o2);

    // 1,000 loop iterations create 6,000+ anonymous OS page allocations; RAII Drop must reclaim them.
    let live_after_jit = rux::emit::jit::host_jit_live_alloc_count();
    assert!(
        live_after_jit < 32,
        "RAII Drop page leak detected after JIT loop: live_alloc_count = {}",
        live_after_jit
    );

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (arm_ret, arm_out) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap();
    assert_eq!(arm_ret, 0);
    assert_eq!(arm_out, out_o2);

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        let pe = emit_binary(&pe_img, 0, 0).unwrap();
        let tmp_dir = std::env::temp_dir().join("rux_test_12_raii_parity");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let src_path = tmp_dir.join("main.rs");
        let rux_exe = tmp_dir.join("rux_raii.exe");
        let rc_exe = tmp_dir.join("rustc_raii.exe");
        fs::write(&src_path, src).unwrap();
        write_binary_to_file(&pe, &rux_exe).unwrap();

        let rc = std::process::Command::new("rustc")
            .args([
                "-O",
                src_path.to_str().unwrap(),
                "-o",
                rc_exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed on test_12:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );

        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(z_run.status.code(), Some(0));
        assert_eq!(r_run.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn test_13_zero_crt_hashmap_all_types_and_borrow_checks() {
    // 13a. Active borrow of `map.get(&k)` across `map.insert` must trigger Polonius E0502.
    let bad_borrow_src = r#"
use std::collections::HashMap;
fn main() {
    let mut m: HashMap<i32, i32> = HashMap::new();
    m.insert(1, 10);
    let r = m.get(&1);
    m.insert(2, 20);
    if let Some(&v) = r {
        println!("{}", v);
    }
}
"#;
    let bad_ast = PodParser::parse_module(bad_borrow_src).expect("Parse E0502 HashMap borrow test");
    let bad_sema = SemaAnalyzer::analyze(&bad_ast);
    assert!(
        bad_sema.diagnostics.iter().any(|d| d.code == "E0502"),
        "Expected Polonius E0502 on mutating HashMap while shared borrow active, got {:?}",
        bad_sema.diagnostics
    );

    // 13b. Full zero-CRT HashMap parity across scalar, struct, String keys, tombstones & cross-page rehash.
    let src = r#"
use std::collections::HashMap;

struct Item {
    id: i32,
    score: i32,
}

fn main() {
    let mut m: HashMap<i32, i32> = HashMap::with_capacity(8);
    let empty0 = if m.is_empty() { 1 } else { 0 };
    let ins_new = match m.insert(10, 100) {
        Some(x) => x,
        None => -1,
    };
    let ins_rep = match m.insert(10, 250) {
        Some(x) => x,
        None => -1,
    };
    m.insert(26, 260);
    m.insert(42, 420);
    let has26 = if m.contains_key(&26) { 1 } else { 0 };
    let rem26 = m.remove(&26).unwrap_or(-1);
    let has26_after = if m.contains_key(&26) { 1 } else { 0 };
    let still42 = if let Some(&v) = m.get(&42) { v } else { -1 };
    let got10 = m.get(&10).copied().unwrap_or(-1);
    let miss99 = m.get(&99).copied().unwrap_or(-7);
    println!(
        "scalar empty0={} new={} rep={} has26={}/{} rem={} v42={} v10={} miss={}",
        empty0, ins_new, ins_rep, has26, has26_after, rem26, still42, got10, miss99
    );

    let mut big: HashMap<i32, i32> = HashMap::new();
    for i in 0..560 {
        big.insert(i * 17 + 3, i * 3 + 1);
    }
    for j in 0..40 {
        big.remove(&(j * 3 * 17 + 3));
    }
    for k in 560..620 {
        big.insert(k * 17 + 3, k * 3 + 1);
    }
    let big_len = big.len() as i32;
    let big_chk = big[&(400 * 17 + 3)] + big.get(&(615 * 17 + 3)).copied().unwrap_or(0);
    let big_del = big.get(&(6 * 17 + 3)).copied().unwrap_or(-9);
    big.clear();
    let big_cleared = if big.is_empty() && big.len() == 0 { 1 } else { 0 };
    println!("rehash len={} chk={} del={} clr={}", big_len, big_chk, big_del, big_cleared);

    let mut items: HashMap<i32, Item> = HashMap::new();
    items.insert(1, Item { id: 1, score: 88 });
    items.insert(2, Item { id: 2, score: 95 });
    let s1 = items[&1].score;
    let s2 = if let Some(it) = items.get(&2) { it.score } else { 0 };

    let mut smap: HashMap<String, i32> = HashMap::new();
    smap.insert(String::from("alpha"), 11);
    smap.insert(String::from("beta"), 22);
    let k_alpha = String::from("alpha");
    let va = smap.get(&k_alpha).copied().unwrap_or(0);
    let vb = smap.get("beta").copied().unwrap_or(0);
    let rem_a = smap.remove("alpha").unwrap_or(0);
    let has_a = if smap.contains_key(&k_alpha) { 1 } else { 0 };
    println!(
        "items=({},{}) str=({},{},{},{},len={})",
        s1,
        s2,
        va,
        vb,
        rem_a,
        has_a,
        smap.len()
    );
}
"#;

    let ast = PodParser::parse_module(src).expect("Parse HashMap comprehensive suite");
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.diagnostics.is_empty(),
        "Unexpected sema diagnostics in test_13: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&ast, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let (r_o0, out_o0) = MirVm::execute(&mir_o0, &[0, 0]);
    let (r_o2, out_o2) = MirVm::execute(&mir_o2, &[0, 0]);
    assert_eq!(r_o0, 0);
    assert_eq!(r_o2, 0);
    assert_eq!(out_o0, out_o2);
    assert!(
        out_o2.contains("scalar empty0=1 new=-1 rep=100 has26=1/0 rem=260 v42=420 v10=250 miss=-7"),
        "Unexpected scalar map output:\n{}",
        out_o2
    );
    assert!(
        out_o2.contains("rehash len=580 chk=3047 del=-9 clr=1"),
        "Unexpected rehash map output:\n{}",
        out_o2
    );
    assert!(
        out_o2.contains("items=(88,95) str=(11,22,11,0,len=1)"),
        "Unexpected struct/string map output:\n{}",
        out_o2
    );

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let (jit_ret, jit_out, _) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
    assert_eq!(jit_ret, 0);
    assert_eq!(jit_out, out_o2);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (arm_ret, arm_out) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap();
    assert_eq!(arm_ret, 0);
    assert_eq!(arm_out, out_o2);

    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        let pe = emit_binary(&pe_img, 0, 0).unwrap();
        let tmp_dir = std::env::temp_dir().join("rux_test_13_hashmap_parity");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let src_path = tmp_dir.join("main.rs");
        let rux_exe = tmp_dir.join("rux_map.exe");
        let rc_exe = tmp_dir.join("rustc_map.exe");
        fs::write(&src_path, src).unwrap();
        write_binary_to_file(&pe, &rux_exe).unwrap();

        let rc = std::process::Command::new("rustc")
            .args([
                "-O",
                src_path.to_str().unwrap(),
                "-o",
                rc_exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            rc.status.success(),
            "rustc failed on test_13:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        );

        let z_run = std::process::Command::new(&rux_exe).output().unwrap();
        let r_run = std::process::Command::new(&rc_exe).output().unwrap();
        assert_eq!(z_run.status.code(), Some(0));
        assert_eq!(r_run.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n")
        );
        assert_eq!(
            String::from_utf8_lossy(&z_run.stdout).replace("\r\n", "\n"),
            out_o2
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}


#[test]
fn test_14_r18_nested_ref_17_cases_and_zero_leak_e2e() {
    let neg_cases: &[(&str, &str, &str)] = &[
        ("new1_move_try", "E0507", r#"fn f(r: &Result<String, &str>) -> Result<String, &str> { let t1 = ((1, r), 2); let t2 = t1; let s = (*t2.0.1)?; Ok(s) } fn main() {}"#),
        ("bug1_if_try", "E0507", r#"fn f(flag: i32) -> Result<String, &str> { let r1: Result<String, &str> = Ok(String::from("a")); let r2: Result<String, &str> = Ok(String::from("b")); let t = if flag > 0 { ((1, &r1), 2) } else { ((1, &r2), 2) }; let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug1_if_vec", "E0596", r#"fn f(flag: i32) { let v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = if flag > 0 { ((1, &v1), 2) } else { ((1, &v2), 2) }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug1_blk_try", "E0507", r#"fn f() -> Result<String, &str> { let r: Result<String, &str> = Ok(String::from("a")); let t = match 1 { _ => { let tmp = ((1, &r), 2); tmp } }; let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug1_blk_vec", "E0596", r#"fn f() { let v = vec![String::from("a")]; let mut t = match 1 { _ => { let tmp = ((1, &v), 2); tmp } }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug1_mat_try", "E0507", r#"fn f() -> Result<String, &str> { let r: Result<String, &str> = Ok(String::from("a")); let t = match 1 { 1 => ((1, &r), 2), _ => ((1, &r), 2) }; let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug1_mat_vec", "E0596", r#"fn f() { let v = vec![String::from("a")]; let mut t = match 1 { 1 => ((1, &v), 2), _ => ((1, &v), 2) }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug2_param_try", "E0507", r#"fn helper(t: ((i32, &Result<String, &str>), i32)) -> Result<String, &str> { let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug2_ret_try", "E0507", r#"fn make_tup(r: &Result<String, &str>) -> ((i32, &Result<String, &str>), i32) { ((1, r), 2) } fn f() -> Result<String, &str> { let res: Result<String, &str> = Ok(String::from("a")); let t = make_tup(&res); let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug2_param_vec", "E0596", r#"fn mutate_t(mut t: ((i32, &Vec<String>), i32)) { t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug2_holder_vec", "E0596", r#"struct Holder { p: (i32, &Vec<String>) } fn mutate_h(mut h: Holder) { h.p.1[0].push_str("!"); } fn main() {}"#),
        ("bug3_assign", "E0596", r#"fn f() { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = ((1, &mut v1), 2); t = ((1, &v2), 2); t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug3_field", "E0596", r#"fn f() { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = ((1, &mut v1), 2); t.0 = (1, &v2); t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug4_arr", "E0596", r#"fn f() { let v = vec![String::from("hi")]; let mut arr = [((1, &v), 2)]; arr[0].0.1[0].push_str("!"); } fn main() {}"#),
        ("bug1_blk_move_try", "E0507", r#"fn f() -> Result<String, &str> { let r: Result<String, &str> = Ok(String::from("a")); let t = match 1 { _ => { let t1 = ((1, &r), 2); let t2 = t1; t2 } }; let s = (*t.0.1)?; Ok(s) } fn main() {}"#),
        ("bug3_arr_assign", "E0596", r#"fn f() { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut arr = [((1, &mut v1), 2)]; arr = [((1, &v2), 2)]; arr[0].0.1[0].push_str("!"); } fn main() {}"#),
    ];
    for &(name, code, src) in neg_cases {
        let ast = PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let rep = SemaAnalyzer::analyze(&ast);
        assert!(rep.diagnostics.iter().any(|d| d.code == code), "{name}: expected {code}, got {:?}", rep.diagnostics);
    }

    let pos_src = r#"
struct Inner { s: &String, own: String }
struct Outer { inner: Inner, tag: i32 }
fn show_same(o: Outer) -> i32 { o.tag + (o.inner.own.len() as i32) + (o.inner.s.len() as i32) }
fn show_diff(x: Outer) -> i32 { x.tag + (x.inner.own.len() as i32) }
fn read_tup(t: ((i32, &String), i32)) -> i32 { t.1 + (t.0.1.len() as i32) }
fn make_tup(s: &String) -> ((i32, &String), i32) { ((1, s), 2) }
fn mut_tup_ok(mut t: ((i32, &mut Vec<String>), i32)) { t.0.1[0].push_str("!"); }
fn show_pair(t: ((&String, String), i32)) -> i32 { t.1 + (t.0.1.len() as i32) }
fn main() -> i32 {
    let s = String::from("abc");
    let mut vm = vec![String::from("hi")];
    mut_tup_ok(((1, &mut vm), 2));
    let t1 = ((1, &s), 2);
    let t2 = t1;
    let l1 = (*t2.0.1).len() as i32;
    let o_loc = Outer { inner: Inner { s: &s, own: String::from("owned") }, tag: 7 };
    let o = Outer { inner: Inner { s: &s, own: String::from("owned") }, tag: 7 };
    let o2 = Outer { inner: Inner { s: &s, own: String::from("owned") }, tag: 7 };
    let r1 = show_same(o);
    let r2 = show_diff(o2);
    let r4 = show_pair(((&s, String::from("own")), 3));
    let tp = make_tup(&s);
    let r3 = read_tup(tp);
    println!("{} {} {} {} {} {} {} {}", l1, s, o_loc.tag, r1, r2, r3, r4, vm[0]);
    0
}
"#;
    let ast = PodParser::parse_module(pos_src).expect("parse pos_src");
    let rep = SemaAnalyzer::analyze(&ast);
    assert!(rep.is_ok(), "unexpected sema errs: {:?}", rep.diagnostics);
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&ast, opt);
        let (ret, out, audit) = MirVm::execute_audited(&mir, &[0, 0]).expect("MirVm audited");
        assert_eq!(ret, 0);
        assert_eq!(out, "3 abc 7 15 12 5 6 hi!\n");
        assert_eq!(audit.live_bytes, 0, "leak at {opt:?}: {audit:?}");
        assert_eq!(audit.total_allocs, audit.total_frees);
    }
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let jrep = JitExecutor::execute_audited(&jit_img, 0, 0).unwrap();
    assert_eq!(jrep.exit_code, 0);
    assert_eq!(jrep.stdout, "3 abc 7 15 12 5 6 hi!\n");
    assert_eq!(jrep.live_allocs, 0);
}

#[test]
fn test_15_r19_nested_ref_all_5_fixes_5way_parity() {
    let neg: &[(&str, &str, &str)] = &[
        ("new1_ifstmt", "E0596", r#"fn f(c: bool) { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = ((1, &mut v1), 2); if c { t = ((1, &v2), 2); } else { t = ((1, &mut v1), 2); } t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug1_idx_vec", "E0596", r#"fn f() { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut a = [&mut v1]; a[0] = &v2; a[0][0].push_str("!"); } fn main() {}"#),
        ("bug1_idx_tup", "E0596", r#"fn f() { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut a = [((1, &mut v1), 2)]; a[0] = ((1, &v2), 2); a[0].0.1[0].push_str("!"); } fn main() {}"#),
        ("bug2_arr", "E0596", r#"fn mutate_arr(mut arr: [&Vec<String>; 1]) { arr[0][0].push_str("!"); } fn main() {}"#),
        ("bug2_vr", "E0596", r#"fn mutate_vr(mut vr: Vec<&Vec<String>>) { vr[0][0].push_str("!"); } fn main() {}"#),
        ("bug2_res", "E0596", r#"fn take_res(res: Result<&Vec<String>, i32>) { match res { Ok(mut v) => v[0].push_str("!"), Err(_) => {} } } fn main() {}"#),
        ("bug2_opt", "E0507", r#"fn take_opt(opt: Option<&Result<String, &str>>) -> Result<String, &str> { match opt { Some(r) => { let s = (*r)?; Ok(s) } None => Err("e") } } fn main() {}"#),
        ("bug3_if", "E0596", r#"fn f(flag: i32) { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = match flag { _ => { let mut tmp = ((1, &mut v1), 2); if flag > 0 { tmp = ((1, &v2), 2); } tmp } }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug3_fld", "E0596", r#"fn f(flag: i32) { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = match flag { _ => { let mut tmp = ((1, &mut v1), 2); tmp.0 = (1, &v2); tmp } }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug3_while", "E0596", r#"fn f(flag: i32) { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut t = match flag { _ => { let mut tmp = ((1, &mut v1), 2); while false { tmp = ((1, &v2), 2); } tmp } }; t.0.1[0].push_str("!"); } fn main() {}"#),
        ("bug3_idx", "E0596", r#"fn f(flag: i32) { let mut v1 = vec![String::from("a")]; let v2 = vec![String::from("b")]; let mut a = match flag { _ => { let mut tmp = [((1, &mut v1), 2)]; tmp[0] = ((1, &v2), 2); tmp } }; a[0].0.1[0].push_str("!"); } fn main() {}"#),
    ];
    for &(name, code, src) in neg {
        let ast = PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let rep = SemaAnalyzer::analyze(&ast);
        assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0308").count(), 0, "{name} E0308: {:?}", rep.diagnostics);
        assert!(rep.diagnostics.iter().any(|d| d.code == code), "{name}: expected {code}, got {:?}", rep.diagnostics);
    }

    let pos_src = r#"
struct H { v: &mut Vec<String> }
fn read_containers(arr: [&Vec<String>; 1], vr: Vec<&Vec<String>>, res: Result<&Vec<String>, i32>, opt: Option<&Result<String, &str>>) -> usize {
    let mut acc = arr[0].len() + vr[0].len();
    match res { Ok(v) => { acc = acc + v.len(); } Err(_) => {} }
    match opt { Some(r) => match r { Ok(s) => { acc = acc + s.len(); } Err(_) => {} }, None => {} }
    acc
}
fn main() {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut v3 = vec![String::from("c")];
    let mut v4 = vec![String::from("d")];
    let mut a1 = [&mut v1];
    a1[0][0].push_str("!");
    a1[0].push(String::from("a2"));
    let mut a2 = [(1, &mut v2)];
    a2[0].1.push(String::from("b2"));
    let mut a3 = [((1, &mut v3), 2)];
    a3[0].0.1[0].push_str("?");
    a3[0].0.1.push(String::from("c2"));
    let mut a4 = [H { v: &mut v4 }];
    a4[0].v.push(String::from("d2"));
    let idx = 0;
    let l_len = a3[idx].0.1.len() + a2[idx].1.len() + a4[idx].v.len();
    let r_ok: Result<String, &str> = Ok(String::from("xyz"));
    let rc = read_containers([&v1], vec![&v2], Ok(&v3), Some(&r_ok));
    println!("{} {} {} {} {} {} {}", v1[0], v1.len(), v2.len(), v3[0], v3.len(), l_len, rc);
}
"#;
    let ast = PodParser::parse_module(pos_src).expect("parse pos_src");
    let rep = SemaAnalyzer::analyze(&ast);
    assert!(rep.is_ok(), "unexpected sema errs: {:?}", rep.diagnostics);
    let mut expected_out = String::new();
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&ast, opt);
        let (ret, out, audit) = MirVm::execute_audited(&mir, &[0, 0]).expect("MirVm audited");
        assert_eq!(ret, 0);
        assert_eq!(audit.live_allocs, 0, "leak at {opt:?}: {audit:?}");
        assert_eq!(audit.live_bytes, 0, "leak at {opt:?}: {audit:?}");
        assert_eq!(audit.double_frees, 0);
        expected_out = out;
    }
    assert_eq!(expected_out, "a! 2 2 c? 2 6 9\n");
    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
    let jrep = JitExecutor::execute_audited(&jit_img, 0, 0).unwrap();
    assert_eq!(jrep.exit_code, 0);
    assert_eq!(jrep.stdout, expected_out);
    assert_eq!(jrep.live_allocs, 0);
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2).unwrap();
    let (arm_ret, arm_out) = Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0).unwrap();
    assert_eq!(arm_ret, 0);
    assert_eq!(arm_out, expected_out);
    if cfg!(windows) {
        let tmp_dir = std::path::Path::new("target").join("r19_parity_tmp");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let src_p = tmp_dir.join("main.rs");
        let exe_p = tmp_dir.join("rc.exe");
        let rustc_src = pos_src.replace("struct H { v: &mut Vec<String> }", "struct H<'a> { v: &'a mut Vec<String> }");
        fs::write(&src_p, rustc_src).unwrap();
        let rc = std::process::Command::new("rustc").args(["-O", src_p.to_str().unwrap(), "-o", exe_p.to_str().unwrap()]).output().unwrap();
        assert!(rc.status.success(), "rustc failed: {}", String::from_utf8_lossy(&rc.stderr));
        let r_run = std::process::Command::new(&exe_p).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n"), expected_out);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}