//! Wave D2 orthogonal debug-information integration test suite.
//!
//! Anchors the shared `core::debug_info` contract and non-debug zero-overhead baseline,
//! verifies CLI `-g` / `--debug` / `-C debuginfo` / `-C split-debuginfo` / `-C strip`
//! resolution, enforces Win64 zero-bloat byte-for-byte parity, and exercises multi-file
//! `DebugImageInfo` roundtrips across all four native targets.

use rux::core::debug_info::{
    DebugFunctionInfo, DebugImageInfo, DebugInfoLevel, DebugLocalVar, DebugSpanRef, IsaDebugLine,
    IsaFrameUnwind, IsaUnwindOp, LineCol, MirFnDebugMeta, SourceFileTable,
};
use rux::core::rmeta::RmetaHeader;
use rux::core::{OptLevel, Span, TargetTriple};
use rux::emit::{emit_binary, inspect_container_breakdown};
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer};
use rux::syntax::PodParser;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rux_d2w5_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

fn run_rux(args: &[&str]) -> Output {
    Command::new(rux_exe())
        .args(args)
        .output()
        .expect("invoke rux binary")
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[test]
fn t0_debuginfo_contract_size_and_zero_overhead_default() {
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert!(std::mem::size_of::<MirInst>() <= 16);
    assert_eq!(std::mem::size_of::<RmetaHeader>(), 64);

    let src = "fn main() -> i32 {\n    let x: i32 = 42;\n    x\n}\n";
    let table = PodParser::parse_module(src).expect("parse sample");
    let mir = MirLowerer::lower_module(&table, OptLevel::O2);
    assert!(mir.source_files.is_none());
    assert!(mir.functions.iter().all(|f| f.debug_meta.is_none()));

    let linked = StaticLinker::link_standalone(&mir, TargetTriple::X86_64Windows, OptLevel::O2)
        .expect("link default non-debug image");
    assert!(
        linked.debug_info.is_none(),
        "Default non-debug LinkedImage must keep debug_info == None"
    );
}

#[test]
fn t0_source_file_table_multifile_and_guid_determinism() {
    let mut files = SourceFileTable::new();
    let f0 = files.register_file("src/main.rs", "fn main() {\n    foo();\n}\n");
    let f1 = files.register_file("src/foo.rs", "pub fn foo() -> i32 {\r\n    7\r\n}\r\n");

    assert_eq!(files.resolve_span(DebugSpanRef::new(f0, 16, 22)), LineCol::new(2, 5));
    assert_eq!(files.resolve_span(DebugSpanRef::new(f1, 27, 28)), LineCol::new(2, 5));
    assert_eq!(DebugInfoLevel::from_rustc_arg("2"), Some(DebugInfoLevel::Full));
    assert_eq!(
        DebugImageInfo::derive_guid(&[0xC3], &files),
        DebugImageInfo::derive_guid(&[0xC3], &files)
    );
}

#[test]
fn w5_cli_rustc_compat_debuginfo_and_split_debuginfo_flags() {
    let split_cases = [
        ("x86_64-pc-windows-msvc", "packed"),
        ("aarch64-apple-darwin", "packed"),
        ("x86_64-unknown-linux-gnu", "off"),
        ("aarch64-unknown-linux-gnu", "off"),
    ];
    for (triple, expected) in split_cases {
        let out = run_rux(&["--target", triple, "--print", "split-debuginfo"]);
        assert!(
            out.status.success(),
            "`--print split-debuginfo` failed for {}: {}",
            triple,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            expected,
            "unexpected split-debuginfo default for {}",
            triple
        );
    }

    let override_out = run_rux(&[
        "--target",
        "x86_64-unknown-linux-gnu",
        "-C",
        "split-debuginfo=unpacked",
        "--print",
        "split-debuginfo",
    ]);
    assert!(override_out.status.success());
    assert_eq!(String::from_utf8_lossy(&override_out.stdout).trim(), "unpacked");

    let tmp = make_temp_dir("rustc_flags");
    let src_path = tmp.0.join("dbg_prog.rs");
    fs::write(
        &src_path,
        "fn helper(v: i32) -> i32 { v * 2 + 2 }\nfn main() -> i32 { helper(20) }\n",
    )
    .expect("write test source");
    let src_str = src_path.to_string_lossy().into_owned();
    let out_dir_str = tmp.0.to_string_lossy().into_owned();

    for (idx, flag_set) in [
        vec!["-g"],
        vec!["-C", "debuginfo=0"],
        vec!["-C", "debuginfo=line-tables-only"],
        vec!["-C", "debuginfo=1"],
        vec!["-C", "debuginfo=2"],
        vec!["-C", "debuginfo=full", "-C", "dwarf-version=5"],
        vec!["-g", "-C", "strip=debuginfo"],
    ]
    .into_iter()
    .enumerate()
    {
        let crate_name = format!("dbg_prog_{}", idx);
        let mut args = vec![
            "--crate-name",
            &crate_name,
            "--crate-type",
            "bin",
            "--out-dir",
            &out_dir_str,
        ];
        args.extend(flag_set.iter().copied());
        args.push(&src_str);

        let compile = run_rux(&args);
        assert!(
            compile.status.success(),
            "rustc-compat compile failed for {:?}: {}",
            flag_set,
            String::from_utf8_lossy(&compile.stderr)
        );

        let exe_ext = if cfg!(windows) { ".exe" } else { "" };
        let exe_path = tmp.0.join(format!("{}{}", crate_name, exe_ext));
        assert!(exe_path.is_file(), "missing output binary `{}`", exe_path.display());
        let run_out = Command::new(&exe_path).output().expect("execute compiled binary");
        assert_eq!(
            run_out.status.code(),
            Some(42),
            "unexpected exit code for {:?}",
            flag_set
        );
    }

    for invalid_flag in [
        "debuginfo=bogus",
        "split-debuginfo=invalid",
        "strip=everything",
        "dwarf-version=3",
    ] {
        let bad = run_rux(&[
            "--crate-name",
            "bad_dbg",
            "--out-dir",
            &out_dir_str,
            "-C",
            invalid_flag,
            &src_str,
        ]);
        assert!(
            !bad.status.success(),
            "expected error for invalid `-C {}`",
            invalid_flag
        );
    }
}

#[test]
fn w5_cli_rux_build_and_run_debug_flags() {
    let tmp = make_temp_dir("rux_build_run");
    let src_path = tmp.0.join("app.rs");
    fs::write(
        &src_path,
        "fn add_one(n: i32) -> i32 { n + 1 }\nfn main() -> i32 { add_one(40) }\n",
    )
    .expect("write app.rs");
    let src_str = src_path.to_string_lossy().into_owned();

    let host_variants: &[&[&str]] = &[
        &["-g"],
        &["--debug"],
        &["--debuginfo=line-tables-only"],
        &["-C", "debuginfo=1", "-C", "split-debuginfo=packed"],
    ];

    for (idx, flags) in host_variants.iter().enumerate() {
        let exe_path = tmp.0.join(if cfg!(windows) {
            format!("app_{}.exe", idx)
        } else {
            format!("app_{}", idx)
        });
        let exe_str = exe_path.to_string_lossy().into_owned();
        let mut args = vec!["build", &src_str, "--opt", "--no-cache", "--out", &exe_str];
        args.extend(flags.iter().copied());
        let out = run_rux(&args);
        assert!(
            out.status.success(),
            "`rux build {:?}` failed:\nstdout: {}\nstderr: {}",
            flags,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let exec = Command::new(&exe_path).output().expect("run built binary");
        assert_eq!(exec.status.code(), Some(41));
    }

    for run_flag in ["-g", "--debug"] {
        let out = run_rux(&["run", &src_str, "--opt", "--no-cache", run_flag]);
        assert!(
            out.status.success(),
            "`rux run {}` failed:\nstderr: {}",
            run_flag,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("=> 41"),
            "`rux run {}` missing expected result in stdout:\n{}",
            run_flag,
            stdout
        );
    }

    let cross_targets = [
        ("x86_64-windows", "out.exe", b"MZ".as_slice()),
        ("x86_64-linux", "out.x64.elf", b"\x7FELF".as_slice()),
        ("aarch64-linux", "out.arm64.elf", b"\x7FELF".as_slice()),
        ("aarch64-macos", "out.arm64.macho", &0xFEED_FACFu32.to_le_bytes()[..]),
    ];
    for (target_name, fname, expected_magic) in cross_targets {
        let out_file = tmp.0.join(fname);
        let out_str = out_file.to_string_lossy().into_owned();
        let out = run_rux(&[
            "build",
            &src_str,
            "--opt",
            "--no-cache",
            "-g",
            "--target",
            target_name,
            "--out",
            &out_str,
        ]);
        assert!(
            out.status.success(),
            "`rux build -g --target {}` failed: {}",
            target_name,
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&out_file).expect("read cross-target output");
        assert!(
            bytes.starts_with(expected_magic),
            "target {} output missing expected magic header",
            target_name
        );
    }
}

#[test]
fn w5_zero_bloat_byte_for_byte_gate_default_non_debug() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let tmp = make_temp_dir("zero_bloat");
    let cases = [
        ("samples/showcase.rs", "showcase.exe", 2048usize),
        ("samples/telemetry_engine", "telemetry_engine.exe", 4608usize),
        ("samples/rpn_calc", "rpn_calc.exe", 8704usize),
    ];

    for (rel_input, out_name, max_bytes) in cases {
        let input_path = manifest_dir.join(rel_input);
        let input_str = input_path.to_string_lossy().into_owned();
        let default_exe = tmp.0.join(format!("default_{}", out_name));
        let explicit_zero_exe = tmp.0.join(format!("zero_{}", out_name));
        let default_str = default_exe.to_string_lossy().into_owned();
        let zero_str = explicit_zero_exe.to_string_lossy().into_owned();

        let out_default = run_rux(&[
            "build",
            &input_str,
            "--opt",
            "--no-cache",
            "--target",
            "x86_64-windows",
            "--out",
            &default_str,
        ]);
        assert!(
            out_default.status.success(),
            "default build failed for {}: {}",
            rel_input,
            String::from_utf8_lossy(&out_default.stderr)
        );

        let out_zero = run_rux(&[
            "build",
            &input_str,
            "--opt",
            "--no-cache",
            "--target",
            "x86_64-windows",
            "-C",
            "debuginfo=0",
            "--out",
            &zero_str,
        ]);
        assert!(
            out_zero.status.success(),
            "debuginfo=0 build failed for {}: {}",
            rel_input,
            String::from_utf8_lossy(&out_zero.stderr)
        );

        let default_bytes = fs::read(&default_exe).expect("read default PE");
        let zero_bytes = fs::read(&explicit_zero_exe).expect("read debuginfo=0 PE");
        assert!(
            default_bytes.len() <= max_bytes,
            "`{}` Win64 PE size {} B exceeded budget {} B",
            rel_input,
            default_bytes.len(),
            max_bytes
        );
        assert_eq!(
            default_bytes, zero_bytes,
            "`{}` default build and `-C debuginfo=0` must be byte-for-byte identical",
            rel_input
        );
    }

    let sample_src = fs::read_to_string(manifest_dir.join("samples/showcase.rs")).unwrap();
    let ast = PodParser::parse_module(&sample_src).expect("parse showcase");
    let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
    for target in TargetTriple::ALL {
        let img = StaticLinker::link_standalone(&mir, target, OptLevel::O2).expect("link showcase");
        assert!(img.debug_info.is_none());

        let mut baseline_clone = img.clone();
        baseline_clone.debug_info = None;
        let bin_a = emit_binary(&img, 10, 4).expect("emit baseline");
        let bin_b = emit_binary(&baseline_clone, 10, 4).expect("emit explicit none");
        assert_eq!(bin_a.bytes, bin_b.bytes);
        let breakdown = inspect_container_breakdown(&img).expect("container breakdown");
        assert_eq!(breakdown.total_bytes, bin_a.bytes.len());

        match target {
            TargetTriple::X86_64Windows => {
                assert!(bin_a.bytes.len() <= 2048);
                let pe_off = read_u32_le(&bin_a.bytes, 0x3C) as usize;
                // OptionalHeader64 DataDirectory starts at PE + 24 + 112 = PE + 136.
                let dd_base = pe_off + 24 + 112;
                let exc_size = read_u32_le(&bin_a.bytes, dd_base + 3 * 8 + 4);
                let dbg_size = read_u32_le(&bin_a.bytes, dd_base + 6 * 8 + 4);
                assert_eq!(exc_size, 0, "default PE must have empty EXCEPTION directory");
                assert_eq!(dbg_size, 0, "default PE must have empty DEBUG directory");
            }
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
                assert_eq!(read_u64_le(&bin_a.bytes, 40), 0, "default ELF e_shoff must be 0");
                assert_eq!(read_u16_le(&bin_a.bytes, 60), 0, "default ELF e_shnum must be 0");
            }
            TargetTriple::AArch64MacOS => {
                assert_eq!(read_u32_le(&bin_a.bytes, 0), 0xFEED_FACF);
            }
        }
    }
}

#[test]
fn w5_debug_image_info_multifile_roundtrip_and_structural_emit_readiness() {
    let mut files = SourceFileTable::new();
    let f_main = files.register_file(
        "src/main.rs",
        "mod math;\nfn main() -> i32 {\n    let a: i32 = 10;\n    math::calc(a)\n}\n",
    );
    let f_math = files.register_file(
        "src\\math.rs",
        "pub fn calc(x: i32) -> i32 {\r\n    let y: i32 = x + 32;\r\n    y\r\n}\r\n",
    );
    assert_eq!(files.len(), 2);
    assert_eq!(files.find_by_path("src/main.rs"), Some(f_main));
    assert_eq!(files.find_by_path("src\\math.rs"), Some(f_math));
    assert_eq!(
        files.get(f_math).unwrap().split_dir_and_name(),
        ("src", "math.rs")
    );

    let mut fn_meta = MirFnDebugMeta {
        file_id: f_main,
        decl_span: DebugSpanRef::new(f_main, 10, 27),
        ..MirFnDebugMeta::default()
    };
    fn_meta.record_loc(0, DebugSpanRef::new(f_main, 33, 49));
    fn_meta.record_loc(1, DebugSpanRef::new(f_main, 33, 49));
    fn_meta.record_loc(2, DebugSpanRef::new(f_main, 54, 67));
    assert_eq!(fn_meta.locs.len(), 2);
    assert_eq!(fn_meta.lookup_loc(1), Some(DebugSpanRef::new(f_main, 33, 49)));
    assert_eq!(fn_meta.lookup_loc(5), Some(DebugSpanRef::new(f_main, 54, 67)));

    fn_meta.remap_inst_indices(|old| match old {
        0 => Some(0),
        2 => Some(1),
        _ => None,
    });
    assert_eq!(fn_meta.locs.len(), 2);
    assert_eq!(fn_meta.lookup_loc(1), Some(DebugSpanRef::new(f_main, 54, 67)));

    let unwind_x64 = IsaFrameUnwind {
        prologue_size: 8,
        stack_alloc: 32,
        saved_regs: vec![5, 3],
        ops: vec![
            IsaUnwindOp::PushReg {
                code_offset: 1,
                reg: 5,
            },
            IsaUnwindOp::SetFp {
                code_offset: 4,
                fp_reg: 5,
                fp_offset: 0,
            },
            IsaUnwindOp::SubSp {
                code_offset: 8,
                bytes: 32,
            },
        ],
    };

    let main_info = DebugFunctionInfo {
        symbol_name: "main".to_string(),
        code_offset: 0,
        code_size: 32,
        file_id: f_main,
        decl_line: 2,
        decl_col: 1,
        lines: vec![
            IsaDebugLine {
                code_offset: 16,
                file_id: f_main,
                line: 4,
                col: 5,
            },
            IsaDebugLine {
                code_offset: 8,
                file_id: f_main,
                line: 3,
                col: 5,
            },
        ],
        locals: vec![DebugLocalVar {
            name: "a".to_string(),
            slot: 0,
            type_name: "i32".to_string(),
            is_param: false,
            span: DebugSpanRef::new(f_main, 33, 49),
        }],
        unwind: Some(unwind_x64),
    };
    let calc_info = DebugFunctionInfo {
        symbol_name: "math::calc".to_string(),
        code_offset: 32,
        code_size: 24,
        file_id: f_math,
        decl_line: 1,
        decl_col: 1,
        lines: vec![IsaDebugLine {
            code_offset: 4,
            file_id: f_math,
            line: 2,
            col: 5,
        }],
        locals: vec![DebugLocalVar {
            name: "x".to_string(),
            slot: 0,
            type_name: "i32".to_string(),
            is_param: true,
            span: DebugSpanRef::new(f_math, 12, 18),
        }],
        unwind: Some(IsaFrameUnwind {
            prologue_size: 8,
            stack_alloc: 16,
            saved_regs: vec![29, 30],
            ops: vec![IsaUnwindOp::SaveRegPair {
                code_offset: 4,
                reg1: 29,
                reg2: 30,
                sp_offset: 0,
            }],
        }),
    };

    let guid_a = DebugImageInfo::derive_guid(&[0xC3; 56], &files);
    let guid_b = DebugImageInfo::derive_guid(&[0x90; 56], &files);
    assert_ne!(guid_a, guid_b);
    assert_eq!(guid_a[6] & 0xF0, 0x40);
    assert_eq!(guid_a[8] & 0xC0, 0x80);

    let mut dbg = DebugImageInfo {
        level: DebugInfoLevel::Full,
        dwarf_version: 4,
        source_files: files,
        functions: vec![calc_info, main_info],
        image_guid: guid_a,
        pdb_age: 1,
    };
    dbg.sort_functions_by_offset();
    assert_eq!(dbg.functions[0].symbol_name, "main");
    assert_eq!(dbg.functions[1].symbol_name, "math::calc");
    assert_eq!(dbg.total_line_entries(), 3);
    assert_eq!(dbg.resolve_code_location(12), Some((f_main, LineCol::new(3, 5))));
    assert_eq!(dbg.resolve_code_location(20), Some((f_main, LineCol::new(4, 5))));
    assert_eq!(dbg.resolve_code_location(36), Some((f_math, LineCol::new(2, 5))));
    assert_eq!(dbg.resolve_code_location(32), Some((f_math, LineCol::new(1, 1))));
    assert!(dbg.resolve_code_location(999).is_none());

    let src = "fn main() -> i32 { 42 }\n";
    let ast = PodParser::parse_module(src).expect("parse");
    let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
    for target in TargetTriple::ALL {
        let mut linked = StaticLinker::link_standalone(&mir, target, OptLevel::O2).expect("link");
        linked.debug_info = Some(dbg.clone());
        let emitted = emit_binary(&linked, 0, 0).expect("emit with attached DebugImageInfo");
        let expected_magic: &[u8] = match target {
            TargetTriple::X86_64Windows => b"MZ",
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => b"\x7FELF",
            TargetTriple::AArch64MacOS => &0xFEED_FACFu32.to_le_bytes()[..],
        };
        assert!(
            emitted.bytes.starts_with(expected_magic),
            "unexpected magic for target {}",
            target.as_str()
        );
    }
}
