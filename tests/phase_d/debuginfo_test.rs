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
use rux::core::hash::sha256;
use rux::core::rmeta::RmetaHeader;
use rux::core::{OptLevel, Span, TargetTriple};
use rux::emit::elf::dwarf::{decode_dwarf_line_table, extract_elf_section};
use rux::emit::macho::dwarf_dsym::{decode_dwarf_v4_line_program, extract_macho_section};
use rux::emit::{emit_binary, emit_binary_with_debug_sidecar, inspect_container_breakdown};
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

fn read_u32_be(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

struct DecodedPdbSummary {
    guid: [u8; 16],
    pub_names: Vec<String>,
    line_records: Vec<(String, u32, u32, u32)>,
}

fn decode_msf7_pdb(pdb: &[u8]) -> DecodedPdbSummary {
    assert_eq!(&pdb[0..32], b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0");
    let page_size = read_u32_le(pdb, 32) as usize;
    let num_blocks = read_u32_le(pdb, 40) as usize;
    assert_eq!(pdb.len(), num_blocks * page_size);
    let dir_bytes = read_u32_le(pdb, 44) as usize;
    let map_off = (read_u32_le(pdb, 52) as usize) * page_size;
    let mut dir = Vec::with_capacity(dir_bytes);
    for i in 0..dir_bytes.div_ceil(page_size) {
        let p = read_u32_le(pdb, map_off + i * 4) as usize;
        let take = (dir_bytes - dir.len()).min(page_size);
        dir.extend_from_slice(&pdb[p * page_size..p * page_size + take]);
    }
    let n_streams = read_u32_le(&dir, 0) as usize;
    let sizes: Vec<usize> = (0..n_streams)
        .map(|s| read_u32_le(&dir, 4 + s * 4) as usize)
        .collect();
    let mut cursor = 4 + n_streams * 4;
    let mut streams = Vec::with_capacity(n_streams);
    for sz in sizes {
        if sz == 0 || sz == u32::MAX as usize {
            streams.push(Vec::new());
            continue;
        }
        let mut buf = Vec::with_capacity(sz);
        for _ in 0..sz.div_ceil(page_size) {
            let p = read_u32_le(&dir, cursor) as usize;
            cursor += 4;
            let take = (sz - buf.len()).min(page_size);
            buf.extend_from_slice(&pdb[p * page_size..p * page_size + take]);
        }
        streams.push(buf);
    }

    let mut guid = [0u8; 16];
    guid.copy_from_slice(&streams[1][12..28]);

    let s5 = &streams[5];
    let str_buf_len = read_u32_le(s5, 8) as usize;
    let str_buf = &s5[12..12 + str_buf_len];

    let s6 = &streams[6];
    let mut pub_names = Vec::new();
    let mut p = 0usize;
    while p < s6.len() {
        let reclen = read_u16_le(s6, p) as usize;
        let nul = s6[p + 14..p + 2 + reclen].iter().position(|&c| c == 0).unwrap();
        pub_names.push(
            std::str::from_utf8(&s6[p + 14..p + 14 + nul])
                .unwrap()
                .to_string(),
        );
        p += 2 + reclen;
    }

    let s7 = &streams[7];
    let c13_start = 4 + 2 + read_u16_le(s7, 4) as usize;
    assert_eq!(read_u32_le(s7, c13_start), 0x0000_00F4);
    let chk_len = read_u32_le(s7, c13_start + 4) as usize;
    let chk_bytes = &s7[c13_start + 8..c13_start + 8 + chk_len];

    let mut line_records = Vec::new();
    let mut pos = c13_start + 8 + chk_len;
    while pos < s7.len() {
        assert_eq!(read_u32_le(s7, pos), 0x0000_00F2);
        let sub_len = read_u32_le(s7, pos + 4) as usize;
        let sub = &s7[pos + 8..pos + 8 + sub_len];
        let fn_off = read_u32_le(sub, 0);
        let mut blk_off = 12usize;
        while blk_off + 12 <= sub.len() {
            let chk_off = read_u32_le(sub, blk_off) as usize;
            let n_lines = read_u32_le(sub, blk_off + 4) as usize;
            let blk_size = read_u32_le(sub, blk_off + 8) as usize;
            let name_off = read_u32_le(chk_bytes, chk_off) as usize;
            let nul = str_buf[name_off..].iter().position(|&b| b == 0).unwrap();
            let file_path = std::str::from_utf8(&str_buf[name_off..name_off + nul])
                .unwrap()
                .to_string();
            let line_base = blk_off + 12;
            let col_base = line_base + n_lines * 8;
            for i in 0..n_lines {
                let code_off = fn_off + read_u32_le(sub, line_base + i * 8);
                let line = read_u32_le(sub, line_base + i * 8 + 4) & 0x00FF_FFFF;
                let col = read_u16_le(sub, col_base + i * 4) as u32;
                line_records.push((file_path.clone(), code_off, line, col));
            }
            blk_off += blk_size;
        }
        pos += 8 + sub_len;
    }

    DecodedPdbSummary {
        guid,
        pub_names,
        line_records,
    }
}

fn verify_pe_pdb_roundtrip(
    pe_bytes: &[u8],
    pdb_bytes: &[u8],
    expected_pdb_name: &str,
    expected_lines: &[(&str, u32, u32)],
) {
    assert!(pe_bytes.starts_with(b"MZ"));
    let pe_off = read_u32_le(pe_bytes, 0x3C) as usize;
    let num_secs = read_u16_le(pe_bytes, pe_off + 6) as usize;
    assert!(num_secs >= 4, "debug PE must contain .text/.idata/.rdata/.pdata");
    let dd_base = pe_off + 24 + 112;
    let exc_size = read_u32_le(pe_bytes, dd_base + 3 * 8 + 4);
    let dbg_rva = read_u32_le(pe_bytes, dd_base + 6 * 8);
    let dbg_size = read_u32_le(pe_bytes, dd_base + 6 * 8 + 4);
    assert!(exc_size >= 12, "PE .pdata EXCEPTION_TABLE must be populated");
    assert_eq!(dbg_size, 28);

    let mut rdata_sec = None;
    let sec_table = pe_off + 24 + 240;
    for i in 0..num_secs {
        let s = sec_table + i * 40;
        if &pe_bytes[s..s + 6] == b".rdata" {
            let rva = read_u32_le(pe_bytes, s + 12);
            let raw = read_u32_le(pe_bytes, s + 20) as usize;
            rdata_sec = Some((rva, raw));
            break;
        }
    }
    let (rdata_rva, rdata_raw) = rdata_sec.expect("PE .rdata section");
    let dbg_off = rdata_raw + (dbg_rva - rdata_rva) as usize;
    let rsds_off = read_u32_le(pe_bytes, dbg_off + 24) as usize;
    assert_eq!(&pe_bytes[rsds_off..rsds_off + 4], b"RSDS");
    let rsds_guid = &pe_bytes[rsds_off + 4..rsds_off + 20];
    let name_bytes = expected_pdb_name.as_bytes();
    assert_eq!(
        &pe_bytes[rsds_off + 24..rsds_off + 24 + name_bytes.len()],
        name_bytes
    );

    let pdb = decode_msf7_pdb(pdb_bytes);
    assert_eq!(rsds_guid, &pdb.guid);
    assert!(pdb.pub_names.iter().any(|n| n == "main"));
    for &(exp_file, exp_line, exp_col) in expected_lines {
        assert!(
            pdb.line_records
                .iter()
                .any(|(f, _, l, c)| f.ends_with(exp_file) && *l == exp_line && *c == exp_col),
            "PDB missing expected location ({}, {}, {}); got {:?}",
            exp_file,
            exp_line,
            exp_col,
            pdb.line_records
        );
    }
}

fn verify_elf_dwarf_roundtrip(elf_bytes: &[u8], expected_lines: &[(&str, u32, u32)]) {
    assert!(elf_bytes.starts_with(b"\x7FELF"));
    for sec in [".symtab", ".strtab", ".eh_frame", ".debug_info", ".debug_abbrev", ".debug_str", ".debug_line"] {
        let slice = extract_elf_section(elf_bytes, sec)
            .unwrap_or_else(|| panic!("ELF missing `{}` section", sec));
        assert!(!slice.is_empty(), "ELF section `{}` is empty", sec);
    }
    let debug_line = extract_elf_section(elf_bytes, ".debug_line").unwrap();
    let decoded = decode_dwarf_line_table(debug_line).expect("decode ELF .debug_line");
    for row in decoded.rows.iter().filter(|r| !r.end_sequence) {
        let resolved = decoded.lookup_addr(row.address).expect("lookup ELF row address");
        assert_eq!(resolved, (row.file_id, row.line, row.col));
    }
    for &(exp_file, exp_line, exp_col) in expected_lines {
        assert!(
            decoded.rows.iter().any(|r| {
                !r.end_sequence
                    && decoded
                        .files
                        .get(r.file_id as usize)
                        .is_some_and(|f| {
                            let full = if f.dir.is_empty() {
                                f.name.clone()
                            } else {
                                format!("{}/{}", f.dir, f.name)
                            };
                            full.ends_with(exp_file)
                        })
                    && r.line == exp_line
                    && r.col == exp_col
            }),
            "ELF .debug_line missing ({}, {}, {}); files={:?}, rows={:?}",
            exp_file,
            exp_line,
            exp_col,
            decoded.files,
            decoded.rows
        );
    }
}

fn verify_macho_dsym_roundtrip(
    macho_bytes: &[u8],
    dsym_bytes: &[u8],
    expected_lines: &[(&str, u32, u32)],
) {
    assert_eq!(read_u32_le(macho_bytes, 0), 0xFEED_FACF);
    assert_eq!(read_u32_le(dsym_bytes, 0), 0xFEED_FACF);
    assert_eq!(read_u32_le(dsym_bytes, 12), 10); // MH_DSYM

    let find_cmd = |bytes: &[u8], target_cmd: u32| -> Option<usize> {
        let ncmds = read_u32_le(bytes, 16) as usize;
        let mut off = 32usize;
        for _ in 0..ncmds {
            let cmd = read_u32_le(bytes, off);
            let cmdsize = read_u32_le(bytes, off + 4) as usize;
            if cmd == target_cmd {
                return Some(off);
            }
            off += cmdsize;
        }
        None
    };

    let main_uuid_off = find_cmd(macho_bytes, 0x1B).expect("main LC_UUID");
    let dsym_uuid_off = find_cmd(dsym_bytes, 0x1B).expect("dsym LC_UUID");
    assert_eq!(
        &macho_bytes[main_uuid_off + 8..main_uuid_off + 24],
        &dsym_bytes[dsym_uuid_off + 8..dsym_uuid_off + 24]
    );

    let sym_off = find_cmd(macho_bytes, 0x02).expect("LC_SYMTAB");
    assert!(read_u32_le(macho_bytes, sym_off + 12) >= 2, "LC_SYMTAB must have function symbols");
    let eh = extract_macho_section(macho_bytes, "__TEXT", "__eh_frame").expect("__TEXT,__eh_frame");
    assert!(!eh.is_empty());

    let sig_cmd = find_cmd(macho_bytes, 0x1D).expect("LC_CODE_SIGNATURE");
    let sig_off = read_u32_le(macho_bytes, sig_cmd + 8) as usize;
    let sig_sz = read_u32_le(macho_bytes, sig_cmd + 12) as usize;
    assert_eq!(sig_off + sig_sz, macho_bytes.len());
    let cd_off = sig_off + read_u32_be(macho_bytes, sig_off + 16) as usize;
    let hash_off = cd_off + read_u32_be(macho_bytes, cd_off + 16) as usize;
    for (idx, page) in macho_bytes[..sig_off].chunks(4096).enumerate() {
        assert_eq!(
            &macho_bytes[hash_off + idx * 32..hash_off + (idx + 1) * 32],
            &sha256(page)
        );
    }

    let d_line = extract_macho_section(dsym_bytes, "__DWARF", "__debug_line").expect("__debug_line");
    let (files, rows) = decode_dwarf_v4_line_program(d_line).expect("decode Mach-O __debug_line");
    for &(exp_file, exp_line, exp_col) in expected_lines {
        assert!(
            rows.iter().any(|r| {
                !r.end_sequence
                    && files
                        .get(r.file_id as usize)
                        .is_some_and(|f| f.ends_with(exp_file))
                    && r.line == exp_line
                    && r.col == exp_col
            }),
            "Mach-O dSYM __debug_line missing ({}, {}, {}); files={:?}, rows={:?}",
            exp_file,
            exp_line,
            exp_col,
            files,
            rows
        );
    }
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
        if linked.code.len() < 56 {
            linked.code.resize(56, 0xC3);
        }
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

#[test]
fn d2_e2e_multifile_source_with_g_decodes_exact_file_line_col_all_targets() {
    let math_src = "pub fn calc(x: i32) -> i32 {\n    let doubled: i32 = x * 2;\n    doubled + 2\n}\n";
    let main_src = "mod math;\nfn main() -> i32 {\n    let val: i32 = math::calc(20);\n    val\n}\n";

    let math_ast = PodParser::parse_module(math_src).expect("parse math.rs");
    let main_ast = PodParser::parse_module(main_src).expect("parse main.rs");
    let expected = [
        ("src/math.rs", 2u32, 5u32),
        ("src/math.rs", 3u32, 5u32),
        ("src/main.rs", 3u32, 31u32),
        ("src/main.rs", 4u32, 5u32),
    ];

    let tmp = make_temp_dir("e2e_multifile_g");
    for target in TargetTriple::ALL {
        let mir = MirLowerer::lower_program_with_debug(
            "__entry__",
            &[
                ("__entry__", "src/main.rs", main_src, &main_ast),
                ("math", "src/math.rs", math_src, &math_ast),
            ],
            OptLevel::O0,
            target,
            DebugInfoLevel::Full,
        );
        let linked = StaticLinker::link_standalone(&mir, target, OptLevel::O0)
            .expect("link multifile debug");
        assert!(linked.debug_info.is_some());

        let (bin, sidecar) =
            emit_binary_with_debug_sidecar(&linked, 0, 0, "multi_e2e.pdb").expect("emit");
        match target {
            TargetTriple::X86_64Windows => {
                let pdb = sidecar.expect("Win64 must emit .pdb sidecar");
                verify_pe_pdb_roundtrip(&bin.bytes, &pdb, "multi_e2e.pdb", &expected);
                #[cfg(windows)]
                {
                    let exe = tmp.0.join("multi_e2e.exe");
                    bin.write_to_file(&exe).expect("write exe");
                    let out = Command::new(&exe).output().expect("run multi_e2e.exe");
                    assert_eq!(out.status.code(), Some(42));
                }
            }
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
                assert!(sidecar.is_none());
                verify_elf_dwarf_roundtrip(&bin.bytes, &expected);
            }
            TargetTriple::AArch64MacOS => {
                let dsym = sidecar.expect("macOS must emit MH_DSYM sidecar");
                verify_macho_dsym_roundtrip(&bin.bytes, &dsym, &expected);
            }
        }
    }
}

#[test]
fn d2_e2e_cli_rux_build_and_rustc_g_sidecars_and_line_roundtrip() {
    let tmp = make_temp_dir("e2e_cli_sidecars");
    let src_dir = tmp.0.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    let math_path = src_dir.join("math.rs");
    let main_path = src_dir.join("main.rs");
    fs::write(
        &math_path,
        "pub fn calc(x: i32) -> i32 {\n    let doubled: i32 = x * 2;\n    doubled + 2\n}\n",
    )
    .expect("write math.rs");
    fs::write(
        &main_path,
        "mod math;\nfn main() -> i32 {\n    let val: i32 = math::calc(20);\n    val\n}\n",
    )
    .expect("write main.rs");

    let expected = [
        ("src/math.rs", 2u32, 5u32),
        ("src/math.rs", 3u32, 5u32),
        ("src/main.rs", 3u32, 31u32),
        ("src/main.rs", 4u32, 5u32),
    ];
    let main_str = main_path.to_string_lossy().into_owned();

    // 1. `rux build -g` across all 4 targets
    let win_exe = tmp.0.join("cli_app.exe");
    let win_out = run_rux(&[
        "build",
        &main_str,
        "--no-cache",
        "-g",
        "--target",
        "x86_64-windows",
        "--out",
        &win_exe.to_string_lossy(),
    ]);
    assert!(
        win_out.status.success(),
        "rux build -g windows failed: {}",
        String::from_utf8_lossy(&win_out.stderr)
    );
    let win_pdb = tmp.0.join("cli_app.pdb");
    assert!(win_pdb.is_file(), "expected cli_app.pdb sidecar");
    verify_pe_pdb_roundtrip(
        &fs::read(&win_exe).unwrap(),
        &fs::read(&win_pdb).unwrap(),
        "cli_app.pdb",
        &expected,
    );
    #[cfg(windows)]
    {
        let exec = Command::new(&win_exe).output().expect("run cli_app.exe");
        assert_eq!(exec.status.code(), Some(42));
    }

    for (triple, fname) in [
        ("x86_64-linux", "cli_app.x64.elf"),
        ("aarch64-linux", "cli_app.arm64.elf"),
    ] {
        let elf_path = tmp.0.join(fname);
        let out = run_rux(&[
            "build",
            &main_str,
            "--no-cache",
            "-g",
            "--target",
            triple,
            "--out",
            &elf_path.to_string_lossy(),
        ]);
        assert!(out.status.success(), "rux build -g {} failed", triple);
        verify_elf_dwarf_roundtrip(&fs::read(&elf_path).unwrap(), &expected);
    }

    let macho_path = tmp.0.join("cli_app.arm64.macho");
    let mac_out = run_rux(&[
        "build",
        &main_str,
        "--no-cache",
        "-g",
        "--target",
        "aarch64-macos",
        "--out",
        &macho_path.to_string_lossy(),
    ]);
    assert!(mac_out.status.success(), "rux build -g macos failed");
    let dsym_plist = tmp.0.join("cli_app.arm64.macho.dSYM/Contents/Info.plist");
    let dsym_bin = tmp
        .0
        .join("cli_app.arm64.macho.dSYM/Contents/Resources/DWARF/cli_app.arm64.macho");
    assert!(dsym_plist.is_file(), "missing Info.plist inside .dSYM");
    assert!(dsym_bin.is_file(), "missing DWARF payload inside .dSYM");
    verify_macho_dsym_roundtrip(
        &fs::read(&macho_path).unwrap(),
        &fs::read(&dsym_bin).unwrap(),
        &expected,
    );

    // 2. `rux rustc -g` on host target
    let rustc_dir = tmp.0.join("rustc_out");
    fs::create_dir_all(&rustc_dir).unwrap();
    let rustc_out = run_rux(&[
        "--crate-name",
        "rustc_dbg_app",
        "--crate-type",
        "bin",
        "-g",
        "--out-dir",
        &rustc_dir.to_string_lossy(),
        &main_str,
    ]);
    assert!(
        rustc_out.status.success(),
        "rustc-compat -g failed: {}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
    #[cfg(windows)]
    {
        let exe = rustc_dir.join("rustc_dbg_app.exe");
        let pdb = rustc_dir.join("rustc_dbg_app.pdb");
        assert!(exe.is_file() && pdb.is_file());
        verify_pe_pdb_roundtrip(
            &fs::read(&exe).unwrap(),
            &fs::read(&pdb).unwrap(),
            "rustc_dbg_app.pdb",
            &[("math.rs", 2, 5), ("main.rs", 3, 31)],
        );
        let exec = Command::new(&exe).output().expect("run rustc_dbg_app.exe");
        assert_eq!(exec.status.code(), Some(42));
    }

    let img_src = "fn main() -> i32 {\n    let x: i32 = 42;\n    x\n}\n";
    let img_ast = PodParser::parse_module(img_src).expect("parse");
    let mir_dbg = MirLowerer::lower_module_with_debug(&img_ast, "src/main.rs", img_src, OptLevel::O0, DebugInfoLevel::Full);
    assert!(StaticLinker::link_with_debug_level(&mir_dbg, TargetTriple::X86_64Windows, OptLevel::O2, DebugInfoLevel::None).unwrap().debug_info.is_none());
    let linked_dbg = StaticLinker::link_with_debug_level(&mir_dbg, TargetTriple::X86_64Linux, OptLevel::O0, DebugInfoLevel::Full).unwrap();
    let dbg = linked_dbg.debug_info.as_ref().expect("debug_info");
    assert_eq!(dbg.resolve_code_location(dbg.functions[0].code_offset + dbg.functions[0].lines[0].code_offset).unwrap().0, 0);
}
