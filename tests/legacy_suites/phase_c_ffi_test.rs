//! # Phase C1 End-to-End FFI, C ABI, Cross-Target Container & Zero-Bloat Tests
//!
//! Exercises the full Wave C1 pipeline from `PodParser` (`CfgEnv`) -> `SemaAnalyzer` ->
//! `MirLowerer` -> `StaticLinker` (`CAbiEmitContext`) -> `PeEmitter`/`ElfEmitter`/`MachOEmitter`
//! and `JitExecutor`, plus `#![no_std]` zero-bloat size regression bounds.

use rux::core::ext_meta::CfgEnv;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, JitExecutor};
use rux::link::StaticLinker;
use rux::mir::MirLowerer;
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rux_phase_c_{}_{}_{}", tag, std::process::id(), nanos));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    TempDirGuard(dir)
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_wave_c1_cross_target_extern_c_to_pe_elf_macho_containers() {
    let src = r#"
        #[cfg(target_os = "windows")]
        #[link(name = "kernel32")]
        extern "system" {
            fn MulDiv(n: i32, num: i32, den: i32) -> i32;
        }

        #[cfg(unix)]
        #[link(name = "c")]
        extern "C" {
            fn abs(x: i32) -> i32;
        }

        #[no_mangle]
        pub extern "C" fn rux_add(a: i32, b: i32) -> i32 {
            a + b
        }

        #[cfg(target_os = "windows")]
        fn main() -> i32 {
            unsafe { MulDiv(6, 7, 1) }
        }

        #[cfg(unix)]
        fn main() -> i32 {
            unsafe { abs(-42) }
        }
    "#;

    for target in TargetTriple::ALL {
        let cfg = CfgEnv::new(target);
        let mut ast = PodParser::parse_module_with_cfg(src, &cfg)
            .unwrap_or_else(|e| panic!("parse failed for {}: {:?}", target.as_str(), e));
        populate_ast_view_masks(&mut ast);
        let sema = SemaAnalyzer::analyze(&ast);
        assert!(
            sema.is_ok(),
            "sema failed for {}: {:?}",
            target.as_str(),
            sema.diagnostics
        );

        let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
        assert_eq!(mir.extern_imports.len(), 1, "expected 1 extern import on {}", target.as_str());
        assert!(
            !mir.c_abi_sigs.is_empty(),
            "expected non-empty c_abi_sigs on {}",
            target.as_str()
        );

        let image = StaticLinker::link_standalone(&mir, target, OptLevel::O2)
            .unwrap_or_else(|e| panic!("link failed for {}: {}", target.as_str(), e));
        assert!(
            !image.ext_dyn_imports.is_empty(),
            "expected dynamic imports on {}",
            target.as_str()
        );
        assert!(
            image.exports.iter().any(|e| e.name == "rux_add"),
            "expected exported symbol `rux_add` on {}",
            target.as_str()
        );

        let bin = emit_binary(&image, 0, 0)
            .unwrap_or_else(|e| panic!("emit_binary failed for {}: {}", target.as_str(), e));
        match target {
            TargetTriple::X86_64Windows => {
                assert!(bin.bytes.starts_with(b"MZ"), "expected MZ PE header");
                assert!(contains_subslice(&bin.bytes, b"MulDiv"));
                assert!(contains_subslice(&bin.bytes, b"rux_add"));
            }
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
                assert!(bin.bytes.starts_with(b"\x7fELF"), "expected ELF header");
                assert!(contains_subslice(&bin.bytes, b"libc.so.6"));
                assert!(contains_subslice(&bin.bytes, b"abs"));
                assert!(contains_subslice(&bin.bytes, b"rux_add"));
            }
            TargetTriple::AArch64MacOS => {
                assert_eq!(&bin.bytes[0..4], &0xFEED_FACFu32.to_le_bytes());
                assert!(contains_subslice(&bin.bytes, b"libSystem.B.dylib"));
                assert!(contains_subslice(&bin.bytes, b"abs"));
                assert!(contains_subslice(&bin.bytes, b"rux_add"));
            }
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn test_wave_c1_win64_real_kernel32_jit_and_pe_execution() {
    let kernel_only_src = r#"
        #[link(name = "kernel32")]
        extern "system" {
            fn MulDiv(n_number: i32, n_numerator: i32, n_denominator: i32) -> i32;
            fn GetCurrentProcessId() -> u32;
        }

        fn main() -> i32 {
            let prod = unsafe { MulDiv(6, 7, 1) };
            let pid = unsafe { GetCurrentProcessId() };
            if pid > 0 { prod } else { 0 }
        }
    "#;
    let mut k_ast = PodParser::parse_module(kernel_only_src).expect("kernel32 sample must parse");
    populate_ast_view_masks(&mut k_ast);
    assert!(SemaAnalyzer::analyze(&k_ast).is_ok());
    let k_mir = MirLowerer::lower_module(&k_ast, OptLevel::O2);
    let k_jit = StaticLinker::link_host_jit(&k_mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("kernel32 JIT link must succeed");
    let (k_ret, _, _) = JitExecutor::execute(&k_jit, 0, 0).expect("kernel32 JIT execute must succeed");
    assert_eq!(k_ret, 42);

    let src = r#"
        #[link(name = "kernel32")]
        extern "system" {
            fn MulDiv(n_number: i32, n_numerator: i32, n_denominator: i32) -> i32;
            fn GetCurrentProcessId() -> u32;
        }

        #[repr(C)]
        struct Vec2 {
            x: i32,
            y: i32,
        }

        #[no_mangle]
        pub extern "C" fn add_vec2(v: Vec2, scale: i32) -> i32 {
            (v.x + v.y) * scale
        }

        fn apply_cb(cb: extern "C" fn(Vec2, i32) -> i32, v: Vec2, s: i32) -> i32 {
            cb(v, s)
        }

        fn main() -> i32 {
            let prod = unsafe { MulDiv(6, 7, 1) };
            let pid = unsafe { GetCurrentProcessId() };
            let cb_res = apply_cb(add_vec2, Vec2 { x: 2, y: 3 }, 4);
            if pid > 0 { prod + cb_res } else { 0 }
        }
    "#;

    let mut ast = PodParser::parse_module(src).expect("Win64 FFI sample must parse");
    populate_ast_view_masks(&mut ast);
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(sema.is_ok(), "sema failed: {:?}", sema.diagnostics);

    let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("host JIT link must succeed");
    let (jit_ret, _, _) = JitExecutor::execute(&jit_img, 0, 0).expect("JIT execute must succeed");
    assert_eq!(jit_ret, 62);

    let tmp = make_temp_dir("win64_exe");
    let src_path = tmp.0.join("ffi_win64.rs");
    let exe_path = tmp.0.join("ffi_win64.exe");
    fs::write(&src_path, src).unwrap();

    let build_out = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--opt",
            "--no-cache",
            "--out",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("rux build must execute");
    assert!(
        build_out.status.success(),
        "rux build failed:\n{}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    let run_out = Command::new(&exe_path).output().expect("compiled PE must execute");
    assert_eq!(run_out.status.code(), Some(62));

    let cli_run_out = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args(["run", src_path.to_str().unwrap(), "--opt", "--no-cache"])
        .output()
        .expect("rux run must execute");
    assert!(
        cli_run_out.status.success(),
        "rux run failed:\n{}",
        String::from_utf8_lossy(&cli_run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&cli_run_out.stdout);
    assert!(stdout.contains("=> 62"), "unexpected `rux run` output: {}", stdout);
}

#[test]
fn test_wave_c1_cfg_cross_target_cli_build() {
    let tmp = make_temp_dir("cfg_cross");
    let src_path = tmp.0.join("cfg_cross.rs");
    let elf_path = tmp.0.join("cfg_cross.arm64.elf");
    let pe_path = tmp.0.join("cfg_cross.exe");

    let src = r#"
        #[cfg(target_os = "linux")]
        #[link(name = "c")]
        extern "C" {
            fn abs(x: i32) -> i32;
        }

        #[cfg(target_os = "windows")]
        #[link(name = "kernel32")]
        extern "system" {
            fn MulDiv(n: i32, num: i32, den: i32) -> i32;
        }

        #[cfg(target_os = "linux")]
        fn platform_val() -> i32 {
            unsafe { abs(-7) }
        }

        #[cfg(target_os = "windows")]
        fn platform_val() -> i32 {
            unsafe { MulDiv(6, 7, 1) }
        }

        fn main() -> i32 {
            let v = platform_val();
            if cfg!(target_os = "linux") { v } else { v + 1 }
        }
    "#;
    fs::write(&src_path, src).unwrap();

    let elf_build = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--target",
            "aarch64-linux",
            "--opt",
            "--no-cache",
            "--out",
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("cross-build aarch64-linux");
    assert!(
        elf_build.status.success(),
        "cross-build failed:\n{}",
        String::from_utf8_lossy(&elf_build.stderr)
    );
    let elf_bytes = fs::read(&elf_path).unwrap();
    assert!(elf_bytes.starts_with(b"\x7fELF"));
    assert!(contains_subslice(&elf_bytes, b"libc.so.6"));

    let pe_build = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--target",
            "x86_64-windows",
            "--opt",
            "--no-cache",
            "--out",
            pe_path.to_str().unwrap(),
        ])
        .output()
        .expect("cross-build x86_64-windows");
    assert!(
        pe_build.status.success(),
        "win64 build failed:\n{}",
        String::from_utf8_lossy(&pe_build.stderr)
    );
    let pe_bytes = fs::read(&pe_path).unwrap();
    assert!(pe_bytes.starts_with(b"MZ"));
    assert!(contains_subslice(&pe_bytes, b"MulDiv"));
}

#[test]
fn test_wave_c1_no_std_zero_bloat_size_regression() {
    let tmp = make_temp_dir("zero_bloat");
    let cases = [
        ("samples/showcase.rs", "showcase.exe", 2048u64),
        ("samples/telemetry_engine", "telemetry_engine.exe", 4608u64),
        ("samples/rpn_calc", "rpn_calc.exe", 8704u64),
    ];
    for (input, out_name, max_bytes) in cases {
        let out_path = tmp.0.join(out_name);
        let build = Command::new(env!("CARGO_BIN_EXE_rux"))
            .args([
                "build",
                input,
                "--opt",
                "--no-cache",
                "--out",
                out_path.to_str().unwrap(),
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke rux build for {}: {}", input, e));
        assert!(
            build.status.success(),
            "rux build `{}` failed:\n{}",
            input,
            String::from_utf8_lossy(&build.stderr)
        );
        let size = fs::metadata(&out_path).unwrap().len();
        assert!(
            size <= max_bytes,
            "`{}` size {} B exceeded zero-bloat budget {} B",
            input,
            size,
            max_bytes
        );
    }
}
