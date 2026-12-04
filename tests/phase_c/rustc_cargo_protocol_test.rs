//! # Phase C4 Integration Suite: `RUSTC=rux` Cargo Driver, `@rsp`, DepInfo, Dylib & Live `cargo build`
//!
//! Verifies end-to-end `rustc`-compatible subprocess protocol via `CARGO_BIN_EXE_rux`:
//! 1. Cargo toolchain probes (`-vV`, `--print cfg/sysroot/target-libdir/file-names/crate-name`) and BOM-quoted `@rsp`.
//! 2. `--emit=dep-info,metadata,link` with `env!`/`include!`/`include_str!`, `.d`/`.rmeta`/`.rlib`, and `--error-format=json`.
//! 3. Live `--crate-type cdylib` native DLL loading (`LoadLibraryA` + `GetProcAddress`) and `--crate-type proc-macro` export dispatch.
//! 4. Real `RUSTC=<rux.exe> cargo build --offline` with `build.rs` emitting `cargo:rustc-cfg`, `cargo:rustc-env`, and `$OUT_DIR/gen.rs`.

use rux::core::rmeta::RUXM01_MAGIC;
use rux::core::TargetTriple;
use rux::service::{ArtifactNameSpec, JsonVal};
use rux::syntax::macro_exp::OsDylib;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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
    let dir = std::env::temp_dir().join(format!("rux_c4_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

#[test]
fn test_1_rux_subprocess_probes_and_bom_quoted_rsp() {
    let ver_out = Command::new(rux_exe())
        .arg("-vV")
        .output()
        .expect("invoke rux -vV");
    assert!(ver_out.status.success(), "rux -vV failed: {:?}", ver_out);
    let ver_txt = String::from_utf8_lossy(&ver_out.stdout);
    assert!(ver_txt.contains("rustc 1.84.0-rux"), "stdout:\n{}", ver_txt);
    assert!(ver_txt.contains("binary: rux"), "stdout:\n{}", ver_txt);
    assert!(ver_txt.contains("commit-hash:"), "stdout:\n{}", ver_txt);
    assert!(ver_txt.contains("host:"), "stdout:\n{}", ver_txt);
    assert!(ver_txt.contains("release: 1.84.0-rux"), "stdout:\n{}", ver_txt);
    assert!(ver_txt.contains("LLVM version:"), "stdout:\n{}", ver_txt);

    let tmp = make_temp_dir("probe_rsp");
    let custom_sysroot = tmp.0.join("sysroot with space");
    let rsp_path = tmp.0.join("probe args.rsp");
    let rsp_body = format!(
        "\u{feff}\"-\"\r\n\"--crate-name\"\r\n\"probe_pkg\"\r\n\
         --crate-type\r\nrlib,bin,cdylib\r\n\
         --sysroot\r\n\"{}\"\r\n\
         --cap-lints=warn\r\n\
         -C\r\nembed-bitcode=no\r\n\
         --check-cfg=cfg(docsrs,test)\r\n\
         --print=cfg\r\n\
         --print\r\nsysroot\r\n\
         --print=target-libdir\r\n\
         --print=file-names\r\n\
         --print=crate-name\r\n",
        custom_sysroot.display()
    );
    fs::write(&rsp_path, rsp_body.as_bytes()).expect("write @rsp");

    let probe_out = Command::new(rux_exe())
        .arg(format!("@{}", rsp_path.display()))
        .output()
        .expect("invoke rux @rsp");
    assert!(
        probe_out.status.success(),
        "rux @rsp failed:\nstderr: {}",
        String::from_utf8_lossy(&probe_out.stderr)
    );
    let out_txt = String::from_utf8_lossy(&probe_out.stdout);
    let host = TargetTriple::host();
    let expected_libdir = custom_sysroot
        .join("lib")
        .join("rustlib")
        .join(host.rustc_triple())
        .join("lib");
    let expected_rlib =
        ArtifactNameSpec::new("probe_pkg", rux::core::ext_meta::CrateType::Rlib, "", host)
            .file_name();
    let expected_bin =
        ArtifactNameSpec::new("probe_pkg", rux::core::ext_meta::CrateType::Bin, "", host)
            .file_name();
    let expected_cdylib =
        ArtifactNameSpec::new("probe_pkg", rux::core::ext_meta::CrateType::Cdylib, "", host)
            .file_name();

    assert!(out_txt.contains("target_arch="), "missing cfg:\n{}", out_txt);
    assert!(out_txt.contains("target_pointer_width=\"64\""), "missing ptr width:\n{}", out_txt);
    assert!(
        out_txt.contains(&custom_sysroot.display().to_string()),
        "missing sysroot in output:\n{}",
        out_txt
    );
    assert!(
        out_txt.contains(&expected_libdir.display().to_string()),
        "missing target-libdir in output:\n{}",
        out_txt
    );
    assert!(expected_libdir.is_dir(), "target-libdir was not created");
    assert!(out_txt.contains(&expected_rlib), "missing rlib name:\n{}", out_txt);
    assert!(out_txt.contains(&expected_bin), "missing bin name:\n{}", out_txt);
    assert!(out_txt.contains(&expected_cdylib), "missing cdylib name:\n{}", out_txt);
    assert!(out_txt.contains("probe_pkg\n") || out_txt.contains("probe_pkg\r\n"));
}

#[test]
fn test_2_emit_dep_info_metadata_link_include_and_json_diagnostics() {
    let tmp = make_temp_dir("emit_dep_json");
    let src_dir = tmp.0.join("src");
    let out_gen_dir = tmp.0.join("gen_out");
    let deps_dir = tmp.0.join("deps");
    fs::create_dir_all(&src_dir).expect("create src_dir");
    fs::create_dir_all(&out_gen_dir).expect("create gen_out");
    fs::create_dir_all(&deps_dir).expect("create deps_dir");

    let gen_rs = out_gen_dir.join("gen.rs");
    fs::write(&gen_rs, "pub fn generated_offset() -> i32 { 17 }\n").expect("write gen.rs");
    let msg_txt = src_dir.join("msg.txt");
    fs::write(&msg_txt, "rux_dep_ok").expect("write msg.txt");

    let lib_rs = src_dir.join("lib.rs");
    fs::write(
        &lib_rs,
        r#"
include!(concat!(env!("OUT_DIR"), "/gen.rs"));

pub fn check_tag_matches() -> i32 {
    let tag: &str = include_str!("msg.txt");
    if tag == "rux_dep_ok" { 10 } else { 0 }
}

pub fn combined_value(x: i32) -> i32 {
    generated_offset() + check_tag_matches() + x
}
"#,
    )
    .expect("write lib.rs");

    let lib_compile = Command::new(rux_exe())
        .env("OUT_DIR", &out_gen_dir)
        .args([
            "--crate-name",
            "inc_dep",
            "--crate-type",
            "rlib",
            "--emit=dep-info,metadata,link",
            "--error-format=json",
            "--json=diagnostic-rendered-ansi,artifacts",
            "-C",
            "opt-level=2",
            "--out-dir",
        ])
        .arg(&deps_dir)
        .arg(&lib_rs)
        .output()
        .expect("compile inc_dep library");
    assert!(
        lib_compile.status.success(),
        "inc_dep compile failed:\nstderr: {}",
        String::from_utf8_lossy(&lib_compile.stderr)
    );

    let lib_stderr = String::from_utf8_lossy(&lib_compile.stderr);
    let mut saw_dep_notice = false;
    let mut saw_meta_notice = false;
    let mut saw_link_notice = false;
    for line in lib_stderr.lines().filter(|l| !l.trim().is_empty()) {
        let parsed = JsonVal::parse(line)
            .unwrap_or_else(|e| panic!("invalid JSON line `{}`: {}", line, e));
        if parsed.get("emit").and_then(JsonVal::as_str) == Some("dep-info") {
            saw_dep_notice = true;
        } else if parsed.get("emit").and_then(JsonVal::as_str) == Some("metadata") {
            saw_meta_notice = true;
        } else if parsed.get("emit").and_then(JsonVal::as_str) == Some("link") {
            saw_link_notice = true;
        }
    }
    assert!(saw_dep_notice && saw_meta_notice && saw_link_notice, "stderr:\n{}", lib_stderr);

    let dep_file = deps_dir.join("inc_dep.d");
    let rmeta_file = deps_dir.join("libinc_dep.rmeta");
    let rlib_file = deps_dir.join("libinc_dep.rlib");
    let dep_text = fs::read_to_string(&dep_file).expect("read inc_dep.d");
    assert!(dep_text.contains("lib.rs"), "depfile missing lib.rs:\n{}", dep_text);
    assert!(dep_text.contains("gen.rs"), "depfile missing include! gen.rs:\n{}", dep_text);
    assert!(dep_text.contains("msg.txt"), "depfile missing include_str! msg.txt:\n{}", dep_text);
    assert!(fs::read(&rmeta_file).expect("read rmeta").starts_with(&RUXM01_MAGIC));
    assert!(fs::read(&rlib_file).expect("read rlib").starts_with(b"!<arch>\n"));

    let app_rs = src_dir.join("main.rs");
    fs::write(
        &app_rs,
        "fn main() -> i32 { inc_dep::combined_value(15) }\n",
    )
    .expect("write main.rs");
    let bin_compile = Command::new(rux_exe())
        .args([
            "--crate-name",
            "app_consumer",
            "--crate-type",
            "bin",
            "--emit=dep-info,link",
            "-L",
        ])
        .arg(format!("dependency={}", deps_dir.display()))
        .arg("--extern")
        .arg(format!("inc_dep={}", rlib_file.display()))
        .arg("--out-dir")
        .arg(&tmp.0)
        .arg(&app_rs)
        .output()
        .expect("compile app_consumer");
    assert!(
        bin_compile.status.success(),
        "app_consumer failed:\nstderr: {}",
        String::from_utf8_lossy(&bin_compile.stderr)
    );

    let exe_path = ArtifactNameSpec::new(
        "app_consumer",
        rux::core::ext_meta::CrateType::Bin,
        "",
        TargetTriple::host(),
    )
    .output_path(&tmp.0);
    let run_out = Command::new(&exe_path).output().expect("run app_consumer");
    assert_eq!(run_out.status.code(), Some(42));

    let bad_rs = src_dir.join("bad.rs");
    fs::write(
        &bad_rs,
        "fn main() { let x: f32 = 1.0f32; let y: f64 = x + 2.0f64; }\n",
    )
    .expect("write bad.rs");
    let bad_out = Command::new(rux_exe())
        .args(["--crate-name", "bad_pkg", "--error-format=json", "--out-dir"])
        .arg(&tmp.0)
        .arg(&bad_rs)
        .output()
        .expect("compile broken source");
    assert!(!bad_out.status.success(), "broken source must fail");
    let bad_stderr = String::from_utf8_lossy(&bad_out.stderr);
    let mut saw_diag = false;
    for line in bad_stderr.lines().filter(|l| !l.trim().is_empty()) {
        let parsed = JsonVal::parse(line)
            .unwrap_or_else(|e| panic!("invalid JSON diagnostic `{}`: {}", line, e));
        if parsed.get("$message_type").and_then(JsonVal::as_str) == Some("diagnostic")
            && parsed.get("level").and_then(JsonVal::as_str) == Some("error")
        {
            saw_diag = true;
        }
    }
    assert!(saw_diag, "expected JSON error diagnostic, got:\n{}", bad_stderr);
}

#[test]
fn test_3_cdylib_live_native_load_and_proc_macro_export_dispatch() {
    let tmp = make_temp_dir("cdylib_pm");
    let cdylib_rs = tmp.0.join("native_math.rs");
    fs::write(
        &cdylib_rs,
        r#"
#![no_std]

#[no_mangle]
pub extern "C" fn rux_cdylib_add(a: i32, b: i32) -> i32 {
    a + b
}

#[no_mangle]
pub extern "C" fn rux_cdylib_affine(x: i32, y: i32) -> i32 {
    x * 3 + y
}
"#,
    )
    .expect("write native_math.rs");

    let host = TargetTriple::host();
    let dll_path = ArtifactNameSpec::new(
        "native_math",
        rux::core::ext_meta::CrateType::Cdylib,
        "",
        host,
    )
    .output_path(&tmp.0);

    let cdylib_compile = Command::new(rux_exe())
        .args([
            "--crate-name",
            "native_math",
            "--crate-type",
            "cdylib",
            "-C",
            "opt-level=2",
            "--out-dir",
        ])
        .arg(&tmp.0)
        .arg(&cdylib_rs)
        .output()
        .expect("compile cdylib");
    assert!(
        cdylib_compile.status.success(),
        "cdylib compile failed:\nstderr: {}",
        String::from_utf8_lossy(&cdylib_compile.stderr)
    );
    assert!(dll_path.is_file(), "expected cdylib at {}", dll_path.display());

    #[cfg(windows)]
    {
        use std::ffi::CString;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut u8;
            fn GetProcAddress(h_module: *mut u8, lp_proc_name: *const u8) -> *const u8;
            fn FreeLibrary(h_lib_module: *mut u8) -> i32;
        }

        struct LibGuard(*mut u8);
        impl Drop for LibGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: Handle came from `LoadLibraryA` and is freed once on drop.
                    unsafe {
                        let _ = FreeLibrary(self.0);
                    }
                }
            }
        }

        let c_dll = CString::new(dll_path.to_str().expect("utf8 dll path")).unwrap();
        // SAFETY: `c_dll` is NUL-terminated path to the compiled PE32+ DLL.
        let handle = unsafe { LoadLibraryA(c_dll.as_ptr().cast()) };
        assert!(!handle.is_null(), "LoadLibraryA failed on {}", dll_path.display());
        let _guard = LibGuard(handle);

        let sym_add = CString::new("rux_cdylib_add").unwrap();
        // SAFETY: `handle` is loaded and `sym_add` is NUL-terminated.
        let ptr_add = unsafe { GetProcAddress(handle, sym_add.as_ptr().cast()) };
        assert!(!ptr_add.is_null(), "GetProcAddress(rux_cdylib_add) failed");
        // SAFETY: Target function matches `extern "C" fn(i32, i32) -> i32`.
        let add_fn: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(ptr_add) };
        assert_eq!(add_fn(19, 23), 42);

        let sym_aff = CString::new("rux_cdylib_affine").unwrap();
        // SAFETY: `handle` is loaded and `sym_aff` is NUL-terminated.
        let ptr_aff = unsafe { GetProcAddress(handle, sym_aff.as_ptr().cast()) };
        assert!(!ptr_aff.is_null(), "GetProcAddress(rux_cdylib_affine) failed");
        // SAFETY: Target function matches `extern "C" fn(i32, i32) -> i32`.
        let aff_fn: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(ptr_aff) };
        assert_eq!(aff_fn(11, 9), 42);
    }

    #[cfg(not(windows))]
    {
        let lib = OsDylib::open(&dll_path).expect("open shared library");
        let ptr = lib.symbol("rux_cdylib_add").expect("resolve rux_cdylib_add");
        // SAFETY: Target function matches `extern "C" fn(i32, i32) -> i32`.
        let add_fn: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(add_fn(19, 23), 42);
    }

    let pm_rs = tmp.0.join("sample_pm.rs");
    fs::write(
        &pm_rs,
        r#"
#![no_std]

#[proc_macro]
pub extern "C" fn demo_tag(x: i32) -> i32 {
    x + 100
}
"#,
    )
    .expect("write sample_pm.rs");
    let pm_dll = ArtifactNameSpec::new(
        "sample_pm",
        rux::core::ext_meta::CrateType::ProcMacro,
        "",
        host,
    )
    .output_path(&tmp.0);

    let pm_compile = Command::new(rux_exe())
        .args([
            "--crate-name",
            "sample_pm",
            "--crate-type",
            "proc-macro",
            "--out-dir",
        ])
        .arg(&tmp.0)
        .arg(&pm_rs)
        .output()
        .expect("compile proc-macro");
    assert!(
        pm_compile.status.success(),
        "proc-macro compile failed:\nstderr: {}",
        String::from_utf8_lossy(&pm_compile.stderr)
    );
    let pm_lib = OsDylib::open(&pm_dll).expect("open proc-macro dylib");
    let pm_ptr = pm_lib
        .symbol("__rux_pm_demo_tag")
        .expect("proc-macro dylib must export __rux_pm_demo_tag");
    // SAFETY: Exported function matches `extern "C" fn(i32) -> i32`.
    let pm_fn: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(pm_ptr) };
    assert_eq!(pm_fn(23), 123);
}

fn write_cargo_demo_package(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("create src dir");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"rux_c4_live_pkg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write Cargo.toml");

    fs::write(
        root.join("build.rs"),
        r#"
use std::env;
use std::fs::File;

fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let gen_path = format!("{}/gen.rs", out_dir);
    let mut f = match File::create(&gen_path) {
        Result::Ok(file) => file,
        Result::Err(_) => return,
    };
    let code = "pub fn generated_base() -> i32 { 37 }\n";
    let _ = unsafe { f.write_raw(code.as_ptr(), code.len()) };
    println!("cargo:rustc-cfg=from_build_rs");
    println!("cargo:rustc-env=RUX_BUILD_TAG=ok_42");
}
"#,
    )
    .expect("write build.rs");

    fs::write(
        root.join("src").join("lib.rs"),
        "pub fn add_bonus(x: i32) -> i32 { x + 5 }\n",
    )
    .expect("write lib.rs");

    fs::write(
        root.join("src").join("main.rs"),
        r#"
include!(concat!(env!("OUT_DIR"), "/gen.rs"));

#[cfg(from_build_rs)]
fn build_tag() -> &'static str {
    env!("RUX_BUILD_TAG")
}

fn main() -> i32 {
    let val = rux_c4_live_pkg::add_bonus(generated_base());
    println!("tag={};val={}", build_tag(), val);
    val
}
"#,
    )
    .expect("write main.rs");
}

#[test]
fn test_4_real_cargo_build_with_build_rs_offline() {
    let tmp = make_temp_dir("real_cargo_build");
    write_cargo_demo_package(&tmp.0);

    let build1 = Command::new("cargo")
        .current_dir(&tmp.0)
        .args(["build", "--offline"])
        .env("RUSTC", rux_exe())
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()
        .expect("run cargo build --offline");
    assert!(
        build1.status.success(),
        "cargo build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build1.stdout),
        String::from_utf8_lossy(&build1.stderr)
    );

    let exe_name = format!("rux_c4_live_pkg{}", TargetTriple::host().exe_suffix());
    let exe_path = tmp.0.join("target").join("debug").join(exe_name);
    assert!(exe_path.is_file(), "built binary missing at {}", exe_path.display());

    let run_out = Command::new(&exe_path).output().expect("run built binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert_eq!(run_out.status.code(), Some(42), "stdout:\n{}", stdout);
    assert!(stdout.contains("tag=ok_42;val=42"), "unexpected stdout:\n{}", stdout);

    let build2 = Command::new("cargo")
        .current_dir(&tmp.0)
        .args(["build", "--offline"])
        .env("RUSTC", rux_exe())
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()
        .expect("run incremental cargo build --offline");
    assert!(
        build2.status.success(),
        "incremental cargo build failed:\nstderr:\n{}",
        String::from_utf8_lossy(&build2.stderr)
    );
}
