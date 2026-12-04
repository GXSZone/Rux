//! # Phase C5 Final End-to-End Sign-Off Suite
//!
//! 1. Golden 4-Crate Cargo Workspace (`macros`, `ffi_bridge`, `core_lib` + `build.rs`, `app`):
//!    Builds and executes the exact same workspace sources under BOTH
//!    `RUSTC=CARGO_BIN_EXE_rux cargo build --release --offline` and standard
//!    `cargo build --release --offline` (`rustc -O`), asserting byte-for-byte
//!    identical stdout, exit code, and generated file bytes.
//! 2. 6-Way Parity Sign-Off (`MirVm(O0)`, `MirVm(O2)`, `Arm64VerifierVm(O2)`,
//!    `HostJit(O2)`, Native Binary, `rustc -O`) reusing `rux::verify::DifferentialFuzzer`.

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;
use rux::verify::{DifferentialFuzzer, FuzzConfig};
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
    let dir = std::env::temp_dir().join(format!("rux_c5_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, content).expect("write workspace file");
}

fn create_golden_workspace(root: &Path) {
    write_file(
        &root.join("Cargo.toml"),
        "[workspace]\n\
         members = [\"crates/macros\", \"crates/ffi_bridge\", \"crates/core_lib\", \"crates/app\"]\n\
         resolver = \"2\"\n\
         \n\
         [profile.release]\n\
         opt-level = 3\n",
    );

    // Crate 1: `macros` (proc-macro: custom #[derive(AuditTag)] + function-like make_banner!())
    write_file(
        &root.join("crates/macros/Cargo.toml"),
        "[package]\n\
         name = \"macros\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n\
         \n\
         [lib]\n\
         proc-macro = true\n",
    );
    write_file(
        &root.join("crates/macros/src/lib.rs"),
        r#"
extern crate proc_macro;
use proc_macro::TokenStream;

fn extract_struct_name(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i: usize = 0usize;
    while i + 6usize < n {
        let is_kw = bytes[i] == 115u8
            && bytes[i + 1usize] == 116u8
            && bytes[i + 2usize] == 114u8
            && bytes[i + 3usize] == 117u8
            && bytes[i + 4usize] == 99u8
            && bytes[i + 5usize] == 116u8
            && (i == 0usize || bytes[i - 1usize] <= 32u8)
            && bytes[i + 6usize] <= 32u8;
        if is_kw {
            let mut j = i + 6usize;
            while j < n && bytes[j] <= 32u8 {
                j += 1usize;
            }
            let mut name = String::new();
            while j < n {
                let b = bytes[j];
                let ok = (b >= 65u8 && b <= 90u8)
                    || (b >= 97u8 && b <= 122u8)
                    || (b >= 48u8 && b <= 57u8)
                    || b == 95u8;
                if !ok {
                    break;
                }
                name.push(b as char);
                j += 1usize;
            }
            if !name.is_empty() {
                return name;
            }
        }
        i += 1usize;
    }
    String::from("Unknown")
}

#[proc_macro_derive(AuditTag)]
pub fn derive_audit_tag(input: TokenStream) -> TokenStream {
    let raw = input.to_string();
    let name = extract_struct_name(raw.as_str());
    let code = format!(
        "impl {} {{ pub fn audit_tag(&self) -> i32 {{ 13 }} }}",
        name
    );
    code.parse::<TokenStream>().unwrap()
}

#[proc_macro]
pub fn make_banner(_input: TokenStream) -> TokenStream {
    let code = "pub fn macro_banner_magic() -> i32 { 77 }";
    code.parse::<TokenStream>().unwrap()
}
"#,
    );

    // Crate 2: `ffi_bridge` (C FFI: struct-by-val, >16B sret, qsort callback, variadic snprintf)
    write_file(
        &root.join("crates/ffi_bridge/Cargo.toml"),
        "[package]\n\
         name = \"ffi_bridge\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n",
    );
    write_file(
        &root.join("crates/ffi_bridge/src/lib.rs"),
        r#"
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Vec2C {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BigStats {
    pub min_v: i32,
    pub max_v: i32,
    pub sum: i64,
    pub weighted: i64,
    pub checksum: i64,
}

#[cfg_attr(windows, link(name = "legacy_stdio_definitions"))]
#[cfg_attr(unix, link(name = "c"))]
extern "C" {
    fn qsort(
        base: *mut u8,
        nmemb: usize,
        size: usize,
        cmp: extern "C" fn(*const u8, *const u8) -> i32,
    );
    #[cfg_attr(windows, link_name = "_snprintf")]
    #[cfg_attr(unix, link_name = "snprintf")]
    fn c_snprintf(buf: *mut u8, cap: usize, fmt: *const u8, ...) -> i32;
}

#[no_mangle]
pub extern "C" fn c_abi_fold_stats(v: Vec2C, scale: i32) -> BigStats {
    let min_v = if v.x < v.y { v.x } else { v.y };
    let max_v = if v.x > v.y { v.x } else { v.y };
    let sum = (v.x as i64) + (v.y as i64);
    let weighted = sum * (scale as i64);
    let checksum = weighted ^ ((min_v as i64) * 31i64 + (max_v as i64));
    BigStats {
        min_v,
        max_v,
        sum,
        weighted,
        checksum,
    }
}

extern "C" fn cmp_i32_asc(a: *const u8, b: *const u8) -> i32 {
    unsafe {
        let va = *(a as *const i32);
        let vb = *(b as *const i32);
        if va < vb {
            -1
        } else if va > vb {
            1
        } else {
            0
        }
    }
}

pub fn run_c_ffi_suite() -> String {
    let st = c_abi_fold_stats(Vec2C { x: 14, y: 9 }, 4);
    let mut vals: [i32; 5] = [42, 7, 19, 3, 25];
    let mut buf: [u8; 64] = [0u8; 64];
    let written = unsafe {
        qsort(vals.as_mut_ptr() as *mut u8, 5usize, 4usize, cmp_i32_asc);
        c_snprintf(
            buf.as_mut_ptr(),
            64usize,
            b"q=%d,%d,%d;sret=%d/%d\0".as_ptr(),
            vals[0],
            vals[2],
            vals[4],
            st.min_v,
            st.checksum as i32,
        )
    };
    let mut out = String::new();
    let mut i: usize = 0usize;
    let lim = if written > 0 && (written as usize) < 64usize {
        written as usize
    } else {
        0usize
    };
    while i < lim {
        out.push(buf[i] as char);
        i += 1usize;
    }
    out
}
"#,
    );

    // Crate 3: `core_lib` (build.rs + $OUT_DIR/gen.rs + cfg + env + generics + dyn Trait + async)
    write_file(
        &root.join("crates/core_lib/Cargo.toml"),
        "[package]\n\
         name = \"core_lib\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n\
         \n\
         [dependencies]\n\
         macros = { path = \"../macros\" }\n",
    );
    write_file(
        &root.join("crates/core_lib/build.rs"),
        r#"
use std::env;
use std::fs::File;
use std::io::Write;

fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let gen_path = format!("{}/gen.rs", out_dir);
    let mut f = File::create(&gen_path).unwrap();
    let _ = f.write_all(b"pub fn generated_seed() -> i32 { 29 }\n");
    let _ = f.flush();
    println!("cargo:rustc-cfg=rux_enabled");
    println!("cargo:rustc-env=RUX_WORKSPACE_TAG=golden_c5");
}
"#,
    );
    write_file(
        &root.join("crates/core_lib/src/lib.rs"),
        r#"
use macros::{make_banner, AuditTag};
use std::boxed::Box;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

include!(concat!(env!("OUT_DIR"), "/gen.rs"));

make_banner!();

#[cfg(rux_enabled)]
pub fn workspace_tag() -> &'static str {
    env!("RUX_WORKSPACE_TAG")
}

#[derive(Copy, Clone, AuditTag)]
pub struct AuditRecord {
    pub code: i32,
}

pub trait Scorable {
    fn score(&self) -> i32;
}

impl Scorable for AuditRecord {
    fn score(&self) -> i32 {
        self.code * 2 + 5
    }
}

pub struct GenericPair<T> {
    pub first: T,
    pub second: T,
}

impl<T> GenericPair<T> {
    pub fn new(first: T, second: T) -> GenericPair<T> {
        GenericPair { first, second }
    }
}

pub fn eval_generic_score<T: Scorable>(item: &T, bias: i32) -> i32 {
    item.score() + bias
}

pub fn eval_dyn_score(item: &dyn Scorable) -> i32 {
    item.score() + 11
}

struct YieldOnce {
    rem: i32,
    val: i32,
}

impl Future for YieldOnce {
    type Output = i32;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<i32> {
        if self.rem > 0 {
            self.rem -= 1;
            Poll::Pending
        } else {
            Poll::Ready(self.val)
        }
    }
}

fn rw_clone(data: *const ()) -> RawWaker {
    RawWaker::new(data, unsafe { &*(data as *const RawWakerVTable) })
}
fn rw_wake(_data: *const ()) {}
fn rw_wake_ref(_data: *const ()) {}
fn rw_drop(_data: *const ()) {}

async fn async_step(x: i32) -> i32 {
    YieldOnce { rem: 1, val: x + 8 }.await
}

pub fn run_async_pipeline(seed: i32) -> i32 {
    let mut fut = async move {
        let a = async_step(seed).await;
        let b = YieldOnce { rem: 1, val: a + 4 }.await;
        b
    };
    let vt_ptr: *mut RawWakerVTable = Box::into_raw(Box::new(RawWakerVTable::new(
        rw_clone,
        rw_wake,
        rw_wake_ref,
        rw_drop,
    )));
    let raw = RawWaker::new(vt_ptr as *const (), unsafe { &*vt_ptr });
    let waker = unsafe { Waker::from_raw(raw) };
    let mut cx = Context::from_waker(&waker);
    let mut result = 0;
    loop {
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        match Future::poll(pinned, &mut cx) {
            Poll::Ready(v) => {
                result = v;
                break;
            }
            Poll::Pending => {}
        }
    }
    drop(cx);
    drop(waker);
    unsafe {
        let _ = Box::from_raw(vt_ptr);
    }
    result
}
"#,
    );

    // Crate 4: `app` (bin exercising core_lib + ffi_bridge + macros + full std)
    write_file(
        &root.join("crates/app/Cargo.toml"),
        "[package]\n\
         name = \"app\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n\
         \n\
         [dependencies]\n\
         core_lib = { path = \"../core_lib\" }\n\
         ffi_bridge = { path = \"../ffi_bridge\" }\n\
         macros = { path = \"../macros\" }\n",
    );
    write_file(
        &root.join("crates/app/src/main.rs"),
        r#"
use core_lib::{
    eval_dyn_score, eval_generic_score, generated_seed, macro_banner_magic, run_async_pipeline,
    workspace_tag, AuditRecord, GenericPair,
};
use ffi_bridge::run_c_ffi_suite;
use macros::AuditTag;
use std::env;
use std::fs::{read_dir, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::catch_unwind;
use std::process::{Command, Stdio};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

#[derive(AuditTag)]
struct AppLocalItem {
    id: i32,
}

fn check_env_var_present(target_key: &str, expected: &str) -> i32 {
    let mut it = env::vars();
    while let Option::Some(pair) = it.next() {
        let (k, v) = pair;
        if k.as_str() == target_key && v.as_str() == expected {
            return 1;
        }
    }
    0
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    if argv.len() >= 2usize && argv[1].as_str() == "--worker-ok" {
        println!("worker_ok_payload");
        return;
    }
    if argv.len() >= 2usize && argv[1].as_str() == "--worker-fail" {
        println!("worker_fail_payload");
        std::process::exit(7);
    }
    if argv.len() < 2usize {
        std::process::exit(99);
    }
    let run_dir = argv[1].as_str();
    let t0 = Instant::now();

    // 1. fs::{OpenOptions, File, read_dir} + io::{BufReader, BufRead, Write}
    let probe_path = format!("{}/io_probe.txt", run_dir);
    {
        let mut wf = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(probe_path.as_str())
            .unwrap();
        let _ = wf.write_all(b"line_one\nline_two\n");
        let _ = wf.flush();
    }
    let rf = File::open(probe_path.as_str()).unwrap();
    let mut br = BufReader::new(rf);
    let mut l1 = String::new();
    let mut l2 = String::new();
    let _ = br.read_line(&mut l1);
    let _ = br.read_line(&mut l2);
    let io_ok = if l1.as_str() == "line_one\n" && l2.as_str() == "line_two\n" {
        1
    } else {
        0
    };

    let mut found_probe = 0;
    let mut rd = read_dir(run_dir).unwrap();
    while let Option::Some(res) = rd.next() {
        if let Result::Ok(entry) = res {
            if let Result::Ok(fname) = entry.file_name().into_string() {
                if fname.as_str() == "io_probe.txt" {
                    found_probe = 1;
                }
            }
        }
    }

    // 2. env::vars check
    let env_ok = check_env_var_present("RUX_E2E_ENV", "c5_ok");

    // 3. process::Command self-invocation (piped stdout + exit status) + current_exe
    let has_curr_exe = env::current_exe().is_ok();
    let self_exe = argv[0].as_str();
    let out_ok = Command::new(self_exe)
        .arg("--worker-ok")
        .stdout(Stdio::piped())
        .output()
        .unwrap();
    let worker_stdout_ok = if has_curr_exe && out_ok.status.success() && out_ok.stdout.len() >= 17usize {
        1
    } else {
        0
    };
    let fail_st = Command::new(self_exe)
        .arg("--worker-fail")
        .status()
        .unwrap();
    let worker_fail_ok = if !fail_st.success() { 1 } else { 0 };

    // 4. thread::spawn + Arc<Mutex<T>> + Condvar + mpsc::channel
    let shared_sum = Arc::new(Mutex::new(10i32));
    let gate = Arc::new((Mutex::new(0i32), Condvar::new()));
    let (tx, rx) = channel::<i32>();

    let m_t = Arc::clone(&shared_sum);
    let g_t = Arc::clone(&gate);
    let tx_t = tx.clone();
    let handle = thread::spawn(move || -> i32 {
        {
            let mut guard = m_t.lock().unwrap();
            *guard += 25;
        }
        let pair_ref = &*g_t;
        {
            let mut flag = pair_ref.0.lock().unwrap();
            *flag = 1;
            pair_ref.1.notify_one();
        }
        let _ = tx_t.send(64);
        19
    });

    let pair_main = &*gate;
    {
        let mut flag = pair_main.0.lock().unwrap();
        while *flag == 0 {
            flag = pair_main.1.wait(flag).unwrap();
        }
    }
    let chan_v = rx.recv().unwrap();
    let join_v = handle.join().unwrap();
    let mutex_v = {
        let guard = shared_sum.lock().unwrap();
        *guard
    };

    // 5. TcpListener + TcpStream loopback echo
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let srv_addr = listener.local_addr().unwrap();
    let srv_handle = thread::spawn(move || -> i32 {
        let mut inc = listener.incoming();
        let mut stream = inc.next().unwrap().unwrap();
        let mut buf: [u8; 8] = [0u8; 8];
        let n = stream.read(&mut buf).unwrap();
        let _ = stream.write_all(&buf[..n]);
        n as i32
    });
    let mut client = TcpStream::connect(srv_addr).unwrap();
    let _ = client.write_all(b"echo");
    let mut rbuf: [u8; 8] = [0u8; 8];
    let rn = client.read(&mut rbuf).unwrap();
    let sn = srv_handle.join().unwrap();
    let tcp_ok = if rn == 4usize
        && sn == 4
        && rbuf[0] == 101u8
        && rbuf[1] == 99u8
        && rbuf[2] == 104u8
        && rbuf[3] == 111u8
    {
        1
    } else {
        0
    };

    // 6. panic::catch_unwind
    let caught = catch_unwind(|| -> i32 {
        panic!("c5_panic");
    });
    let panic_ok = if caught.is_err() { 1 } else { 0 };

    // 7. core_lib + macros + ffi_bridge
    let seed = generated_seed();
    let rec = AuditRecord { code: seed };
    let local_item = AppLocalItem { id: 5 };
    let t_rec = rec.audit_tag();
    let t_loc = local_item.audit_tag();
    let pair = GenericPair::new(t_rec, t_loc);
    let g_score = eval_generic_score(&rec, pair.first + pair.second);
    let d_score = eval_dyn_score(&rec);
    let async_v = run_async_pipeline(generated_seed());
    let ffi_str = run_c_ffi_suite();
    let elapsed_secs = t0.elapsed().as_secs();
    let time_ok = if elapsed_secs < 60u64 { 1 } else { 0 };

    let summary = format!(
        "tag={} macro={} gen={} dyn={} async={} ffi=[{}] std=({},{},{},{},{},{},{},{}) sync=({},{},{})",
        workspace_tag(),
        macro_banner_magic(),
        g_score,
        d_score,
        async_v,
        ffi_str,
        io_ok,
        found_probe,
        env_ok,
        worker_stdout_ok,
        worker_fail_ok,
        tcp_ok,
        panic_ok,
        time_ok,
        mutex_v,
        chan_v,
        join_v,
    );
    println!("{}", summary);

    // Emit deterministic output artifact file for byte-for-byte comparison
    let out_artifact = format!("{}/artifact.bin", run_dir);
    let mut af = File::create(out_artifact.as_str()).unwrap();
    let _ = af.write_all(summary.as_bytes());
    let _ = af.flush();

    std::process::exit(0);
}
"#,
    );
}

fn build_workspace_release(root: &Path, target_dir: &Path, use_rux: bool) -> PathBuf {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .args(["build", "--release", "--offline", "--target-dir"])
        .arg(target_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER");
    if use_rux {
        cmd.env("RUSTC", rux_exe());
    } else {
        cmd.env_remove("RUSTC");
    }
    let out = cmd.output().expect("invoke cargo build --release --offline");
    assert!(
        out.status.success(),
        "cargo build (use_rux={}) failed:\nstdout:\n{}\nstderr:\n{}",
        use_rux,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let exe_name = format!("app{}", TargetTriple::host().exe_suffix());
    let exe_path = target_dir.join("release").join(exe_name);
    assert!(exe_path.is_file(), "missing binary at {}", exe_path.display());
    exe_path
}

#[test]
fn test_1_golden_4_crate_workspace_rux_vs_rustc_release_parity() {
    let ws = make_temp_dir("golden_ws");
    create_golden_workspace(&ws.0);

    let target_rux = ws.0.join("target_rux");
    let target_rustc = ws.0.join("target_rustc");
    let rux_bin = build_workspace_release(&ws.0, &target_rux, true);
    let rustc_bin = build_workspace_release(&ws.0, &target_rustc, false);

    let run_rux_dir = ws.0.join("run_rux");
    let run_rustc_dir = ws.0.join("run_rustc");
    fs::create_dir_all(&run_rux_dir).expect("create run_rux dir");
    fs::create_dir_all(&run_rustc_dir).expect("create run_rustc dir");

    let run_rux = Command::new(&rux_bin)
        .arg(&run_rux_dir)
        .env("RUX_E2E_ENV", "c5_ok")
        .output()
        .expect("run rux-built app");
    let run_rustc = Command::new(&rustc_bin)
        .arg(&run_rustc_dir)
        .env("RUX_E2E_ENV", "c5_ok")
        .output()
        .expect("run rustc-built app");

    assert_eq!(
        run_rux.status.code(),
        run_rustc.status.code(),
        "exit code mismatch: rux={:?}, rustc={:?}\nrux stdout:\n{}\nrux stderr:\n{}\nrustc stdout:\n{}\nrustc stderr:\n{}",
        run_rux.status.code(),
        run_rustc.status.code(),
        String::from_utf8_lossy(&run_rux.stdout),
        String::from_utf8_lossy(&run_rux.stderr),
        String::from_utf8_lossy(&run_rustc.stdout),
        String::from_utf8_lossy(&run_rustc.stderr)
    );
    assert_eq!(run_rux.status.code(), Some(0));
    assert_eq!(
        run_rux.stdout,
        run_rustc.stdout,
        "byte-for-byte stdout mismatch:\nrux:\n{}\nrustc:\n{}",
        String::from_utf8_lossy(&run_rux.stdout),
        String::from_utf8_lossy(&run_rustc.stdout)
    );

    let stdout_str = String::from_utf8_lossy(&run_rux.stdout);
    assert!(stdout_str.contains("tag=golden_c5 macro=77"), "got: {stdout_str}");
    assert!(stdout_str.contains("std=(1,1,1,1,1,1,1,1)"), "got: {stdout_str}");
    assert!(stdout_str.contains("sync=(35,64,19)"), "got: {stdout_str}");

    let rux_art = fs::read(run_rux_dir.join("artifact.bin")).expect("read rux artifact.bin");
    let rustc_art = fs::read(run_rustc_dir.join("artifact.bin")).expect("read rustc artifact.bin");
    assert_eq!(rux_art, rustc_art, "generated artifact.bin byte mismatch");
}

fn verify_six_way_source(name: &str, rux_src: &str, rustc_src: &str) {
    let mut table = PodParser::parse_module(rux_src)
        .unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "{name}: sema error: {:?}", sema.diagnostics);

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);

    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(out_o2.as_bytes(), out_o0.as_bytes(), "{name}: MirVm(O2) stdout mismatch");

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
        "{name}: Arm64VerifierVm stdout mismatch"
    );

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(jit_rep.stdout.as_bytes(), out_o0.as_bytes(), "{name}: HostJit stdout mismatch");

    let guard = make_temp_dir(name);
    let nat_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::host(), OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: Native link failed: {e}"));
    let nat_bin = emit_binary(&nat_img, 0, 0).unwrap_or_else(|e| panic!("{name}: emit failed: {e}"));
    let nat_path = guard.0.join(format!("{name}_nat{}", TargetTriple::host().exe_suffix()));
    write_binary_to_file(&nat_bin, &nat_path).unwrap_or_else(|e| panic!("{name}: write failed: {e}"));
    let nat_out = Command::new(&nat_path).output().expect("run native binary");
    assert_eq!(nat_out.status.code(), Some(ret_o0), "{name}: Native exit mismatch");
    assert_eq!(nat_out.stdout, out_o0.as_bytes(), "{name}: Native stdout mismatch");

    let rs_path = guard.0.join("ref.rs");
    let rc_path = guard.0.join(format!("ref{}", TargetTriple::host().exe_suffix()));
    fs::write(&rs_path, rustc_src).expect("write rustc ref.rs");
    let rc_compile = Command::new("rustc")
        .args(["--edition=2021", "-O"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&rc_path)
        .output()
        .expect("invoke rustc -O");
    assert!(
        rc_compile.status.success(),
        "{name}: rustc -O failed:\n{}",
        String::from_utf8_lossy(&rc_compile.stderr)
    );
    let rc_out = Command::new(&rc_path).output().expect("run rustc binary");
    assert_eq!(rc_out.status.code(), Some(ret_o0), "{name}: rustc -O exit mismatch");
    assert_eq!(rc_out.stdout, out_o0.as_bytes(), "{name}: rustc -O stdout mismatch");
}

#[test]
fn test_2_phase_c_six_way_parity_sign_off() {
    // 1. DifferentialFuzzer 4-way suite across all profiles
    let report = DifferentialFuzzer::run_suite(FuzzConfig {
        cases: 16,
        seed: FuzzConfig::default().seed,
    })
    .expect("DifferentialFuzzer 4-way suite must converge");
    assert_eq!(report.cases_run, 16);

    // 2. 6-way equivalence across synthesized standalone DifferentialFuzzer cases
    let seed = FuzzConfig::default().seed;
    for case_idx in 0..4 {
        let src = DifferentialFuzzer::generate_standalone_rust(seed, case_idx);
        let mut rustc_src = String::from("#![allow(unused)]\n");
        rustc_src.push_str(&src);
        verify_six_way_source(&format!("fuzz_6way_{case_idx}"), &src, &rustc_src);
    }

    // 3. 6-way equivalence for a #![no_std] compute + closure case
    let no_std_rux = r#"
#![no_std]

fn apply_twice(x: i32, f: fn(i32) -> i32) -> i32 {
    f(f(x))
}

fn step(v: i32) -> i32 {
    v * 3 - 2
}

fn main() -> i32 {
    let mut acc: i32 = 0;
    let mut i: i32 = 1;
    while i <= 5 {
        acc += apply_twice(i, step);
        i += 1;
    }
    acc % 100
}
"#;
    let no_std_rustc = r#"
#![allow(unused)]
fn apply_twice(x: i32, f: fn(i32) -> i32) -> i32 {
    f(f(x))
}
fn step(v: i32) -> i32 {
    v * 3 - 2
}
fn __entry() -> i32 {
    let mut acc: i32 = 0;
    let mut i: i32 = 1;
    while i <= 5 {
        acc += apply_twice(i, step);
        i += 1;
    }
    acc % 100
}
fn main() { std::process::exit(__entry()); }
"#;
    verify_six_way_source("no_std_6way", no_std_rux, no_std_rustc);

    // 4. 6-way equivalence for a std Vec + String + trait + println! case
    let std_src = r#"
trait Bias {
    fn bias(&self) -> i32;
}

struct Scale {
    k: i32,
}

impl Bias for Scale {
    fn bias(&self) -> i32 {
        self.k * 5
    }
}

fn eval_dyn(b: &dyn Bias) -> i32 {
    b.bias()
}

fn main() {
    let sc = Scale { k: 3 };
    let mut v: Vec<i32> = vec![3, 6, 9];
    v.push(12);
    let mut sum: i32 = eval_dyn(&sc);
    for x in &v {
        sum += x;
    }
    let msg = format!("c5_std_sum={}", sum);
    println!("{}", msg);
}
"#;
    let std_rustc = r#"
#![allow(unused)]
trait Bias {
    fn bias(&self) -> i32;
}
struct Scale {
    k: i32,
}
impl Bias for Scale {
    fn bias(&self) -> i32 {
        self.k * 5
    }
}
fn eval_dyn(b: &dyn Bias) -> i32 {
    b.bias()
}
fn main() {
    let sc = Scale { k: 3 };
    let mut v: Vec<i32> = vec![3, 6, 9];
    v.push(12);
    let mut sum: i32 = eval_dyn(&sc);
    for x in &v {
        sum += *x;
    }
    let msg = format!("c5_std_sum={}", sum);
    println!("{}", msg);
}
"#;
    verify_six_way_source("std_6way", std_src, std_rustc);
}
