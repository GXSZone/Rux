//! # Phase C2 End-to-End Standard Library, Runtime, JIT, PE32+ & Zero-Bloat Tests
//!
//! Exercises the full Wave C2 pipeline from `PodParser` (`std_inject`) -> `SemaAnalyzer` ->
//! `MirLowerer` (`std_rt` + `drop_emit`) -> `StaticLinker` (`rt_std`) -> `HostJit` and native
//! PE32+ (`rux build` + native execution + `rux run`), plus `#![no_std]` zero-bloat guards.

use rux::core::ext_meta::{StdModuleMask, StdTierMode};
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, JitExecutor};
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer};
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
    let dir =
        std::env::temp_dir().join(format!("rux_phase_c2_{}_{}_{}", tag, std::process::id(), nanos));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    TempDirGuard(dir)
}

fn compile_jit_and_native(src: &str, opt: OptLevel, tag: &str) -> (i32, String, usize, i32, String) {
    let mut ast = PodParser::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {:?}", e));
    populate_ast_view_masks(&mut ast);
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(sema.is_ok(), "sema failed: {:?}", sema.diagnostics);

    let mir = MirLowerer::lower_module(&ast, opt);

    let jit_img = StaticLinker::link_host_jit(&mir, opt, JitExecutor::host_callbacks())
        .expect("link_host_jit failed");
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JitExecutor failed");

    let target = TargetTriple::host();
    let native_img = StaticLinker::link_standalone(&mir, target, opt)
        .expect("link_standalone failed");
    let bin = emit_binary(&native_img, 0, 0).expect("emit_binary failed");

    let tmp = make_temp_dir(tag);
    let exe_name = if cfg!(windows) { "app.exe" } else { "app" };
    let exe_path = tmp.0.join(exe_name);
    fs::write(&exe_path, &bin.bytes).unwrap();
    let out = Command::new(&exe_path)
        .output()
        .expect("execute native binary");
    let native_code = out.status.code().unwrap_or(-1);
    let native_stdout = String::from_utf8_lossy(&out.stdout).to_string();

    (
        jit_rep.exit_code,
        jit_rep.stdout,
        jit_rep.live_allocs,
        native_code,
        native_stdout,
    )
}

#[test]
fn test_wave_c2_alloc_format_println_and_tls_jit_and_native() {
    let src = r#"
        use std::boxed::Box;

        thread_local! {
            pub static COUNTER: i32 = 10;
        }

        fn main() -> i32 {
            let b: Box<i32> = Box::new(32);
            let mut v: Vec<i32> = Vec::new();
            v.push(4);
            v.push(6);
            let s = format!("sum={}", v[0] + v[1]);
            println!("msg={} tls={}", s, COUNTER::get());
            let mut total: i32 = COUNTER::get() + v.len() as i32;
            unsafe {
                total = total + *b.as_ptr();
            }
            total
        }
    "#;

    for opt in [OptLevel::O0, OptLevel::O2] {
        let (jit_code, jit_out, live_allocs, nat_code, nat_out) =
            compile_jit_and_native(src, opt, "alloc_tls");
        assert_eq!(jit_code, 44, "JIT exit code mismatch at {:?}", opt);
        assert_eq!(nat_code, 44, "native exit code mismatch at {:?}", opt);
        assert_eq!(live_allocs, 0, "JIT heap leak detected at {:?}", opt);
        assert!(
            jit_out.contains("msg=sum=10 tls=10"),
            "unexpected JIT stdout at {:?}: {:?}",
            opt,
            jit_out
        );
        assert!(
            nat_out.contains("msg=sum=10 tls=10"),
            "unexpected native stdout at {:?}: {:?}",
            opt,
            nat_out
        );
    }
}

#[test]
fn test_wave_c2_catch_unwind_lifo_raii_drop_jit_and_native() {
    let src = r#"
        use std::boxed::Box;
        use std::panic::catch_unwind;

        struct TraceDrop {
            id: i32,
        }

        impl Drop for TraceDrop {
            fn drop(&mut self) {
                println!("drop:{}", self.id);
            }
        }

        fn inner_panicking(_env: usize) -> i32 {
            let _first = TraceDrop { id: 1 };
            let _boxed: Box<i32> = Box::new(99);
            let _second = TraceDrop { id: 2 };
            panic!("boom");
            0
        }

        fn main() -> i32 {
            let caught = catch_unwind(inner_panicking as usize, 0usize);
            if caught.is_err() {
                println!("recovered");
                7
            } else {
                1
            }
        }
    "#;

    for opt in [OptLevel::O0, OptLevel::O2] {
        let (jit_code, jit_out, live_allocs, nat_code, nat_out) =
            compile_jit_and_native(src, opt, "unwind_raii");
        assert_eq!(jit_code, 7, "JIT catch_unwind failed at {:?}", opt);
        assert_eq!(nat_code, 7, "native catch_unwind failed at {:?}", opt);
        assert_eq!(live_allocs, 0, "RAII Box leaked during unwind at {:?}", opt);
        for (kind, out) in [("JIT", &jit_out), ("native", &nat_out)] {
            let pos2 = out
                .find("drop:2")
                .unwrap_or_else(|| panic!("{kind} missing drop:2 in {:?}", out));
            let pos1 = out
                .find("drop:1")
                .unwrap_or_else(|| panic!("{kind} missing drop:1 in {:?}", out));
            let pos_rec = out
                .find("recovered")
                .unwrap_or_else(|| panic!("{kind} missing recovered in {:?}", out));
            assert!(
                pos2 < pos1 && pos1 < pos_rec,
                "{kind} expected LIFO drop:2 -> drop:1 -> recovered, got {:?}",
                out
            );
        }
    }
}

#[test]
fn test_wave_c2_fs_io_env_time_via_cli_build_and_run() {
    let tmp = make_temp_dir("cli_std");
    let src_path = tmp.0.join("std_app.rs");
    let data_path = tmp.0.join("probe.txt");
    let exe_path = tmp.0.join(if cfg!(windows) {
        "std_app.exe"
    } else {
        "std_app"
    });
    let data_escaped = data_path.to_str().unwrap().replace('\\', "/");

    let src = format!(
        r#"
        use std::boxed::Box;
        use std::env;
        use std::fs::File;
        use std::io::stdout;
        use std::time::{{Duration, Instant}};

        fn main() -> i32 {{
            let t0 = Instant::now();
            let d = Duration::from_millis(5u64);
            env::set_var("RUX_WAVE_C2_ENV", "ok");
            let env_ok = match env::var("RUX_WAVE_C2_ENV") {{
                Result::Ok(_) => 1,
                Result::Err(_) => 0,
            }};
            let _out = stdout();
            let mut f = match File::create("{data}") {{
                Result::Ok(file) => file,
                Result::Err(_) => return 2,
            }};
            let payload: Box<i32> = Box::new(65);
            let _ = unsafe {{ f.write_raw(payload.as_ptr() as *const u8, 1usize) }};
            let _elapsed = t0.elapsed();
            let _ = d.as_millis();
            println!("env_ok={{}}", env_ok);
            if env_ok == 1 {{ 42 }} else {{ 3 }}
        }}
        "#,
        data = data_escaped
    );
    fs::write(&src_path, &src).unwrap();

    let build = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--opt",
            "--no-cache",
            "--out",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("rux build std_app");
    assert!(
        build.status.success(),
        "rux build failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let nat_out = Command::new(&exe_path).output().expect("run std_app.exe");
    assert_eq!(nat_out.status.code(), Some(42));
    assert!(fs::exists(&data_path).unwrap_or(false));

    let run = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args(["run", src_path.to_str().unwrap(), "--opt", "--no-cache"])
        .output()
        .expect("rux run std_app");
    assert!(
        run.status.success(),
        "rux run failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run_stdout.contains("=> 42"),
        "expected `=> 42` from rux run, got:\n{}",
        run_stdout
    );
}

#[test]
fn test_wave_c2_no_std_isolation_and_sample_size_guards() {
    let no_std_src = r#"
        #![no_std]

        fn add(a: i32, b: i32) -> i32 {
            a + b
        }

        fn main() -> i32 {
            add(20, 22)
        }
    "#;
    let mut ast = PodParser::parse_module(no_std_src).expect("parse #![no_std]");
    populate_ast_view_masks(&mut ast);
    let ext = ast.cold.pools().ext.view();
    assert_eq!(ext.std_mode, Some(StdTierMode::NoStd));
    assert_eq!(ext.std_mask, StdModuleMask::NONE);
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(sema.is_ok(), "sema failed: {:?}", sema.diagnostics);

    let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
    let std_rt_count: usize = mir
        .functions
        .iter()
        .flat_map(|f| f.insts.iter())
        .filter(|i| matches!(i, MirInst::StdRt { .. }))
        .count();
    assert_eq!(std_rt_count, 0, "#![no_std] must emit 0 StdRt instructions");

    let img = StaticLinker::link_standalone(&mir, TargetTriple::host(), OptLevel::O2)
        .expect("link #![no_std]");
    assert_eq!(
        img.sections.runtime_stub_bytes, 0,
        "#![no_std] pure fn must emit 0 runtime stub bytes"
    );

    let tmp = make_temp_dir("no_std_sizes");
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
            "`{}` size {} B exceeded budget {} B",
            input,
            size,
            max_bytes
        );
    }
}

fn run_rustc_and_compare(rustc_src: &str, tag: &str, expected_code: i32, expected_stdout: &str) {
    let tmp = make_temp_dir(tag);
    let rs_path = tmp.0.join("ref_app.rs");
    let exe_path = tmp.0.join(if cfg!(windows) {
        "ref_app.exe"
    } else {
        "ref_app"
    });
    fs::write(&rs_path, rustc_src).unwrap();
    let compile = Command::new("rustc")
        .args([
            "-O",
            rs_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("invoke rustc -O");
    assert!(
        compile.status.success(),
        "rustc -O failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let out = Command::new(&exe_path).output().expect("run rustc binary");
    assert_eq!(out.status.code(), Some(expected_code));
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert_eq!(stdout, expected_stdout.replace("\r\n", "\n"));
}

#[test]
fn test_wave_c2_thread_arc_mutex_rwlock_condvar_mpsc_jit_and_native() {
    let rux_src = r#"
        use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
        use std::sync::mpsc::channel;
        use std::thread;

        fn main() -> i32 {
            let shared: Arc<Mutex<i32>> = Arc::new(Mutex::new(10));
            let rw: Arc<RwLock<i32>> = Arc::new(RwLock::new(5));
            let pair = channel::<i32>();

            let mut once: OnceLock<i32> = OnceLock::new();
            let _ = once.set(7);
            let once_val: i32 = match once.get() {
                Option::Some(v) => v,
                Option::None => 0,
            };

            let m1: Arc<Mutex<i32>> = Arc::clone(&shared);
            let tx1 = pair.tx.clone();
            let h1 = thread::spawn(move || -> i32 {
                let mp = m1.as_ptr();
                unsafe {
                    let mut g = match (*mp).lock() {
                        Result::Ok(guard) => guard,
                        Result::Err(_) => return -1,
                    };
                    g.set(g.get() + 20);
                }
                let _ = tx1.send(101);
                11
            });

            let m2: Arc<Mutex<i32>> = Arc::clone(&shared);
            let rw2: Arc<RwLock<i32>> = Arc::clone(&rw);
            let tx2 = pair.tx.clone();
            let h2 = thread::spawn(move || -> i32 {
                unsafe {
                    let mut g = match (*m2.as_ptr()).lock() {
                        Result::Ok(guard) => guard,
                        Result::Err(_) => return -1,
                    };
                    g.set(g.get() + 30);
                    let mut wg = match (*rw2.as_ptr()).write() {
                        Result::Ok(guard) => guard,
                        Result::Err(_) => return -1,
                    };
                    wg.set(wg.get() + 15);
                }
                let _ = tx2.send(102);
                12
            });

            let j1: i32 = match h1.join() {
                Result::Ok(v) => v,
                Result::Err(_) => -1,
            };
            let j2: i32 = match h2.join() {
                Result::Ok(v) => v,
                Result::Err(_) => -1,
            };

            let c1: i32 = match pair.rx.recv() {
                Result::Ok(v) => v,
                Result::Err(_) => -1,
            };
            let c2: i32 = match pair.rx.recv() {
                Result::Ok(v) => v,
                Result::Err(_) => -1,
            };
            let empty_res: i32 = match pair.rx.try_recv() {
                Result::Ok(_) => 1,
                Result::Err(_) => 0,
            };

            let mut cv = Condvar::new();
            cv.notify_one();

            let final_mutex: i32 = unsafe {
                let g = match (*shared.as_ptr()).lock() {
                    Result::Ok(guard) => guard,
                    Result::Err(_) => return -1,
                };
                g.get()
            };
            let final_rw: i32 = unsafe {
                let rg = match (*rw.as_ptr()).read() {
                    Result::Ok(guard) => guard,
                    Result::Err(_) => return -1,
                };
                rg.get()
            };

            let chan_sum: i32 = c1 + c2;
            let join_sum: i32 = j1 + j2;
            println!(
                "mutex={} rw={} join={} chan={} empty={} once={}",
                final_mutex, final_rw, join_sum, chan_sum, empty_res, once_val
            );
            final_mutex + final_rw + join_sum - 100
        }
    "#;

    let rustc_ref = r#"
        use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, RwLock};
        use std::thread;

        fn main() {
            let shared = Arc::new(Mutex::new(10i32));
            let rw = Arc::new(RwLock::new(5i32));
            let (tx, rx) = mpsc::channel::<i32>();
            let once = OnceLock::new();
            let _ = once.set(7i32);
            let once_val = *once.get().unwrap_or(&0);

            let m1 = Arc::clone(&shared);
            let tx1 = tx.clone();
            let h1 = thread::spawn(move || -> i32 {
                *m1.lock().unwrap() += 20;
                tx1.send(101).unwrap();
                11
            });

            let m2 = Arc::clone(&shared);
            let rw2 = Arc::clone(&rw);
            let tx2 = tx.clone();
            let h2 = thread::spawn(move || -> i32 {
                *m2.lock().unwrap() += 30;
                *rw2.write().unwrap() += 15;
                tx2.send(102).unwrap();
                12
            });

            let j1 = h1.join().unwrap();
            let j2 = h2.join().unwrap();
            let c1 = rx.recv().unwrap();
            let c2 = rx.recv().unwrap();
            let empty_res = i32::from(rx.try_recv().is_ok());
            let cv = Condvar::new();
            cv.notify_one();

            let final_mutex = *shared.lock().unwrap();
            let final_rw = *rw.read().unwrap();
            let chan_sum = c1 + c2;
            let join_sum = j1 + j2;
            println!(
                "mutex={} rw={} join={} chan={} empty={} once={}",
                final_mutex, final_rw, join_sum, chan_sum, empty_res, once_val
            );
            std::process::exit(final_mutex + final_rw + join_sum - 100);
        }
    "#;

    let expected_stdout = "mutex=60 rw=20 join=23 chan=203 empty=0 once=7\n";
    let expected_code = 60 + 20 + 23 - 100; // 3

    for opt in [OptLevel::O0, OptLevel::O2] {
        let (jit_code, jit_out, live_allocs, nat_code, nat_out) =
            compile_jit_and_native(rux_src, opt, "sync_thread");
        assert_eq!(jit_code, expected_code, "JIT exit mismatch at {:?}", opt);
        assert_eq!(nat_code, expected_code, "Native exit mismatch at {:?}", opt);
        assert_eq!(live_allocs, 0, "JIT heap leak detected at {:?}", opt);
        assert_eq!(jit_out.replace("\r\n", "\n"), expected_stdout);
        assert_eq!(nat_out.replace("\r\n", "\n"), expected_stdout);
    }
    run_rustc_and_compare(rustc_ref, "rustc_sync_ref", expected_code, expected_stdout);
}

#[test]
fn test_wave_c2_net_tcp_udp_buf_io_env_and_process_command_jit_and_native() {
    let tmp = make_temp_dir("os_net_proc");
    let io_file = tmp.0.join("buffered.txt");
    let io_escaped = io_file.to_str().unwrap().replace('\\', "/");

    let (shell_prog, shell_arg1, shell_ok_cmd, shell_fail_cmd) = if cfg!(windows) {
        ("cmd.exe", "/C", "echo rux_proc_ok", "exit 9")
    } else {
        ("sh", "-c", "echo rux_proc_ok", "exit 9")
    };

    let rux_src = format!(
        r#"
        use std::env;
        use std::fs::File;
        use std::io::{{BufReader, BufWriter}};
        use std::net::{{Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket}};
        use std::process::{{Command, Stdio}};
        use std::thread;

        fn main() -> i32 {{
            env::set_var("RUX_WAVE_C2_VAL", "hello_rux");
            let env_match: i32 = match env::var("RUX_WAVE_C2_VAL") {{
                Result::Ok(val) => if val == "hello_rux" {{ 1 }} else {{ 0 }},
                Result::Err(_) => 0,
            }};

            // Buffered file write & read_line
            let wf = match File::create("{io_path}") {{
                Result::Ok(f) => f,
                Result::Err(_) => return 10,
            }};
            let mut bw = BufWriter::new(wf);
            let l1 = "alpha\n";
            let l2 = "beta\n";
            let _ = bw.write_raw(l1.as_ptr(), l1.len() as usize);
            let _ = bw.write_raw(l2.as_ptr(), l2.len() as usize);
            let _ = bw.flush_raw();

            let rf = match File::open("{io_path}") {{
                Result::Ok(f) => f,
                Result::Err(_) => return 11,
            }};
            let mut br = BufReader::new(rf);
            let mut s1 = String::new();
            let mut s2 = String::new();
            let _ = br.read_line(&mut s1);
            let _ = br.read_line(&mut s2);
            let io_ok: i32 = if s1 == "alpha\n" && s2 == "beta\n" {{ 1 }} else {{ 0 }};

            // TCP loopback echo
            let listener = match TcpListener::bind(SocketAddr::new(Ipv4Addr::localhost(), 0u16)) {{
                Result::Ok(l) => l,
                Result::Err(_) => return 12,
            }};
            let srv_addr = match listener.local_addr() {{
                Result::Ok(a) => a,
                Result::Err(_) => return 13,
            }};
            let srv_h = thread::spawn(move || -> i32 {{
                let mut conn = match listener.accept() {{
                    Result::Ok(c) => c,
                    Result::Err(_) => return -1,
                }};
                let mut buf: [u8; 16] = [0u8; 16];
                let n: usize = match conn.read_raw(buf.as_mut_ptr(), 16usize) {{
                    Result::Ok(v) => v,
                    Result::Err(_) => return -1,
                }};
                let _ = conn.write_raw(buf.as_ptr(), n);
                n as i32
            }});
            let mut client = match TcpStream::connect(srv_addr) {{
                Result::Ok(c) => c,
                Result::Err(_) => return 14,
            }};
            let msg = "ping";
            let _ = client.write_raw(msg.as_ptr(), 4usize);
            let mut rbuf: [u8; 16] = [0u8; 16];
            let r_n: usize = match client.read_raw(rbuf.as_mut_ptr(), 16usize) {{
                Result::Ok(v) => v,
                Result::Err(_) => 0usize,
            }};
            let srv_n: i32 = match srv_h.join() {{
                Result::Ok(v) => v,
                Result::Err(_) => -1,
            }};
            let tcp_ok: i32 = if r_n == 4usize
                && srv_n == 4
                && rbuf[0] == 112u8
                && rbuf[1] == 105u8
                && rbuf[2] == 110u8
                && rbuf[3] == 103u8
            {{ 1 }} else {{ 0 }};

            // UDP loopback
            let udp_rx = match UdpSocket::bind(SocketAddr::new(Ipv4Addr::localhost(), 0u16)) {{
                Result::Ok(u) => u,
                Result::Err(_) => return 15,
            }};
            let udp_tx = match UdpSocket::bind(SocketAddr::new(Ipv4Addr::localhost(), 0u16)) {{
                Result::Ok(u) => u,
                Result::Err(_) => return 16,
            }};
            let udp_addr = match udp_rx.local_addr() {{
                Result::Ok(a) => a,
                Result::Err(_) => return 17,
            }};
            let _ = udp_tx.send_to(b"OK", udp_addr);
            let mut ubuf: [u8; 8] = [0u8; 8];
            let un: usize = match udp_rx.recv_from(&mut ubuf) {{
                Result::Ok(v) => v,
                Result::Err(_) => 0usize,
            }};
            let udp_ok: i32 = if un == 2usize && ubuf[0] == 79u8 && ubuf[1] == 75u8 {{ 1 }} else {{ 0 }};

            // process::Command piped stdout & exit status
            let mut cmd_ok = Command::new("{sh_prog}");
            cmd_ok.arg("{sh_a1}").arg("{sh_ok}").stdout(Stdio::piped());
            let proc_out_ok: i32 = match cmd_ok.output() {{
                Result::Ok(out) => {{
                    if out.status.success() && out.stdout.len() >= 11usize {{ 1 }} else {{ 0 }}
                }},
                Result::Err(_) => 0,
            }};
            let mut cmd_fail = Command::new("{sh_prog}");
            cmd_fail.arg("{sh_a1}").arg("{sh_fail}");
            let proc_code: i32 = match cmd_fail.status() {{
                Result::Ok(st) => st.code(),
                Result::Err(_) => -1,
            }};

            println!(
                "env={{}} io={{}} tcp={{}} udp={{}} proc_ok={{}} proc_code={{}}",
                env_match, io_ok, tcp_ok, udp_ok, proc_out_ok, proc_code
            );
            env_match + io_ok + tcp_ok + udp_ok + proc_out_ok + proc_code
        }}
        "#,
        io_path = io_escaped,
        sh_prog = shell_prog,
        sh_a1 = shell_arg1,
        sh_ok = shell_ok_cmd,
        sh_fail = shell_fail_cmd,
    );

    let rustc_ref = format!(
        r#"
        use std::env;
        use std::fs::File;
        use std::io::{{BufRead, BufReader, BufWriter, Read, Write}};
        use std::net::{{Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket}};
        use std::process::{{Command, Stdio}};
        use std::thread;

        fn main() {{
            env::set_var("RUX_WAVE_C2_VAL", "hello_rux");
            let env_match = i32::from(env::var("RUX_WAVE_C2_VAL").ok().as_deref() == Some("hello_rux"));
            let path = "{io_path}_rustc";
            {{
                let mut bw = BufWriter::new(File::create(path).unwrap());
                bw.write_all(b"alpha\nbeta\n").unwrap();
                bw.flush().unwrap();
            }}
            let mut br = BufReader::new(File::open(path).unwrap());
            let mut s1 = String::new();
            let mut s2 = String::new();
            br.read_line(&mut s1).unwrap();
            br.read_line(&mut s2).unwrap();
            let io_ok = i32::from(s1 == "alpha\n" && s2 == "beta\n");

            let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
            let srv_addr = listener.local_addr().unwrap();
            let srv_h = thread::spawn(move || -> i32 {{
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 16];
                let n = conn.read(&mut buf).unwrap();
                conn.write_all(&buf[..n]).unwrap();
                n as i32
            }});
            let mut client = TcpStream::connect(srv_addr).unwrap();
            client.write_all(b"ping").unwrap();
            let mut rbuf = [0u8; 16];
            let r_n = client.read(&mut rbuf).unwrap();
            let srv_n = srv_h.join().unwrap();
            let tcp_ok = i32::from(r_n == 4 && srv_n == 4 && &rbuf[..4] == b"ping");

            let udp_rx = UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
            let udp_tx = UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
            let udp_addr = udp_rx.local_addr().unwrap();
            udp_tx.send_to(b"OK", udp_addr).unwrap();
            let mut ubuf = [0u8; 8];
            let (un, _) = udp_rx.recv_from(&mut ubuf).unwrap();
            let udp_ok = i32::from(un == 2 && &ubuf[..2] == b"OK");

            let out = Command::new("{sh_prog}").args(["{sh_a1}", "{sh_ok}"]).stdout(Stdio::piped()).output().unwrap();
            let proc_out_ok = i32::from(out.status.success() && out.stdout.len() >= 11);
            let st = Command::new("{sh_prog}").args(["{sh_a1}", "{sh_fail}"]).status().unwrap();
            let proc_code = st.code().unwrap_or(-1);
            let _ = std::fs::remove_file(path);

            println!(
                "env={{}} io={{}} tcp={{}} udp={{}} proc_ok={{}} proc_code={{}}",
                env_match, io_ok, tcp_ok, udp_ok, proc_out_ok, proc_code
            );
            std::process::exit(env_match + io_ok + tcp_ok + udp_ok + proc_out_ok + proc_code);
        }}
        "#,
        io_path = io_escaped,
        sh_prog = shell_prog,
        sh_a1 = shell_arg1,
        sh_ok = shell_ok_cmd,
        sh_fail = shell_fail_cmd,
    );

    let expected_stdout = "env=1 io=1 tcp=1 udp=1 proc_ok=1 proc_code=9\n";
    let expected_code = 14;

    for opt in [OptLevel::O0, OptLevel::O2] {
        let (jit_code, jit_out, live_allocs, nat_code, nat_out) =
            compile_jit_and_native(&rux_src, opt, "os_net_proc_run");
        assert_eq!(jit_code, expected_code, "JIT exit mismatch at {:?}", opt);
        assert_eq!(nat_code, expected_code, "Native exit mismatch at {:?}", opt);
        assert_eq!(live_allocs, 0, "JIT heap leak detected at {:?}", opt);
        assert_eq!(jit_out.replace("\r\n", "\n"), expected_stdout);
        assert_eq!(nat_out.replace("\r\n", "\n"), expected_stdout);
    }
    run_rustc_and_compare(&rustc_ref, "rustc_os_ref", expected_code, expected_stdout);
}
