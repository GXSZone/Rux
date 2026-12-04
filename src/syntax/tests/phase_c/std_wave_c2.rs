//! Phase C Wave C2 unit tests: modular `std` shards, lazy `StdModuleMask` injection,
//! `#![no_std]` zero-bloat isolation, and format/macro expansion pipeline.

use crate::core::ext_meta::{StdModuleMask, StdTierMode};
use crate::core::pod_ast::StmtView;
use crate::core::StmtId;
use crate::syntax::lexer::SwarLexer;
use crate::syntax::macro_exp::format_args::{
    parse_format_template, FormatKind, FormatPieceSpec, FormatSelector,
};
use crate::syntax::std_inject::{
    resolve_transitive_std_mask, scan_std_requirements, SHARD_COLLECTIONS_EXT, SHARD_CORE_ALLOC,
    SHARD_ENV_PROC, SHARD_IO_FS, SHARD_NET_TIME, SHARD_PANIC_TLS, SHARD_SYNC_THREAD,
};
use crate::syntax::tests::collect_stmt_calls_and_vars;
use crate::syntax::PodParser;

fn collect_all_callees(table: &crate::core::pod_ast::AstTable, fn_name: &str) -> Vec<String> {
    let f = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == fn_name)
        .unwrap_or_else(|| panic!("missing function `{}`", fn_name));
    let mut callees = Vec::new();
    let mut has_continue = false;
    collect_stmt_calls_and_vars(
        table,
        f.stmt_start as usize,
        f.stmt_len as usize,
        &mut callees,
        &mut has_continue,
    );
    callees
}

#[test]
fn test_all_embedded_std_shards_parse_cleanly() {
    let mut failures = Vec::new();
    for (name, src) in [
        ("core_alloc", SHARD_CORE_ALLOC),
        ("panic_tls", SHARD_PANIC_TLS),
        ("io_fs", SHARD_IO_FS),
        ("env_proc", SHARD_ENV_PROC),
        ("sync_thread", SHARD_SYNC_THREAD),
        ("net_time", SHARD_NET_TIME),
        ("collections_ext", SHARD_COLLECTIONS_EXT),
    ] {
        if let Err(errs) = PodParser::parse_module(src) {
            for e in errs {
                failures.push(format!("{}: {:?}", name, e));
            }
        }
    }
    assert!(failures.is_empty(), "shard errors:\n{}", failures.join("\n"));
}

#[test]
fn test_no_std_zero_bloat_and_no_injected_items() {
    let src = r#"
#![no_std]

use std::fs::File;

fn helper(x: i32) -> i32 {
    x + 1
}

fn main() -> i32 {
    let v = vec![1, 2, 3];
    let s = format!("v0={}", v[0]);
    println!("len={} s={}", v.len(), s);
    helper(41)
}
"#;
    let table = PodParser::parse_module(src).expect("#![no_std] module must parse cleanly");
    let ext = table.cold.pools().ext.view();
    assert_eq!(ext.std_mode, Some(StdTierMode::NoStd));
    assert_eq!(ext.std_mask, StdModuleMask::NONE);
    assert!(
        ext.link_libs.is_empty() && ext.extern_fns.is_empty(),
        "no_std crate must not pull OS/FFI link libs or extern fns"
    );
    assert!(
        table.structs.is_empty(),
        "no_std crate must inject 0 std structs, got {}",
        table.structs.len()
    );
    assert_eq!(
        table.functions.len(),
        2,
        "no_std crate must contain only the 2 user functions"
    );
}

#[test]
fn test_lazy_std_mask_transitive_resolution_and_demand_injection() {
    let cases = [
        (
            "fn f() { println!(\"ok\"); }",
            StdModuleMask::CORE_ALLOC,
            StdModuleMask::NONE,
        ),
        (
            "use std::boxed::Box;\nfn f() { let b: Box<i32> = Box::new(1); }",
            StdModuleMask::CORE_ALLOC,
            StdModuleMask::CORE_ALLOC,
        ),
        (
            "fn f() { panic!(\"boom\"); }",
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::PANIC_TLS),
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::PANIC_TLS),
        ),
        (
            "use std::fs::File;\nfn f() {}",
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
        ),
        (
            "use std::fs::read_to_string;\nfn f() {}",
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
            StdModuleMask::NONE,
        ),
        (
            "use std::process::Command;\nfn f() {}",
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::IO_FS)
                .union(StdModuleMask::ENV_PROC),
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::IO_FS)
                .union(StdModuleMask::ENV_PROC),
        ),
        (
            "use std::sync::Mutex;\nfn f() {}",
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::PANIC_TLS)
                .union(StdModuleMask::SYNC_THREAD),
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::PANIC_TLS)
                .union(StdModuleMask::SYNC_THREAD),
        ),
        (
            "use std::time::Duration;\nfn f() {}",
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::IO_FS)
                .union(StdModuleMask::NET_TIME),
            StdModuleMask::CORE_ALLOC
                .union(StdModuleMask::IO_FS)
                .union(StdModuleMask::NET_TIME),
        ),
        (
            "use std::fs;\nfn f() { let _ = fs::File::open(\"a.txt\"); }",
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
            StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
        ),
    ];

    for (src, exp_mask, exp_inject) in cases {
        let tokens = SwarLexer::tokenize(src);
        let scan = scan_std_requirements(src, &tokens, None);
        assert!(!scan.has_no_std, "src={}", src);
        assert_eq!(scan.mask, exp_mask, "mask mismatch for src={}", src);
        assert_eq!(
            scan.inject_mask, exp_inject,
            "inject_mask mismatch for src={}",
            src
        );
    }

    assert_eq!(
        resolve_transitive_std_mask(StdModuleMask::NET_TIME),
        StdModuleMask::CORE_ALLOC
            .union(StdModuleMask::IO_FS)
            .union(StdModuleMask::NET_TIME)
    );
    assert_eq!(
        resolve_transitive_std_mask(StdModuleMask::SYNC_THREAD),
        StdModuleMask::CORE_ALLOC
            .union(StdModuleMask::PANIC_TLS)
            .union(StdModuleMask::SYNC_THREAD)
    );
}

#[test]
fn test_lazy_std_injection_only_loads_needed_shards() {
    let io_src = r#"
use std::fs::{File, OpenOptions};

fn touch_file() {
    let mut opts = OpenOptions::new();
    let _ = opts.read(true);
    let _ = File::open("demo.txt");
}
"#;
    let io_tbl = PodParser::parse_module(io_src).expect("io_fs user module must parse");
    let io_ext = io_tbl.cold.pools().ext.view();
    assert_eq!(io_ext.std_mode, Some(StdTierMode::StdTiered));
    assert_eq!(
        io_ext.std_mask,
        StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS)
    );
    let struct_names: Vec<&str> = io_tbl
        .structs
        .iter()
        .map(|s| io_tbl.symbols.resolve(s.name))
        .collect();
    assert!(struct_names.contains(&"std::fs::File"));
    assert!(struct_names.contains(&"std::fs::OpenOptions"));
    assert!(
        !struct_names.contains(&"std::net::TcpListener"),
        "unused net_time shard must NOT be injected"
    );
    assert!(
        !struct_names.contains(&"std::process::Command"),
        "unused env_proc shard must NOT be injected"
    );
}

#[test]
fn test_std_shard_core_alloc_and_panic_instantiation() {
    let src = r#"
use std::boxed::Box;
use std::rc::Rc;
use std::collections::BTreeMap;
use std::fmt::Formatter;
use std::panic::Location;

fn exercise_core() -> i32 {
    let b: Box<i32> = Box::new(7);
    let b2 = std::boxed::Box::<i32>::new(9);
    let r: Rc<i32> = Rc::new(11);
    let rc_cnt = Rc::strong_count(&r);
    let map: BTreeMap<i32, i32> = BTreeMap::new();
    let mut fmt = Formatter::new();
    let _ = fmt.write_str("ok");
    let loc = Location::new(core::ptr::null(), 0usize, 10u32, 2u32);
    let _ = (b, b2, map.len(), rc_cnt, loc.line());
    0
}
"#;
    let table = PodParser::parse_module(src).expect("core_alloc + panic_tls instantiation must parse");
    let struct_names: Vec<&str> = table.structs.iter().map(|s| table.symbols.resolve(s.name)).collect();
    for expected in ["Box__i32", "Rc__i32", "BTreeMap__i32__i32", "std::fmt::Formatter"] {
        assert!(struct_names.contains(&expected), "missing `{}`", expected);
    }
}

#[test]
fn test_std_shard_env_proc_instantiation() {
    let src = r#"
use std::env;
use std::process::{Command, Stdio};

fn exercise_env() -> i32 {
    let _ = env::temp_dir();
    let mut cmd = Command::new("echo");
    let _ = cmd.arg("hi").stdout(Stdio::piped());
    0
}
"#;
    let table = PodParser::parse_module(src).expect("env_proc instantiation must parse");
    let struct_names: Vec<&str> = table.structs.iter().map(|s| table.symbols.resolve(s.name)).collect();
    assert!(struct_names.contains(&"std::process::Command"));
}

#[test]
fn test_std_shard_sync_arc_instantiation() {
    let src = r#"
use std::sync::Arc;

fn exercise_arc() -> i32 {
    let a: Arc<i32> = Arc::new(3);
    let _ = a;
    0
}
"#;
    let table = PodParser::parse_module(src).expect("Arc instantiation must parse");
    assert!(table.structs.iter().any(|s| table.symbols.resolve(s.name) == "Arc__i32"));
}

#[test]
fn test_std_shard_sync_mutex_instantiation() {
    let src = r#"
use std::sync::Mutex;

fn exercise_mutex() -> i32 {
    let mut m: Mutex<i32> = Mutex::new(5);
    let _ = m.lock();
    0
}
"#;
    let table = PodParser::parse_module(src).expect("Mutex instantiation must parse");
    assert!(table.structs.iter().any(|s| table.symbols.resolve(s.name) == "Mutex__i32"));
}

#[test]
fn test_std_shard_sync_oncelock_barrier_thread_instantiation() {
    let src = r#"
use std::sync::{OnceLock, Barrier};
use std::thread;

fn exercise_misc_sync() -> i32 {
    let mut lock: OnceLock<i32> = OnceLock::new();
    let _ = lock.set(1);
    let bar = Barrier::new(2usize);
    let _ = bar.wait();
    let _ = thread::current();
    0
}
"#;
    let table = PodParser::parse_module(src).expect("OnceLock/Barrier/thread must parse");
    assert!(table.structs.iter().any(|s| table.symbols.resolve(s.name) == "OnceLock__i32"));
}

#[test]
fn test_std_shard_sync_mpsc_instantiation() {
    let src = r#"
use std::sync::mpsc::channel;

fn exercise_mpsc() -> i32 {
    let pair = channel::<i32>();
    let _ = pair.tx.send(42);
    0
}
"#;
    let table = PodParser::parse_module(src).expect("mpsc channel instantiation must parse");
    assert!(table.structs.iter().any(|s| table.symbols.resolve(s.name) == "ChannelPair__i32"));
}

#[test]
fn test_std_shard_net_time_instantiation() {
    let src = r#"
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn exercise_net_time() -> i32 {
    let addr = SocketAddr::new(Ipv4Addr::localhost(), 0u16);
    let _ = TcpListener::bind(addr);
    let d1 = Duration::from_millis(250u64);
    let d2 = Duration::from_secs(1u64);
    let _ = d2.saturating_sub(d1);
    let t0 = Instant::now();
    let _ = t0.elapsed();
    let now = SystemTime::now();
    let _ = now.duration_since(UNIX_EPOCH);
    0
}
"#;
    let table = PodParser::parse_module(src).expect("net_time instantiation must parse");
    let ext = table.cold.pools().ext.view();
    assert_eq!(ext.std_mode, Some(StdTierMode::StdTiered));
    assert_eq!(
        ext.std_mask,
        StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS).union(StdModuleMask::NET_TIME)
    );
    let struct_names: Vec<&str> = table.structs.iter().map(|s| table.symbols.resolve(s.name)).collect();
    assert!(struct_names.contains(&"std::net::TcpListener"));
    assert!(struct_names.contains(&"std::time::Duration"));
}

#[test]
fn test_format_specifier_parser_and_macro_pipeline() {
    let pieces = parse_format_template(
        "a={} b={:?} c={:#?} d={:x} e={:X} f={:#x} g={:#X} h={:b} i={:o} j={:p} k={:.2} l={:04} m={:>8} p1={1} n={name} {{lit}}",
    );
    assert!(matches!(
        pieces.as_slice(),
        [
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s0 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s1 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s2 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s3 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s4 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s5 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s6 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s7 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s8 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s9 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s10 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s11 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Next, spec: s12 },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Positional(1), .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Named(_), .. },
            FormatPieceSpec::Literal(_),
        ] if s0.kind == FormatKind::Display
            && s1.kind == FormatKind::Debug
            && s2.kind == FormatKind::DebugPretty
            && s3.kind == FormatKind::LowerHex
            && s4.kind == FormatKind::UpperHex
            && s5.kind == FormatKind::LowerHexAlt
            && s6.kind == FormatKind::UpperHexAlt
            && s7.kind == FormatKind::Binary
            && s8.kind == FormatKind::Octal
            && s9.kind == FormatKind::Pointer
            && s10.precision == Some(2)
            && s11.zero_pad && s11.width == Some(4)
            && s12.align == Some('>') && s12.width == Some(8)
    ));

    let src = r#"
thread_local! {
    pub static TLS_COUNT: i32 = 42;
}

fn check_macros(ptr: *const u8) -> i32 {
    let x = 255;
    let y = 3.14159;
    let mut out = String::new();
    let s = format!(
        "hex={:#x} HEX={:X} bin={:b} oct={:o} ptr={:p} prec={:.2} dbg={:?} pos={1}:{0} named={tag} cap={x}",
        x, 9, ptr, y, "hi", tag = 77
    );
    let _ = write!(&mut out, "w={}", s);
    let _ = writeln!(&mut out, " end");
    println!("plain {1} {0}", 10, 20);
    println!("dbg={:?} hex={:x}", x, x);
    eprintln!("err={}", x);
    let v1 = vec!(1, 2, 3);
    let v2 = vec!{4, 5};
    let tls_val = TLS_COUNT::get();
    if tls_val < 0 {
        panic!("bad tls {}", tls_val);
    }
    v1.len() + v2.len() + tls_val
}
"#;
    let table = PodParser::parse_module(src).expect("format/macro/thread_local module must parse");
    let callees = collect_all_callees(&table, "check_macros");
    for expected in [
        "__rux_push_hex_lower",
        "__rux_push_hex_upper",
        "__rux_push_bin",
        "__rux_push_oct",
        "__rux_push_ptr",
        "__rux_push_fmt_prec",
        "__rux_push_debug",
        "__rux_eprint",
        "__rux_panic_msg",
        "TLS_COUNT::get",
        "String::push_str",
    ] {
        assert!(
            callees.iter().any(|c| c == expected),
            "expected `{}` in callees {:?}",
            expected,
            callees
        );
    }

    let check_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "check_macros")
        .unwrap();
    let has_print_stmt = (0..check_fn.stmt_len as usize).any(|off| {
        matches!(
            table.pod.stmt_node(StmtId(check_fn.stmt_start + off as u32)),
            Some((StmtView::Print { .. }, _))
        )
    });
    assert!(has_print_stmt, "println! must lower to StmtView::Print");

    let tls_struct = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "TLS_COUNT");
    assert!(tls_struct.is_some(), "thread_local! must synthesize struct TLS_COUNT");
}

#[test]
fn test_mod_local_struct_qualified_calls_and_builtin_string_preservation() {
    let src = r#"
use std::fs::File;
use std::io::stdout;
use std::string::String;
use std::time::Instant;

fn f() -> i32 {
    let _out = stdout();
    let _now = Instant::now();
    let _s = String::new();
    let _res = File::open("demo.txt");
    0
}
"#;
    let table = PodParser::parse_module(src).expect("std module calls must parse cleanly");
    assert!(
        !table
            .structs
            .iter()
            .any(|s| {
                let n = table.symbols.resolve(s.name);
                n == "String" || n == "std::string::String"
            }),
        "core_alloc must leave String as built-in TypeId::STRING without emitting a String StructDef"
    );

    let err_callees = collect_all_callees(&table, "std::io::Error::last_os_error");
    assert!(
        err_callees
            .iter()
            .any(|c| c == "std::io::Error::from_raw_os_error"),
        "expected std::io::Error::from_raw_os_error, got {:?}",
        err_callees
    );

    let stdout_callees = collect_all_callees(&table, "std::io::Stdout::write_bytes");
    assert!(
        stdout_callees
            .iter()
            .any(|c| c == "std::io::Error::last_os_error"),
        "expected std::io::Error::last_os_error, got {:?}",
        stdout_callees
    );

    let open_callees = collect_all_callees(&table, "std::fs::File::open");
    assert!(
        open_callees
            .iter()
            .any(|c| c == "std::fs::File::open_with_flags"),
        "expected std::fs::File::open_with_flags, got {:?}",
        open_callees
    );

    let opts_callees = collect_all_callees(&table, "std::fs::File::options");
    assert!(
        opts_callees
            .iter()
            .any(|c| c == "std::fs::OpenOptions::new"),
        "expected std::fs::OpenOptions::new, got {:?}",
        opts_callees
    );

    let elapsed_callees = collect_all_callees(&table, "std::time::Instant::elapsed");
    assert!(
        elapsed_callees
            .iter()
            .any(|c| c == "std::time::Instant::now"),
        "expected std::time::Instant::now, got {:?}",
        elapsed_callees
    );
}

#[test]
fn test_array_and_vec_as_ptr_as_mut_ptr_routing() {
    let src = r#"
struct Holder {
    arr: [u64; 4],
}

fn probe(h: &mut Holder) -> *const u8 {
    let mut buf: [u8; 16] = [0u8; 16];
    let mut v: Vec<u16> = Vec::new();
    let _p1: *const u8 = buf.as_ptr();
    let _p2: *mut u8 = buf.as_mut_ptr();
    let _p3: *mut u64 = h.arr.as_mut_ptr();
    let _p4: *const u16 = v.as_ptr();
    let _p5: *mut u16 = v.as_mut_ptr();
    buf.as_ptr()
}
"#;
    let table = PodParser::parse_module(src).expect("array/vec ptr methods must parse");
    let callees = collect_all_callees(&table, "probe");
    for expected in [
        "Array::as_ptr",
        "Array::as_mut_ptr",
        "Vec::as_ptr",
        "Vec::as_mut_ptr",
    ] {
        assert!(
            callees.iter().any(|c| c == expected),
            "expected `{}` in callees {:?}",
            expected,
            callees
        );
    }
    assert!(
        !callees
            .iter()
            .any(|c| c == "Self::as_ptr" || c == "Self::as_mut_ptr"),
        "unexpected Self::as_ptr fallback in {:?}",
        callees
    );
}

#[test]
fn test_all_embedded_std_shards_parse_under_windows_and_unix_cfg() {
    use crate::core::ext_meta::CfgEnv;
    use crate::core::TargetTriple;

    for target in [TargetTriple::X86_64Windows, TargetTriple::X86_64Linux] {
        let env = CfgEnv::new(target);
        for (name, src) in [
            ("core_alloc", SHARD_CORE_ALLOC),
            ("panic_tls", SHARD_PANIC_TLS),
            ("io_fs", SHARD_IO_FS),
            ("env_proc", SHARD_ENV_PROC),
            ("sync_thread", SHARD_SYNC_THREAD),
            ("net_time", SHARD_NET_TIME),
        ] {
            if let Err(errs) = PodParser::parse_module_with_cfg(src, &env) {
                panic!("{} failed under {:?}: {:?}", name, target, errs);
            }
        }
    }
}
