//! # Wave 2A-R20 End-to-End 5-Way Parity & Heap Safety Suite
//!
//! Covers all R19-NEW-1..2 and R19-BUG1..4 fixes plus derived adversarial scenarios:
//! - R19-NEW-1: Non-owning `&String` elements in `[&String; N]`, `Vec<&String>`, `Option<&String>`,
//!   and structs with method dispatch (`.len()`, `.is_empty()`, `.starts_with()`, `.trim()`, `.parse()`, `.as_bytes()`).
//! - R19-BUG4: `Option<&String>` match bindings + `HashMap<_, &V>` / `HashMap<_, &String>` readonly indexing.
//! - R19-BUG1: Dynamic-index `IndexAssign` over `[... &mut T ...]` without clobbering old hosts.
//! - R19-BUG2: Control-flow (`if` / `match`) construction of `[... &mut T ...]` and realloc writeback.
//! - R19-BUG3: Inline, deep non-inline, by-value array/struct calls containing `&mut` fields + realloc writeback.
//! - R19-NEW-2: `Option<&mut Vec<String>>`, `Result<&mut Vec<String>, i32>`, `Vec<&mut Vec<String>>`,
//!   and scalar `&mut i32` inside containers/structs with 5-way parity (`MirVm(O0/O2)` == `HostJit(O2)` ==
//!   `Arm64VerifierVm(O2)` == `rustc -O`) and zero-leak `HeapAudit`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rux::core::{OptLevel, TargetTriple};
use rux::emit::JitExecutor;
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::SemaAnalyzer;
use rux::syntax::PodParser;

fn verify_five_way_and_zero_leak(name: &str, rux_src: &str, rustc_src: &str, expected: &str) {
    let ast = PodParser::parse_module(rux_src)
        .unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.is_ok(),
        "{name}: unexpected sema errors: {:?}",
        sema.diagnostics
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&ast, opt);
        let (ret, out, audit) = MirVm::execute_audited(&mir, &[0, 0])
            .unwrap_or_else(|e| panic!("{name}: MirVm({opt:?}) failed: {e}"));
        assert_eq!(ret, 0, "{name}: MirVm({opt:?}) nonzero exit code {ret}");
        assert_eq!(out, expected, "{name}: MirVm({opt:?}) stdout mismatch");
        assert_eq!(audit.live_allocs, 0, "{name}: MirVm({opt:?}) leak: {audit:?}");
        assert_eq!(audit.live_bytes, 0, "{name}: MirVm({opt:?}) byte leak: {audit:?}");
        assert_eq!(audit.double_frees, 0, "{name}: MirVm({opt:?}) double-free: {audit:?}");
        assert_eq!(audit.use_after_frees, 0, "{name}: MirVm({opt:?}) UAF: {audit:?}");
    }

    let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jrep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jrep.exit_code, 0, "{name}: HostJit nonzero exit");
    assert_eq!(jrep.stdout, expected, "{name}: HostJit stdout mismatch");
    assert_eq!(jrep.live_allocs, 0, "{name}: HostJit leaked {} allocs", jrep.live_allocs);

    let arm_img =
        StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
            .unwrap_or_else(|e| panic!("{name}: Arm64 link failed: {e}"));
    let (arm_ret, arm_out) =
        Arm64VerifierVm::execute_with_stdout(&arm_img.code, arm_img.entry_offset, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Arm64 exec failed: {e}"));
    assert_eq!(arm_ret, 0, "{name}: Arm64 nonzero exit");
    assert_eq!(arm_out, expected, "{name}: Arm64 stdout mismatch");

    let tmp_dir: PathBuf = PathBuf::from("target").join(format!("r20_parity_{name}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let src_path = tmp_dir.join("main.rs");
    let exe_name = if cfg!(windows) { "rc.exe" } else { "rc" };
    let exe_path = tmp_dir.join(exe_name);
    fs::write(&src_path, rustc_src).unwrap();
    let rc = Command::new("rustc")
        .args(["-O", src_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .unwrap_or_else(|e| panic!("{name}: invoke rustc failed: {e}"));
    assert!(
        rc.status.success(),
        "{name}: rustc failed:\n{}",
        String::from_utf8_lossy(&rc.stderr)
    );
    let r_run = Command::new(&exe_path).output().unwrap();
    assert!(r_run.status.success(), "{name}: rustc binary exited nonzero");
    let rustc_out = String::from_utf8_lossy(&r_run.stdout).replace("\r\n", "\n");
    assert_eq!(rustc_out, expected, "{name}: rustc parity mismatch");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_r20_new1_shared_ref_string_methods_and_vec_zero_leak() {
    let src = r#"
struct Boxed {
    arr: [&String; 2],
    opt: Option<&String>,
}

fn main() {
    let s1 = String::from("  42 ");
    let s2 = String::from("hello_world");
    let arr: [&String; 2] = [&s1, &s2];
    let mut vr: Vec<&String> = vec![&s1];
    vr.push(&s2);
    let b = Boxed { arr: [&s1, &s2], opt: Some(&s2) };
    let n1 = arr[0].len();
    let n2 = arr[1].len();
    let n3 = vr[0].trim().parse::<i32>().unwrap_or(0);
    let n4 = if vr[1].starts_with("hello") { 1 } else { 0 };
    let n5 = b.arr[1].as_bytes()[0] as i32;
    let n6 = match b.opt {
        Some(s) => s.len(),
        None => 0,
    };
    let n7 = if arr[0].is_empty() { 1 } else { 0 };
    println!("{} {} {} {} {} {} {} {}", n1, n2, n3, n4, n5, n6, n7, vr.len());
}
"#;
    let rustc_src = src.replace(
        "struct Boxed {\n    arr: [&String; 2],\n    opt: Option<&String>,\n}",
        "struct Boxed<'a> {\n    arr: [&'a String; 2],\n    opt: Option<&'a String>,\n}",
    );
    verify_five_way_and_zero_leak(
        "new1_shared_str_methods",
        src,
        &rustc_src,
        "5 11 42 1 104 11 0 2\n",
    );
}

#[test]
fn test_r20_bug4_option_ref_str_and_hashmap_ref_index() {
    let src = r#"
use std::collections::HashMap;

struct Wrap {
    opt: Option<&String>,
}

fn opt_len(opt: Option<&String>) -> usize {
    match opt {
        Some(s) => s.len(),
        None => 0,
    }
}

fn main() {
    let s1 = String::from("alpha");
    let s2 = String::from("beta_two");
    let w = Wrap { opt: Some(&s1) };
    let l1 = opt_len(Some(&s2));
    let l2 = opt_len(None);
    let l3 = match w.opt {
        Some(s) => if s.is_empty() { 99 } else { s.len() },
        None => 0,
    };
    let v = vec![String::from("aa"), String::from("bbb")];
    let mut mv: HashMap<i32, &Vec<String>> = HashMap::new();
    mv.insert(1, &v);
    let mut ms: HashMap<i32, &String> = HashMap::new();
    ms.insert(10, &s1);
    ms.insert(20, &s2);
    println!("{} {} {} {} {} {}", l1, l2, l3, mv[&1].len(), mv[&1][1], ms[&20].len());
}
"#;
    let rustc_src = src.replace(
        "struct Wrap {\n    opt: Option<&String>,\n}\n\nfn opt_len(opt: Option<&String>)",
        "struct Wrap<'a> {\n    opt: Option<&'a String>,\n}\n\nfn opt_len(opt: Option<&String>)",
    );
    verify_five_way_and_zero_leak(
        "bug4_opt_str_and_hm_index",
        src,
        &rustc_src,
        "8 0 5 2 bbb 8\n",
    );
}

#[test]
fn test_r20_bug1_dynamic_index_assign_mut_host_no_clobber() {
    let src_realloc = r#"
fn main() {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut arr = [((1, &mut v1), 2)];
    let idx = 0;
    arr[idx] = ((1, &mut v2), 2);
    for _ in 0..10 {
        arr[0].0.1.push(String::from("x"));
    }
    println!("arr={} v2={} v1={}", arr[0].0.1.len(), v2.len(), v1.len());
}
"#;
    verify_five_way_and_zero_leak(
        "bug1_dyn_idx_realloc",
        src_realloc,
        src_realloc,
        "arr=11 v2=11 v1=1\n",
    );

    let src_no_realloc = r#"
fn main() {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut arr = [((1, &mut v1), 2)];
    let idx = 0;
    arr[idx] = ((1, &mut v2), 2);
    arr[0].0.1[0].push_str("!");
    println!("v1={} v2={}", v1[0], v2[0]);
}
"#;
    verify_five_way_and_zero_leak(
        "bug1_dyn_idx_no_realloc",
        src_no_realloc,
        src_no_realloc,
        "v1=a v2=b!\n",
    );
}

#[test]
fn test_r20_bug2_if_and_match_mut_container_realloc_writeback() {
    let src_if = r#"
fn run(flag: bool) {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut arr = if flag {
        [((1, &mut v1), 2)]
    } else {
        [((1, &mut v2), 2)]
    };
    for _ in 0..10 {
        arr[0].0.1.push(String::from("x"));
    }
    println!("{} {} {}", v1.len(), v1[10], v2.len());
}

fn main() {
    run(true);
}
"#;
    verify_five_way_and_zero_leak("bug2_if_arr_realloc", src_if, src_if, "11 x 1\n");

    let src_match = r#"
fn run(k: i32) {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut arr = match k {
        1 => [&mut v1],
        _ => [&mut v2],
    };
    for _ in 0..10 {
        arr[0].push(String::from("y"));
    }
    println!("{} {} {}", v1.len(), v1[10], v2.len());
}

fn main() {
    run(1);
}
"#;
    verify_five_way_and_zero_leak("bug2_match_arr_realloc", src_match, src_match, "11 y 1\n");
}

#[test]
fn test_r20_bug3_inline_noninline_byval_and_holder_mut_realloc() {
    let src_inline = r#"
fn push_in(a: &mut [&mut Vec<String>; 1]) {
    for _ in 0..10 {
        a[0].push(String::from("x"));
    }
}

fn main() {
    let mut v = vec![String::from("a")];
    let mut arr = [&mut v];
    push_in(&mut arr);
    println!("{} {}", v.len(), v[10]);
}
"#;
    verify_five_way_and_zero_leak("bug3_inline_arr", src_inline, src_inline, "11 x\n");

    let src_noninline = r#"
fn push_deep(d: i32, a: &mut [&mut Vec<String>; 1]) -> i32 {
    if d > 0 {
        return push_deep(d - 1, a);
    }
    for _ in 0..10 {
        a[0].push(String::from("x"));
    }
    a[0].len() as i32
}

fn main() {
    let mut v = vec![String::from("a")];
    let mut arr = [&mut v];
    let inside = push_deep(9, &mut arr);
    println!("{} {} {}", inside, v.len(), v[10]);
}
"#;
    verify_five_way_and_zero_leak("bug3_noninline_arr", src_noninline, src_noninline, "11 11 x\n");

    let src_byval = r#"
fn push_byval(mut a: [&mut Vec<String>; 1]) {
    for _ in 0..10 {
        a[0].push(String::from("x"));
    }
}

fn main() {
    let mut v = vec![String::from("a")];
    push_byval([&mut v]);
    println!("{} {}", v.len(), v[10]);
}
"#;
    verify_five_way_and_zero_leak("bug3_byval_arr", src_byval, src_byval, "11 x\n");

    let src_holder = r#"
struct H {
    v: &mut Vec<String>,
}

fn push_h(d: i32, h: &mut H) -> i32 {
    if d > 0 {
        return push_h(d - 1, h);
    }
    for _ in 0..10 {
        h.v.push(String::from("x"));
    }
    h.v.len() as i32
}

fn main() {
    let mut v = vec![String::from("a")];
    let mut h = H { v: &mut v };
    let inside = push_h(9, &mut h);
    println!("{} {} {}", inside, v.len(), v[10]);
}
"#;
    let rustc_holder = src_holder
        .replace("struct H {\n    v: &mut Vec<String>,\n}", "struct H<'a> {\n    v: &'a mut Vec<String>,\n}")
        .replace("fn push_h(d: i32, h: &mut H)", "fn push_h(d: i32, h: &mut H<'_>)");
    verify_five_way_and_zero_leak("bug3_noninline_holder", src_holder, &rustc_holder, "11 11 x\n");
}

#[test]
fn test_r20_new2_option_result_vec_mut_containers_and_scalar_ptr() {
    let src_local_opt = r#"
fn main() {
    let mut v = vec![String::from("a")];
    let opt: Option<&mut Vec<String>> = Some(&mut v);
    if let Some(vr) = opt {
        vr.push(String::from("two"));
        vr.push(String::from("three"));
        vr.push(String::from("four"));
        vr.push(String::from("five"));
    }
    println!("{} {}", v.len(), v[4]);
}
"#;
    verify_five_way_and_zero_leak("new2_local_opt_mut", src_local_opt, src_local_opt, "5 five\n");

    let src_param_opt = r#"
fn add_one(opt: Option<&mut Vec<String>>) {
    if let Some(vr) = opt {
        vr.push(String::from("two"));
        vr.push(String::from("three"));
        vr.push(String::from("four"));
        vr.push(String::from("five"));
    }
}

fn main() {
    let mut v = vec![String::from("a")];
    add_one(Some(&mut v));
    println!("{} {}", v.len(), v[4]);
}
"#;
    verify_five_way_and_zero_leak("new2_param_opt_mut", src_param_opt, src_param_opt, "5 five\n");

    let src_param_res = r#"
fn add_res(res: Result<&mut Vec<String>, i32>) {
    match res {
        Ok(vr) => {
            vr.push(String::from("two"));
            vr.push(String::from("three"));
            vr.push(String::from("four"));
            vr.push(String::from("five"));
        }
        Err(_) => {}
    }
}

fn main() {
    let mut v = vec![String::from("a")];
    add_res(Ok(&mut v));
    println!("{} {}", v.len(), v[4]);
}
"#;
    verify_five_way_and_zero_leak("new2_param_res_mut", src_param_res, src_param_res, "5 five\n");

    let src_vec_mut = r#"
fn main() {
    let mut v1 = vec![String::from("a")];
    let mut v2 = vec![String::from("b")];
    let mut vr: Vec<&mut Vec<String>> = vec![&mut v1];
    vr.push(&mut v2);
    for _ in 0..4 {
        vr[0].push(String::from("five"));
    }
    vr[1][0].push_str("!");
    println!("{} {} {}", v1.len(), v1[4], v2[0]);
}
"#;
    verify_five_way_and_zero_leak("new2_vec_mut_vec", src_vec_mut, src_vec_mut, "5 five b!\n");

    let src_mixed_scalar = r#"
struct Counter {
    n: &mut i32,
    tag: &String,
    own: String,
}

fn bump(d: i32, c: &mut Counter, extra: Option<&mut i32>) -> usize {
    if d > 0 {
        return bump(d - 1, c, extra);
    }
    *c.n = *c.n + 5;
    match extra {
        Some(p) => { *p = *p + 10; }
        None => {}
    }
    c.tag.len() + c.own.len()
}

fn main() {
    let mut x = 10;
    let mut y = 20;
    let t = String::from("ok");
    let mut c = Counter { n: &mut x, tag: &t, own: String::from("hi!") };
    let total = bump(9, &mut c, Some(&mut y));
    println!("{} {} {}", x, y, total);
}
"#;
    let rustc_mixed = src_mixed_scalar
        .replace(
            "struct Counter {\n    n: &mut i32,\n    tag: &String,\n    own: String,\n}",
            "struct Counter<'a> {\n    n: &'a mut i32,\n    tag: &'a String,\n    own: String,\n}",
        )
        .replace(
            "fn bump(d: i32, c: &mut Counter, extra: Option<&mut i32>)",
            "fn bump(d: i32, c: &mut Counter<'_>, extra: Option<&mut i32>)",
        );
    verify_five_way_and_zero_leak("new2_mixed_scalar_ptr", src_mixed_scalar, &rustc_mixed, "15 30 5\n");
}

#[test]
fn test_r20_sema_negative_guards_no_unsound_compile() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "hm_ref_vec_mut_e0596",
            "E0596",
            r#"
use std::collections::HashMap;
fn main() {
    let v = vec![String::from("a")];
    let mut m: HashMap<i32, &Vec<String>> = HashMap::new();
    m.insert(1, &v);
    m[&1].push(String::from("b"));
}
"#,
        ),
        (
            "opt_ref_str_mut_e0596",
            "E0596",
            r#"
fn f(opt: Option<&String>) {
    if let Some(s) = opt {
        s.push_str("!");
    }
}
fn main() {}
"#,
        ),
        (
            "vec_ref_str_mut_e0596",
            "E0596",
            r#"
fn main() {
    let s = String::from("a");
    let mut vr: Vec<&String> = vec![&s];
    vr[0].push_str("!");
}
"#,
        ),
        (
            "hm_ref_vec_move_e0507",
            "E0507",
            r#"
use std::collections::HashMap;
fn main() {
    let v = vec![String::from("a")];
    let mut m: HashMap<i32, &Vec<String>> = HashMap::new();
    m.insert(1, &v);
    let _moved = *m[&1];
}
"#,
        ),
        (
            "local_mut_return_escape_e0515",
            "E0515",
            r#"
fn bad() -> Option<&mut i32> {
    let mut x = 1;
    Some(&mut x)
}
fn main() {}
"#,
        ),
        (
            "local_mut_outlives_block_e0597",
            "E0597",
            r#"
fn main() {
    let mut x = 1;
    let mut r = &mut x;
    {
        let mut y = 2;
        r = &mut y;
    }
    let _ = *r;
}
"#,
        ),
        (
            "arr_ref_str_mut_e0596",
            "E0596",
            r#"
fn bad_arr(a: &mut [&String; 1]) {
    a[0].push_str("x");
}
fn main() {}
"#,
        ),
        (
            "hm_ref_str_mut_e0596",
            "E0596",
            r#"
use std::collections::HashMap;
fn bad_map(m: &mut HashMap<String, &String>, k: &String) {
    m[k].push_str("x");
}
fn main() {}
"#,
        ),
        (
            "direct_mut_return_escape_e0515",
            "E0515",
            r#"
fn dangle() -> &mut i32 {
    let mut x = 5;
    &mut x
}
fn main() {}
"#,
        ),
        (
            "struct_field_mut_outlives_if_e0597",
            "E0597",
            r#"
struct Wrap { r: &mut i32 }
fn main() {
    let mut a = 1;
    let mut w = Wrap { r: &mut a };
    if true {
        let mut inner = 2;
        w.r = &mut inner;
    }
    let _ = *w.r;
}
"#,
        ),
    ];

    for &(name, expected_code, src) in cases {
        let ast = PodParser::parse_module(src)
            .unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
        let rep = SemaAnalyzer::analyze(&ast);
        assert!(
            rep.diagnostics.iter().any(|d| d.code == expected_code),
            "{name}: expected {expected_code}, got {:?}",
            rep.diagnostics
        );
    }
}

fn verify_r21_with_cli(name: &str, rux_src: &str, rustc_src: &str, expected: &str) {
    verify_five_way_and_zero_leak(name, rux_src, rustc_src, expected);
    let tmp_dir: PathBuf = PathBuf::from("target").join(format!("r21_cli_{name}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let src_path = tmp_dir.join("main.rs");
    fs::write(&src_path, rux_src).unwrap();
    let cli = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args(["run", src_path.to_str().unwrap(), "--opt"])
        .output()
        .unwrap_or_else(|e| panic!("{name}: invoke rux run failed: {e}"));
    assert!(
        cli.status.success(),
        "{name}: rux run --opt failed:\nstderr: {}\nstdout: {}",
        String::from_utf8_lossy(&cli.stderr),
        String::from_utf8_lossy(&cli.stdout)
    );
    let cli_out = String::from_utf8_lossy(&cli.stdout).replace("\r\n", "\n");
    let cli_body = cli_out
        .rsplit_once("[Rux JIT")
        .map(|(head, _)| head)
        .unwrap_or(&cli_out);
    assert_eq!(cli_body, expected, "{name}: rux run --opt stdout mismatch");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_r21_bug1_deref_assign_local_inline_noninline_parity() {
    let src = r#"
fn set_inline(vr: &mut Vec<String>) {
    let nv = vec![String::from("in1"), String::from("in2")];
    *vr = nv;
}

fn set_noninline(vr: &mut Vec<String>, depth: i32) {
    if depth > 0 {
        set_noninline(vr, depth - 1);
        return;
    }
    let nv = vec![String::from("ni1"), String::from("ni2"), String::from("ni3")];
    *vr = nv;
}

fn main() {
    let mut a = vec![String::from("old_a")];
    let r = &mut a;
    let nv = vec![String::from("loc1"), String::from("loc2")];
    *r = nv;
    println!("{} {} {}", a.len(), a[0], a[1]);

    let mut b = vec![String::from("old_b")];
    set_inline(&mut b);
    println!("{} {} {}", b.len(), b[0], b[1]);

    let mut c = vec![String::from("old_c")];
    set_noninline(&mut c, 2);
    println!("{} {} {}", c.len(), c[0], c[2]);
}
"#;
    verify_r21_with_cli(
        "r21_bug1_deref_assign",
        src,
        src,
        "2 loc1 loc2\n2 in1 in2\n3 ni1 ni3\n",
    );
}

#[test]
fn test_r21_rev1_noninline_mut_sret_i32_vec_struct_parity() {
    let rux_src = r#"
struct Pair {
    tag: i32,
    items: Vec<String>,
}

fn pick_scalar(a: &mut i32, b: &mut i32, depth: i32) -> &mut i32 {
    if depth > 0 {
        return pick_scalar(b, a, depth - 1);
    }
    a
}

fn pick_vec(a: &mut Vec<String>, b: &mut Vec<String>, depth: i32) -> &mut Vec<String> {
    if depth > 0 {
        return pick_vec(b, a, depth - 1);
    }
    a
}

fn pick_struct(a: &mut Pair, b: &mut Pair, depth: i32) -> &mut Pair {
    if depth > 0 {
        return pick_struct(b, a, depth - 1);
    }
    a
}

fn main() {
    let mut s1 = 10;
    let mut s2 = 20;
    let rs = pick_scalar(&mut s1, &mut s2, 3);
    *rs = *rs + 7;
    println!("{} {}", s1, s2);

    let mut v1 = vec![String::from("v1")];
    let mut v2 = vec![String::from("v2")];
    let rv = pick_vec(&mut v1, &mut v2, 2);
    rv.push(String::from("pushed"));
    println!("{} {} {}", v1.len(), v1[1], v2.len());

    let mut p1 = Pair { tag: 1, items: vec![String::from("p1")] };
    let mut p2 = Pair { tag: 2, items: vec![String::from("p2")] };
    let rp = pick_struct(&mut p1, &mut p2, 1);
    rp.tag = 99;
    rp.items.push(String::from("extra"));
    println!("{} {} {} {}", p1.tag, p2.tag, p2.items.len(), p2.items[1]);
}
"#;
    let rustc_src = rux_src
        .replace(
            "fn pick_scalar(a: &mut i32, b: &mut i32, depth: i32) -> &mut i32",
            "fn pick_scalar<'a>(a: &'a mut i32, b: &'a mut i32, depth: i32) -> &'a mut i32",
        )
        .replace(
            "fn pick_vec(a: &mut Vec<String>, b: &mut Vec<String>, depth: i32) -> &mut Vec<String>",
            "fn pick_vec<'a>(a: &'a mut Vec<String>, b: &'a mut Vec<String>, depth: i32) -> &'a mut Vec<String>",
        )
        .replace(
            "fn pick_struct(a: &mut Pair, b: &mut Pair, depth: i32) -> &mut Pair",
            "fn pick_struct<'a>(a: &'a mut Pair, b: &'a mut Pair, depth: i32) -> &'a mut Pair",
        );
    verify_r21_with_cli(
        "r21_rev1_mut_sret",
        rux_src,
        &rustc_src,
        "10 27\n2 pushed 1\n1 99 2 extra\n",
    );
}

#[test]
fn test_r21_rev3_local_mut_rebind_and_bug2_hashmap_overwrite_parity() {
    let src = r#"
use std::collections::HashMap;

fn main() {
    let mut x = 11;
    let mut y = 22;
    let mut r = &mut x;
    *r = 55;
    r = &mut y;
    *r = 99;
    println!("{} {}", x, y);

    let mut va = vec![String::from("a0")];
    let mut vb = vec![String::from("b0")];
    let mut rv = &mut va;
    rv.push(String::from("a1"));
    rv = &mut vb;
    rv.push(String::from("b1"));
    println!("{} {} {} {}", va.len(), va[1], vb.len(), vb[1]);

    let k1 = String::from("shared_key_heap_str");
    let k2 = String::from("other_key_heap_str");
    let mv1 = vec![String::from("m1")];
    let mv2 = vec![String::from("m2"), String::from("m3")];
    let mut hm: HashMap<&String, &Vec<String>> = HashMap::new();
    hm.insert(&k1, &mv1);
    hm.insert(&k2, &mv1);
    hm.insert(&k1, &mv2);
    let got = hm[&k1];
    println!("{} {} {} {}", got.len(), got[1], k1, mv1.len());
}
"#;
    verify_r21_with_cli(
        "r21_rev3_and_bug2",
        src,
        src,
        "55 99\n2 a1 2 b1\n2 m3 shared_key_heap_str 1\n",
    );
}

#[test]
fn test_r21_reg1_flow_sensitive_mixed_mut_ref_tuple_parity() {
    let rux_src = r#"
fn branch_tuple(flag: bool) -> i32 {
    let mut v1 = vec![String::from("alpha")];
    let v2 = vec![String::from("beta_long")];
    let mut t = ((10, &mut v1), 20);
    if flag {
        t = ((30, &v2), 40);
        return (t.0.1[0].len() as i32) + t.0.0;
    }
    t.0.1[0].push_str("!");
    (t.0.1[0].len() as i32) + t.1 + (v1[0].len() as i32)
}

fn main() {
    println!("{} {}", branch_tuple(true), branch_tuple(false));
}
"#;
    let rustc_src = r#"
fn branch_tuple(flag: bool) -> i32 {
    let mut v1 = vec![String::from("alpha")];
    let v2 = vec![String::from("beta_long")];
    if flag {
        return (v2[0].len() as i32) + 30;
    }
    v1[0].push_str("!");
    (v1[0].len() as i32) + 20 + (v1[0].len() as i32)
}

fn main() {
    println!("{} {}", branch_tuple(true), branch_tuple(false));
}
"#;
    verify_r21_with_cli("r21_reg1_tuple", rux_src, rustc_src, "39 32\n");
}

#[test]
fn test_r21_rev4_adjacent_edges_e1_z6_rev4_9_rev4_12_and_task166_parity() {
    let rev4_src = r#"
fn get_idx() -> usize { 1 }

fn main() {
    // rev4_9: untyped Vec::new() backpatched through [&mut a] and v[0].push(...)
    let mut ua = Vec::new();
    let mut uv = [&mut ua];
    uv[0].push(String::from("z_elem"));
    println!("{} {}", ua.len(), ua[0]);

    // rev4_12: nested [[&mut a], [&mut b]]
    let mut ga = vec![String::from("ga0")];
    let mut gb = vec![String::from("gb0")];
    let mut grid = [[&mut ga], [&mut gb]];
    grid[get_idx()][0].push(String::from("gb1"));
    println!("{} {} {}", ga.len(), gb.len(), gb[1]);

    // e1.rs: let r = &mut v[idx]; r.push(20);
    let mut ea = vec![1];
    let mut eb = vec![2];
    let mut ec = vec![3];
    let mut ev = [&mut ea, &mut eb, &mut ec];
    let idx = get_idx();
    let er = &mut ev[idx];
    er.push(20);
    println!("{} {} {}", ea.len(), eb.len(), eb[1]);

    // z6.rs: let s = &mut v[idx][0]; s.push_str("1");
    let mut za = vec![String::from("sa")];
    let mut zb = vec![String::from("sb")];
    let mut zv: [&mut Vec<String>; 2] = [&mut za, &mut zb];
    let zs = &mut zv[idx][0];
    zs.push_str("_1");
    println!("{} {}", za[0], zb[0]);
}
"#;
    verify_r21_with_cli(
        "r21_rev4_all_4",
        rev4_src,
        rev4_src,
        "1 z_elem\n1 2 gb1\n1 2 20\nsa sb_1\n",
    );
}


#[path = "legacy_suites/e2e_v2_ref_elem_ext.rs"]
mod ext;
