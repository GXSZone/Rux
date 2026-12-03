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

#[test]
fn test_r21_reviewer_task166_exact_cases_and_sema_guards() {
    let task166_src = r#"
use std::collections::HashMap;

fn pick(x: &mut i32, y: &mut i32, flag: bool, depth: i32) -> &mut i32 {
    if depth > 0 {
        return pick(y, x, !flag, depth - 1);
    }
    if flag { x } else { y }
}

fn main() {
    // Case 1: local *r = nv
    let mut a = vec![String::from("old")];
    let r = &mut a;
    let nv = vec![String::from("new1"), String::from("new2")];
    *r = nv;
    println!("{} {}", a.len(), a[0]);

    // Case 2: non-inline -> &mut i32
    let mut x = 1;
    let mut y = 2;
    let rx = pick(&mut x, &mut y, true, 2);
    *rx = 42;
    println!("{} {}", x, y);

    // Case 3: local &mut variable rebind
    let mut p = 10;
    let mut q = 20;
    let mut rp = &mut p;
    rp = &mut q;
    *rp = 99;
    println!("{} {}", p, q);

    // Case 4: HashMap<&String, &Vec<String>> same-key overwrite
    let k = String::from("same_key_166");
    let v1 = vec![String::from("one")];
    let v2 = vec![String::from("two"), String::from("three")];
    let mut m: HashMap<&String, &Vec<String>> = HashMap::new();
    m.insert(&k, &v1);
    m.insert(&k, &v2);
    println!("{} {} {}", m[&k].len(), m[&k][0], v1[0]);
}
"#;
    let task166_rustc = task166_src.replace(
        "fn pick(x: &mut i32, y: &mut i32, flag: bool, depth: i32) -> &mut i32",
        "fn pick<'a>(x: &'a mut i32, y: &'a mut i32, flag: bool, depth: i32) -> &'a mut i32",
    );
    verify_r21_with_cli(
        "r21_task166_all4",
        task166_src,
        &task166_rustc,
        "2 new1\n42 2\n10 99\n2 two one\n",
    );

    let neg_cases = [
        (
            "task166_dup_mut_handle_e0499",
            "E0499",
            r#"
fn main() {
    let mut a = Vec::new();
    a.push(1);
    let r = &mut a;
    let mut vr: Vec<&mut Vec<i32>> = Vec::new();
    vr.push(r);
    vr.push(r);
}
"#,
        ),
        (
            "task166_local_mut_alias_escape_e0515",
            "E0515",
            r#"
fn bad() -> &mut i32 {
    let mut x = 1;
    let r = &mut x;
    r
}
fn main() {}
"#,
        ),
        (
            "task166_local_mut_alias_store_e0597",
            "E0597",
            r#"
fn main() {
    let mut x = 1;
    let mut r = &mut x;
    {
        let mut y = 2;
        let ry = &mut y;
        r = ry;
    }
    let _ = *r;
}
"#,
        ),
        (
            "r21_ret_chained_mut_alias_e0515",
            "E0515",
            r#"
fn bad() -> &mut i32 {
    let mut x = 1;
    let r1 = &mut x;
    let r2 = r1;
    r2
}
fn main() {}
"#,
        ),
        (
            "r21_inner_alias_vec_push_e0597",
            "E0597",
            r#"
fn main() {
    let mut vr: Vec<&mut i32> = Vec::new();
    if true {
        let mut y = 2;
        let r = &mut y;
        vr.push(r);
    }
    let _ = vr.len();
}
"#,
        ),
        (
            "r21_shared_ref_into_mut_vec_e0596",
            "E0596",
            r#"
fn main() {
    let s = String::from("x");
    let r = &s;
    let mut vr: Vec<&mut String> = Vec::new();
    vr.push(r);
}
"#,
        ),
        (
            "r21_shared_ref_into_owned_vec_e0507",
            "E0507",
            r#"
fn main() {
    let s = String::from("x");
    let r = &s;
    let mut vo: Vec<String> = Vec::new();
    vo.push(r);
}
"#,
        ),
        (
            "r21_17_param_arity_mismatch_e0401",
            "E0401",
            r#"
fn pick_17(
    a0: &mut i32, a1: i32, a2: i32, a3: i32,
    a4: i32, a5: i32, a6: i32, a7: i32,
    a8: i32, a9: i32, a10: i32, a11: i32,
    a12: i32, a13: i32, a14: i32, a15: i32,
    a16: i32
) -> &mut i32 {
    let _ = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15 + a16;
    a0
}
fn main() {
    let mut x = 1;
    let _r = pick_17(&mut x, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
"#,
        ),
    ];
    for &(name, code, src) in &neg_cases {
        let ast = PodParser::parse_module(src)
            .unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
        let rep = SemaAnalyzer::analyze(&ast);
        assert!(
            rep.diagnostics.iter().any(|d| d.code == code),
            "{name}: expected {code}, got {:?}",
            rep.diagnostics
        );
    }

    let pos_cases = [
        (
            "r21_param_passthrough_ok",
            r#"
struct Wrap { x: i32 }
fn pick(x: &mut i32) -> &mut i32 { let r = x; r }
fn pick_field(w: &mut Wrap) -> &mut i32 { let r = &mut w.x; r }
fn main() {}
"#,
        ),
        (
            "r21_bug4_ref_containers_and_post_block_ok",
            r#"
use std::collections::HashMap;
fn main() {
    let s = String::from("abc");
    let r = &s;
    let mut vs: Vec<&String> = Vec::new();
    vs.push(r);
    vs.push(r);
    let k = String::from("k");
    let rk = &k;
    let mut m: HashMap<&String, &String> = HashMap::new();
    m.insert(rk, r);
    let mut a = Vec::new();
    a.push(1);
    let ra = &mut a;
    {
        let mut vr1: Vec<&mut Vec<i32>> = Vec::new();
        vr1.push(ra);
    }
    let mut vr2: Vec<&mut Vec<i32>> = Vec::new();
    vr2.push(ra);
}
"#,
        ),
        (
            "r21_17_param_mut_sret_ok",
            r#"
fn pick_17(
    a0: &mut i32, a1: i32, a2: i32, a3: i32,
    a4: i32, a5: i32, a6: i32, a7: i32,
    a8: i32, a9: i32, a10: i32, a11: i32,
    a12: i32, a13: i32, a14: i32, a15: i32,
    a16: i32
) -> &mut i32 {
    *a0 = *a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15 + a16;
    a0
}
fn main() {
    let mut x = 5;
    let r = pick_17(&mut x, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    *r = *r + 1;
}
"#,
        ),
    ];
    for &(name, src) in &pos_cases {
        let ast = PodParser::parse_module(src)
            .unwrap_or_else(|e| panic!("{name}: parse failed: {e:?}"));
        let rep = SemaAnalyzer::analyze(&ast);
        assert!(rep.is_ok(), "{name}: unexpected errors: {:?}", rep.diagnostics);
    }
}

#[test]
fn test_r22_all_seven_fixes_five_way_pe_and_cli_rejection() {
    // 1. R21-NEW-1 & R21-NEW-4: [&str; N], Option<&str>, (&str, i32), Struct { s: &str } + PE build
    let str_src = r#"
struct HoldStr {
    s: &str,
    v: i32,
}

fn main() {
    let s_dyn = String::from("234567");
    {
        let arr: [&str; 2] = ["1", s_dyn.as_str()];
        println!("in={}", arr[1]);
    }
    let s2 = String::from("ZZZZZZ");
    println!("after={} {}", s_dyn, s2);

    let arr3: [&str; 3] = ["1", s_dyn.as_str(), "end"];
    println!("{} {} {}", arr3[0], arr3[1], arr3[2]);

    let opt: Option<&str> = Some(s_dyn.as_str());
    let tup: (&str, i32) = (s_dyn.as_str(), 7);
    let o = match opt { Some(x) => x, None => "n" };
    let hs = HoldStr { s: s_dyn.as_str(), v: 9 };
    println!("{} {} {} {} {}", o, tup.0, tup.1, hs.s, hs.v);
}
"#;
    let str_expected = "in=234567\nafter=234567 ZZZZZZ\n1 234567 end\n234567 234567 7 234567 9\n";
    let str_rustc = str_src
        .replace("struct HoldStr {", "struct HoldStr<'a> {")
        .replace("s: &str,", "s: &'a str,");
    verify_r21_with_cli("r22_new1_new4_str", str_src, &str_rustc, str_expected);

    let pe_dir = PathBuf::from("target").join("r22_pe_probe");
    let _ = fs::remove_dir_all(&pe_dir);
    fs::create_dir_all(&pe_dir).unwrap();
    let pe_src = pe_dir.join("uaf_arr_str.rs");
    let pe_exe = pe_dir.join(if cfg!(windows) { "uaf_arr_str.exe" } else { "uaf_arr_str" });
    fs::write(&pe_src, str_src).unwrap();
    let build_out = Command::new(env!("CARGO_BIN_EXE_rux"))
        .args([
            "build",
            pe_src.to_str().unwrap(),
            "--opt",
            "--out",
            pe_exe.to_str().unwrap(),
        ])
        .output()
        .expect("rux build uaf_arr_str");
    assert!(
        build_out.status.success(),
        "rux build failed:\n{}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let run_pe = Command::new(&pe_exe).output().expect("run built PE");
    assert!(run_pe.status.success(), "built PE exited non-zero");
    let pe_stdout = String::from_utf8_lossy(&run_pe.stdout).replace("\r\n", "\n");
    assert_eq!(pe_stdout, str_expected, "built PE stdout mismatch");
    let _ = fs::remove_dir_all(&pe_dir);

    // 2. R21-NEW-2: (*r).field = val, (*r).field += val, (*r)[i] = val (local + non-inline)
    let paren_rux = r#"
struct Pair {
    a: i32,
    b: i32,
}

struct Bag {
    a: i32,
    v: Vec<String>,
}

fn pick_pair(flag: bool, p1: &mut Pair, p2: &mut Pair) -> &mut Pair {
    if flag { p1 } else { p2 }
}

fn main() {
    let mut p = Pair { a: 1, b: 2 };
    {
        let r = &mut p;
        (*r).b = 9;
        println!("{} {}", (*r).a, (*r).b);
        (*r).b += 5;
    }
    println!("{} {}", p.a, p.b);

    let mut p1 = Pair { a: 100, b: 200 };
    let mut p2 = Pair { a: 3, b: 4 };
    let r2 = pick_pair(false, &mut p1, &mut p2);
    (*r2).a = 30;
    (*r2).b += 5;
    println!("{} {} {} {}", p1.a, p1.b, p2.a, p2.b);

    let mut arr = [1, 2];
    let ra = &mut arr;
    (*ra)[0] = 99;
    println!("{} {}", arr[0], arr[1]);

    let mut bag = Bag { a: 1, v: vec![String::from("x")] };
    let rb = &mut bag;
    (*rb).a = 42;
    (*rb).v.push(String::from("y"));
    println!("{} {} {}", bag.a, bag.v.len(), bag.v[1]);
}
"#;
    let paren_rustc = paren_rux.replace(
        "fn pick_pair(flag: bool, p1: &mut Pair, p2: &mut Pair) -> &mut Pair",
        "fn pick_pair<'a>(flag: bool, p1: &'a mut Pair, p2: &'a mut Pair) -> &'a mut Pair",
    );
    verify_r21_with_cli(
        "r22_new2_paren_deref",
        paren_rux,
        &paren_rustc,
        "1 9\n1 14\n100 200 30 9\n99 2\n42 2 y\n",
    );

    // 3. R21-NEW-3: nested untyped Vec::new() vr.push(&mut ua); vr[0].push(String)
    let untyped_src = r#"
fn main() {
    let mut ua = Vec::new();
    let mut vr = Vec::new();
    vr.push(&mut ua);
    vr[0].push(String::from("alpha"));
    vr[0].push(String::from("beta"));
    println!("{} {} {}", ua.len(), ua[0], ua[1]);

    let mut u2 = Vec::new();
    let mut v2a = Vec::new();
    let mut v2b = Vec::new();
    v2a.push(&mut u2);
    v2b.push(&mut v2a);
    v2b[0][0].push(String::from("gamma"));
    println!("{} {}", u2.len(), u2[0]);
}
"#;
    verify_r21_with_cli(
        "r22_new3_untyped_vec_vec",
        untyped_src,
        untyped_src,
        "2 alpha beta\n1 gamma\n",
    );

    // 4. R21-REV-2: Hold { p: &mut x, v: 42 } -> h.v and (42, &mut x) -> t.0 and outer store
    let scalar_rux = r#"
struct Hold {
    p: &mut i32,
    v: i32,
}

fn get_struct_scalar() -> i32 {
    let mut x = 1;
    let h = Hold { p: &mut x, v: 42 };
    h.v
}

fn get_tuple_scalar() -> i32 {
    let mut x = 1;
    let t = (42, &mut x);
    t.0
}

fn get_outer_store() -> i32 {
    let mut out = 0;
    {
        let mut x = 1;
        let h = Hold { p: &mut x, v: 42 };
        out = h.v;
    }
    out
}

fn main() {
    println!("{} {} {}", get_struct_scalar(), get_tuple_scalar(), get_outer_store());
}
"#;
    let scalar_rustc = scalar_rux.replace("struct Hold {", "struct Hold<'a> {").replace("p: &mut i32,", "p: &'a mut i32,");
    verify_r21_with_cli("r22_rev2_scalar_field", scalar_rux, &scalar_rustc, "42 42 42\n");

    // 5. R21-REV-1 & R21-NEW-5: CLI `rux check` & `rux run --opt` rejection (no silent MirVm fallback)
    let neg_cli_cases = [
        (
            "rev1_path_field_e0597",
            "E0597",
            r#"
fn main() {
    let mut a = vec![String::from("a")];
    let mut outer_r = &mut a;
    {
        let mut b = vec![String::from("b")];
        let mut h = (&mut outer_r, 1);
        *h.0 = &mut b;
    }
    outer_r.push(String::from("uaf"));
}
"#,
        ),
        (
            "rev1_field_assign_e0597",
            "E0597",
            r#"
struct Outer { p: &mut Vec<String> }
fn main() {
    let mut a = vec![String::from("a")];
    let mut outer = Outer { p: &mut a };
    {
        let mut b = vec![String::from("b")];
        let mut h = &mut outer;
        h.p = &mut b;
    }
    outer.p.push(String::from("uaf"));
}
"#,
        ),
        (
            "rev1_index_assign_e0597",
            "E0597",
            r#"
fn main() {
    let mut a = vec![String::from("a")];
    let mut outer = [&mut a];
    {
        let mut b = vec![String::from("b")];
        let mut h = &mut outer;
        h[0] = &mut b;
    }
    outer[0].push(String::from("uaf"));
}
"#,
        ),
        (
            "new5_clone_rejected_e0425",
            "E0425",
            r#"
fn main() {
    let s = String::from("hello");
    let c = s.clone();
    println!("{}", c);
}
"#,
        ),
        (
            "new5_self_missing_rejected_e0425",
            "E0425",
            r#"
fn main() {
    let x = Self::missing();
    println!("{}", x);
}
"#,
        ),
    ];

    let neg_dir = PathBuf::from("target").join("r22_neg_cli");
    let _ = fs::remove_dir_all(&neg_dir);
    fs::create_dir_all(&neg_dir).unwrap();
    for &(name, code, src) in &neg_cli_cases {
        let ast = PodParser::parse_module(src).unwrap();
        let rep = SemaAnalyzer::analyze(&ast);
        assert!(
            rep.diagnostics.iter().any(|d| d.code == code),
            "{name}: expected {code}, got {:?}",
            rep.diagnostics
        );
        let p = neg_dir.join(format!("{name}.rs"));
        fs::write(&p, src).unwrap();
        let chk = Command::new(env!("CARGO_BIN_EXE_rux"))
            .args(["check", p.to_str().unwrap(), "--no-cache"])
            .output()
            .expect("rux check");
        assert!(!chk.status.success(), "{name}: rux check unexpectedly succeeded");
        let run = Command::new(env!("CARGO_BIN_EXE_rux"))
            .args(["run", p.to_str().unwrap(), "--opt", "--no-cache"])
            .output()
            .expect("rux run");
        assert!(!run.status.success(), "{name}: rux run unexpectedly succeeded (MirVm fallback!)");
    }
    let _ = fs::remove_dir_all(&neg_dir);
}

#[test]
fn test_r23_new1_to_4_and_reviewer_challenges_five_way() {
    let cases = [
        (
            "r23_new1_ht0_mut_d",
            r#"
fn main() {
    let mut a = vec![String::from("a")];
    let mut d = vec![String::from("d")];
    let mut or = &mut a;
    {
        let mut ht = (&mut or, 1);
        *ht.0 = &mut d;
    }
    or.push(String::from("ok3"));
    println!("{} {}", a.len(), d[1]);
}
"#,
            "1 ok3\n",
        ),
        (
            "r23_new2_param_rebind_only",
            r#"
struct Outer { p: &mut i32 }
fn f(out: &mut Outer, src: &mut i32) {
    let mut h = &mut out.p;
    *h = src;
}
fn main() {
    let mut a = 1;
    let mut b = 2;
    let mut o = Outer { p: &mut a };
    f(&mut o, &mut b);
    *o.p = 88;
    println!("{} {}", a, b);
}
"#,
            "1 88\n",
        ),
        (
            "r23_new3_param_double_deref",
            r#"
struct Outer { p: &mut i32 }
fn f(out: &mut Outer) {
    let mut h = &mut out.p;
    **h = 88;
}
fn main() {
    let mut a = 1;
    let mut o = Outer { p: &mut a };
    f(&mut o);
    println!("{}", a);
}
"#,
            "88\n",
        ),
        (
            "r23_new3_local_struct_double_deref",
            r#"
struct Outer { p: &mut i32 }
fn main() {
    let mut a = 1;
    let mut b = 2;
    let mut o = Outer { p: &mut a };
    {
        let mut h = &mut o.p;
        *h = &mut b;
        **h = 88;
    }
    println!("{} {}", a, b);
}
"#,
            "1 88\n",
        ),
        (
            "r23_new3_local_double_deref_only_x",
            r#"
fn main() {
    let mut x = 10;
    let mut rx = &mut x;
    let rrx = &mut rx;
    **rrx = 55;
    println!("{}", x);
}
"#,
            "55\n",
        ),
        (
            "r23_new4_multi_push_first_idx",
            r#"
fn main() {
    let mut ua = Vec::new();
    let mut ub = Vec::new();
    let mut vr = Vec::new();
    vr.push(&mut ua);
    vr.push(&mut ub);
    vr[0].push(String::from("hi_first"));
    println!("{} {} {}", ua.len(), ub.len(), ua[0]);
}
"#,
            "1 0 hi_first\n",
        ),
        (
            "r23_rev_c2_let_op_deref_field",
            r#"
struct Outer { p: &mut i32 }
fn set_p(out: &mut Outer, src: &mut i32) {
    out.p = src;
    *out.p = 40;
}
fn main() {
    let mut a = 5;
    let mut d = 10;
    let mut e = 77;
    let mut o = Outer { p: &mut a };
    set_p(&mut o, &mut d);
    {
        let mut h = &mut o;
        h.p = &mut e;
    }
    let op = *o.p;
    println!("{} {}", op, d);
}
"#,
            "77 40\n",
        ),
        (
            "r23_rev_c3_tup_ref_rebind_outer",
            r#"
fn main() {
    let mut a = 1;
    let mut b = 22;
    let mut outer_r = &mut a;
    {
        let mut h = (&mut outer_r, 1);
        *h.0 = &mut b;
    }
    println!("{}", *outer_r);
    println!("{}", a);
}
"#,
            "22\n1\n",
        ),
    ];

    for (name, rux_src, expected) in cases {
        let rustc_src = if rux_src.contains("struct Outer { p: &mut i32 }") {
            rux_src
                .replace("struct Outer { p: &mut i32 }", "struct Outer<'a> { p: &'a mut i32 }")
                .replace("fn f(out: &mut Outer, src: &mut i32)", "fn f<'a>(out: &mut Outer<'a>, src: &'a mut i32)")
                .replace("fn f(out: &mut Outer)", "fn f<'a>(out: &mut Outer<'a>)")
                .replace("fn set_p(out: &mut Outer, src: &mut i32)", "fn set_p<'a>(out: &mut Outer<'a>, src: &'a mut i32)")
        } else {
            rux_src.to_string()
        };
        verify_five_way_and_zero_leak(name, rux_src, &rustc_src, expected);
    }
}
