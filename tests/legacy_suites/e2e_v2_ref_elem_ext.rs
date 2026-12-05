use super::*;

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
struct Uncloned { v: i32 }
fn main() {
    let s = Uncloned { v: 1 };
    let c = s.clone();
    println!("{}", c.v);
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
