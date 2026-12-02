use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, StmtId, TypeId, TypeKind};
use crate::syntax::PodParser;

#[test]
fn test_r10_generic_fn_str_and_14arg_sret() {
    let src = r#"
fn pick_gen<T>(cond: bool, a: T, b: T) -> T {
    if cond { a } else { b }
}

fn deep_14_str(
    p0: i32, p1: i32, p2: i32, p3: i32, p4: i32, p5: i32, p6: i32,
    mid: &str,
    p8: i32, p9: i32, p10: i32, p11: i32, p12: i32, p13: i32,
) -> &str {
    let _ = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p8 + p9 + p10 + p11 + p12 + p13;
    mid
}

fn main() {
    let s = String::from("01234567");
    let c1 = pick_gen(true, &s[1..6], "other");
    let res = deep_14_str(0, 1, 2, 3, 4, 5, 6, pick_gen(true, &s[2..6], "alt"), 8, 9, 10, 11, 12, 13);
    println!("c1={} res={}", c1, res);
}
"#;
    let table = PodParser::parse_module(src).expect("R10 generic &str calls must parse cleanly");
    let raw_pick = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "pick_gen")
        .expect("Original generic template function must stay in table.functions");
    assert!(raw_pick.is_generic);

    let mono_fns: Vec<_> = table
        .functions
        .iter()
        .filter(|f| table.symbols.resolve(f.name).starts_with("pick_gen__mono"))
        .collect();
    assert_eq!(mono_fns.len(), 1, "Expected single deduplicated mono copy of pick_gen");
    let mono = mono_fns[0];
    assert!(!mono.is_generic);
    assert_eq!(mono.params.len(), 3);
    assert_eq!(mono.params[0].1, TypeId::BOOL);
    assert_eq!(mono.params[1].1, TypeId::STR);
    assert_eq!(mono.params[2].1, TypeId::STR);
    assert_eq!(mono.return_ty, TypeId::STR);

    let mono_name = table.symbols.resolve(mono.name);
    let mut mono_call_count = 0usize;
    let mut raw_call_count = 0usize;
    let mut idx = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(idx)) {
        if let ExprView::Call { callee, .. } = view {
            let cname = table.symbols.resolve(callee);
            if cname == mono_name {
                mono_call_count += 1;
            } else if cname == "pick_gen" {
                raw_call_count += 1;
            }
        }
        idx += 1;
    }
    assert_eq!(mono_call_count, 2);
    assert_eq!(raw_call_count, 0);
}

#[test]
fn test_r10_generic_multi_type_params_and_containers() {
    let src = r#"
fn pair_pick<T, U>(cond: bool, first: T, second: U) -> U {
    let _ = cond;
    let _ = first;
    second
}

fn unwrap_vec_head<T>(v: Vec<T>, fallback: T) -> T {
    if v.len() > 0 { v[0] } else { fallback }
}

fn unwrap_opt<T>(o: Option<T>, fallback: T) -> T {
    match o {
        Some(v) => v,
        None => fallback,
    }
}

fn swap_pair<T, U>(p: (T, U)) -> (U, T) {
    (p.1, p.0)
}

fn main() {
    let big: i64 = 99;
    let x = pair_pick(true, "hi", big);
    let mut vs: Vec<&str> = Vec::new();
    vs.push("alpha");
    let head = unwrap_vec_head(vs, "none");
    let opt: Option<&str> = Some("beta");
    let ov = unwrap_opt(opt, "fallback");
    let tup = (7, "gamma");
    let sw = swap_pair(tup);
    println!("x={} h={} o={} s={}", x, head, ov, sw.0);
}
"#;
    let table = PodParser::parse_module(src).expect("Multi-param generic patterns must parse");

    let pair_mono = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("pair_pick__mono"))
        .expect("pair_pick mono function");
    assert_eq!(pair_mono.params[0].1, TypeId::BOOL);
    assert_eq!(pair_mono.params[1].1, TypeId::STR);
    assert_eq!(pair_mono.params[2].1, TypeId::I64);
    assert_eq!(pair_mono.return_ty, TypeId::I64);

    let vec_mono = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("unwrap_vec_head__mono"))
        .expect("unwrap_vec_head mono function");
    assert_eq!(vec_mono.params[0].1, TypeId::vec_of(TypeId::STR));
    assert_eq!(vec_mono.return_ty, TypeId::STR);

    let opt_mono = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("unwrap_opt__mono"))
        .expect("unwrap_opt mono function");
    assert!(matches!(opt_mono.params[0].1.classify(), TypeKind::Enum(_)));
    assert_eq!(opt_mono.return_ty, TypeId::STR);

    let swap_mono = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("swap_pair__mono"))
        .expect("swap_pair mono function");
    let TypeKind::Struct(ret_sidx) = swap_mono.return_ty.classify() else {
        panic!("Expected swapped tuple struct return");
    };
    let ret_sd = &table.structs[ret_sidx];
    assert_eq!(ret_sd.fields[0].ty, TypeId::STR);
    assert_eq!(ret_sd.fields[1].ty, TypeId::I32);
}

#[test]
fn test_r10_generic_turbofish_forward_call_and_recursion() {
    let src = r#"
fn main() {
    let s = String::from("abcdef");
    let r1 = walk_down(2, &s[1..4]);
    let r2 = id::<&str>("lit");
    println!("{} {}", r1, r2);
}

fn id<T>(x: T) -> T {
    x
}

fn walk_down<T>(n: i32, x: T) -> T {
    if n <= 0 {
        x
    } else {
        walk_down(n - 1, x)
    }
}
"#;
    let table = PodParser::parse_module(src).expect("Forward & recursive generics must parse");
    let walk_monos: Vec<_> = table
        .functions
        .iter()
        .filter(|f| table.symbols.resolve(f.name).starts_with("walk_down__mono"))
        .collect();
    assert_eq!(walk_monos.len(), 1);
    assert_eq!(walk_monos[0].params[1].1, TypeId::STR);
    assert_eq!(walk_monos[0].return_ty, TypeId::STR);

    let id_monos: Vec<_> = table
        .functions
        .iter()
        .filter(|f| table.symbols.resolve(f.name).starts_with("id__mono"))
        .collect();
    assert_eq!(id_monos.len(), 1);
    assert_eq!(id_monos[0].params[0].1, TypeId::STR);
    assert_eq!(id_monos[0].return_ty, TypeId::STR);

    let walk_name = table.symbols.resolve(walk_monos[0].name);
    let mut rec_calls = 0usize;
    let mut raw_rec_calls = 0usize;
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut stmt_stack: Vec<StmtId> = (0..walk_monos[0].stmt_len)
        .map(|off| StmtId(walk_monos[0].stmt_start + off))
        .collect();
    while let Some(sid) = stmt_stack.pop() {
        if let Some((st, _)) = table.pod.stmt_node(sid) {
            match st {
                StmtView::Expr(e) | StmtView::Return(e) | StmtView::Let { init: e, .. } => {
                    expr_stack.push(e);
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    expr_stack.push(cond);
                    for i in 0..(then_len + else_len) as u32 {
                        stmt_stack.push(StmtId(then_start + i));
                    }
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    expr_stack.push(cond);
                    for i in 0..body_len as u32 {
                        stmt_stack.push(StmtId(body_start + i));
                    }
                }
                _ => {}
            }
        }
    }
    while let Some(cur) = expr_stack.pop() {
        if let Some((view, _)) = table.pod.expr_node(cur) {
            match view {
                ExprView::Call { callee, .. } => {
                    let cname = table.symbols.resolve(callee);
                    if cname == walk_name {
                        rec_calls += 1;
                    } else if cname == "walk_down" {
                        raw_rec_calls += 1;
                    }
                }
                ExprView::If {
                    cond,
                    then_expr,
                    else_expr,
                    has_else,
                } => {
                    expr_stack.push(cond);
                    expr_stack.push(then_expr);
                    if has_else {
                        expr_stack.push(else_expr);
                    }
                }
                ExprView::Block { tail, .. } => {
                    if tail != ExprId::NONE {
                        expr_stack.push(tail);
                    }
                }
                _ => {}
            }
        }
    }
    assert_eq!(rec_calls, 1, "Recursive call inside mono body must target itself");
    assert_eq!(raw_rec_calls, 0, "Raw un-monomorphized recursive call must not remain");
}

#[test]
fn test_r10_generic_methods_mod_and_box_str() {
    let src = r#"
mod inner {
    pub fn wrap<T>(x: T) -> T { x }
}

struct Box<T> {
    val: T,
}

impl<T> Box<T> {
    fn get(&self) -> T {
        self.val
    }

    fn map_u<U>(&self, u: U) -> U {
        u
    }
}

struct Holder {
    tag: i32,
}

impl Holder {
    fn pick<T>(&self, a: T, b: T) -> T {
        let _ = self.tag;
        let _ = b;
        a
    }
}

fn main() {
    let s = String::from("hello_world");
    let b = Box { val: &s[1..5] };
    let g = b.get();
    let mu = b.map_u("ok");
    let h = Holder { tag: 1 };
    let hp = h.pick(&s[0..2], "z");
    let iw = inner::wrap("hello");
    println!("{} {} {} {}", g, mu, hp, iw);
}
"#;
    let table = PodParser::parse_module(src).expect("Generic methods, mod, and Box<&str> must parse");
    let box_struct = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name).starts_with("Box__"))
        .expect("Expected monomorphized Box struct");
    assert_eq!(box_struct.fields[0].ty, TypeId::STR);

    let map_u_mono = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).contains("::map_u__mono"))
        .expect("Expected monomorphized Box::map_u");
    assert_eq!(map_u_mono.params[1].1, TypeId::STR);
    assert_eq!(map_u_mono.return_ty, TypeId::STR);

    let holder_pick = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("Holder::pick__mono"))
        .expect("Expected monomorphized Holder::pick");
    assert_eq!(holder_pick.params[1].1, TypeId::STR);
    assert_eq!(holder_pick.return_ty, TypeId::STR);

    let inner_wrap = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name).starts_with("inner::wrap__mono"))
        .expect("Expected monomorphized inner::wrap");
    assert_eq!(inner_wrap.params[0].1, TypeId::STR);
    assert_eq!(inner_wrap.return_ty, TypeId::STR);
}

#[test]
fn test_r10_typed_fixed_arrays_parse_and_preserve_element_types() {
    use crate::core::pod_ast::StmtView;
    use crate::core::{StmtId, TypeKind};

    let src = r#"
fn echo_arr(a: [&str; 2], b: &[&[u8]; 2]) -> [&str; 2] {
    let _ = b[0].len();
    a
}

fn demo() -> usize {
    let s = String::from("012345");
    let mut arr: [&str; 3] = ["lit", &s[1..4], "tail"];
    arr[0] = &s[0..2];
    let bytes_arr: [&[u8]; 2] = [b"ab", b"cd"];
    let owned_arr: [String; 2] = [String::from("x"), String::from("y")];
    let ints: [i32; 4] = [1, 2, 3, 4];
    let res = echo_arr(["p", "q"], &bytes_arr);
    let mut acc: usize = 0;
    for item in arr {
        acc += item.len();
    }
    let _ = owned_arr.len();
    let _ = ints.len();
    acc + res.len()
}
"#;
    let table = PodParser::parse_module(src).expect("Typed fixed arrays must parse cleanly");
    let echo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "echo_arr")
        .expect("echo_arr");
    assert_eq!(echo_fn.params[0].1, TypeId::array_of(TypeId::STR, 2));
    assert_eq!(echo_fn.params[1].1, TypeId::array_of(TypeId::BYTES, 2));
    assert_eq!(echo_fn.return_ty, TypeId::array_of(TypeId::STR, 2));

    let demo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "demo")
        .expect("demo");
    let mut saw_str_arr = false;
    let mut saw_bytes_arr = false;
    let mut saw_string_arr = false;
    let mut saw_i32_arr = false;
    for off in 0..demo_fn.stmt_len {
        if let Some((StmtView::Let { ty, .. }, _)) =
            table.pod.stmt_node(StmtId(demo_fn.stmt_start + off))
        {
            match ty.classify() {
                TypeKind::Array(TypeId::STR, 3) => saw_str_arr = true,
                TypeKind::Array(TypeId::BYTES, 2) => saw_bytes_arr = true,
                TypeKind::Array(TypeId::STRING, 2) => saw_string_arr = true,
                TypeKind::ArrayI32(4) => saw_i32_arr = true,
                _ => {}
            }
        }
    }
    assert!(saw_str_arr, "Expected [&str; 3] TypeKind::Array(STR, 3)");
    assert!(saw_bytes_arr, "Expected [&[u8]; 2] TypeKind::Array(BYTES, 2)");
    assert!(saw_string_arr, "Expected [String; 2] TypeKind::Array(STRING, 2)");
    assert!(saw_i32_arr, "Expected [i32; 4] TypeKind::ArrayI32(4) fast path");
}

#[test]
fn test_r10_1_vec_pop_hm_remove_concrete_option_monomorphization() {
    let src = r#"
use std::collections::HashMap;

fn take_opt_str(o: Option<&str>, fallback: &str) -> &str {
    match o {
        Some(v) => v,
        None => fallback,
    }
}

fn take_opt_string(o: Option<String>, fallback: String) -> String {
    match o {
        Some(v) => v,
        None => fallback,
    }
}

fn opt_is_present<T>(o: Option<T>) -> bool {
    o.is_some()
}

fn main() {
    let mut vs: Vec<&str> = Vec::new();
    vs.push("alpha");
    let p1 = vs.pop();
    let _ = take_opt_str(p1, "miss");
    let _ = opt_is_present(p1);

    let mut vown: Vec<String> = Vec::new();
    vown.push(String::from("beta"));
    let p2 = vown.pop();
    let _ = take_opt_string(p2, String::from("miss"));

    let mut hm: HashMap<&str, &str> = HashMap::new();
    hm.insert("k", "val");
    let r1 = hm.remove("k");
    let _ = opt_is_present(r1);
}
"#;
    let table = PodParser::parse_module(src).expect("Vec::pop & HashMap::remove Option<T> must parse");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main");

    let mut saw_p1_opt_str = false;
    let mut saw_p2_opt_string = false;
    let mut saw_r1_opt_str = false;
    for off in 0..main_fn.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            table.pod.stmt_node(StmtId(main_fn.stmt_start + off))
        {
            let vname = table.symbols.resolve(name);
            if let TypeKind::Enum(eidx) = ty.classify() {
                let ename = table.symbols.resolve(table.enums[eidx].name);
                if vname == "p1" && ename == "__Option_Str" {
                    saw_p1_opt_str = true;
                } else if vname == "p2" && ename == "__Option_String" {
                    saw_p2_opt_string = true;
                } else if vname == "r1" && ename == "__Option_Str" {
                    saw_r1_opt_str = true;
                }
            }
        }
    }
    assert!(saw_p1_opt_str, "p1 = vs.pop() must have concrete __Option_Str type");
    assert!(saw_p2_opt_string, "p2 = vown.pop() must have concrete __Option_String type");
    assert!(saw_r1_opt_str, "r1 = hm.remove() must have concrete __Option_Str type");

    let mut mono_names: Vec<&str> = table
        .functions
        .iter()
        .map(|f| table.symbols.resolve(f.name))
        .filter(|n| n.starts_with("opt_is_present__mono"))
        .collect();
    mono_names.sort();
    assert_eq!(mono_names, vec!["opt_is_present__mono___str"]);
}

#[test]
fn test_r10_2_generic_return_array_opt_vec_tuple_propagation() {
    let src = r#"
fn make_arr<T>(a: T, b: T, c: T) -> [T; 3] {
    [a, b, c]
}

fn first_of_3<T: Copy>(arr: [T; 3]) -> T {
    arr[0]
}

fn make_opt<T>(x: T) -> Option<T> {
    Some(x)
}

fn opt_unwrap_or<T>(o: Option<T>, fallback: T) -> T {
    match o {
        Some(v) => v,
        None => fallback,
    }
}

fn make_vec<T>(x: T) -> Vec<T> {
    let mut v: Vec<T> = Vec::new();
    v.push(x);
    v
}

fn vec_head<T>(v: Vec<T>, fallback: T) -> T {
    if v.len() > 0 { v[0] } else { fallback }
}

fn make_pair<T, U>(a: T, b: U) -> (T, U) {
    (a, b)
}

fn swap_pair<T, U>(p: (T, U)) -> (U, T) {
    (p.1, p.0)
}

fn main() {
    let s = String::from("0123456789");
    let arr = make_arr("lit", &s[1..4], &s[5..8]);
    let f1 = first_of_3(arr);
    let f2 = first_of_3(make_arr("lit", &s[1..4], &s[5..8]));
    let o1 = opt_unwrap_or(make_opt(&s[1..4]), "miss");
    let v1 = vec_head(make_vec(&s[5..8]), "miss");
    let p1 = swap_pair(make_pair(42, &s[1..4]));
    println!("{} {} {} {} {}", f1, f2, o1, v1, p1.0);
}
"#;
    let table = PodParser::parse_module(src).expect("Generic return chains must parse");
    let names: Vec<&str> = table
        .functions
        .iter()
        .map(|f| table.symbols.resolve(f.name))
        .collect();
    assert!(
        names.iter().any(|n| n.starts_with("make_arr__mono___str")),
        "make_arr returning [T; 3] must be captured and monomorphized: {:?}",
        names
    );
    assert!(
        names.iter().any(|n| *n == "first_of_3__mono___str"),
        "first_of_3 must monomorphize to &str, not i32: {:?}",
        names
    );
    assert!(
        !names.iter().any(|n| *n == "first_of_3__mono__i32"),
        "first_of_3 must not degenerate to i32: {:?}",
        names
    );
    assert!(names.iter().any(|n| *n == "opt_unwrap_or__mono___str"));
    assert!(names.iter().any(|n| *n == "vec_head__mono___str"));
    assert!(
        names.iter().any(|n| *n == "swap_pair__mono__i32___str"),
        "swap_pair must monomorphize to (i32, &str): {:?}",
        names
    );
}

#[test]
fn test_r10_3_static_lifetime_ref_str_and_nested_containers() {
    let src = r#"
struct Inner {
    opt: Option<&'static str>,
    code: i32,
}

struct Outer {
    inner: Inner,
    arr: [&'static str; 2],
    list: Vec<&'static str>,
}

fn id<T>(x: T) -> T {
    x
}

fn echo_static(s: &'static str) -> &'static str {
    s
}

fn main() {
    let s1: &'static str = "hello";
    let s2: &'a str = "world";
    let g = id::<&'static str>(s1);
    let o = Outer {
        inner: Inner { opt: Some(g), code: 7 },
        arr: ["a", "b"],
        list: Vec::new(),
    };
    let _ = echo_static(s2);
    let _ = o.inner.code;
}
"#;
    let table = PodParser::parse_module(src).expect("&'static str and &'a str must parse cleanly");
    let inner_sd = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "Inner")
        .expect("Inner struct");
    assert_eq!(inner_sd.fields.len(), 2);
    let TypeKind::Enum(opt_eidx) = inner_sd.fields[0].ty.classify() else {
        panic!("Inner.opt must be an Enum type");
    };
    let opt_edef = &table.enums[opt_eidx];
    assert_eq!(table.symbols.resolve(opt_edef.name), "__Option_Str");
    assert_eq!(opt_edef.total_slots, 5);
    assert_eq!(inner_sd.fields[1].slot_index, 5);
    assert_eq!(inner_sd.total_slots, 6);

    let outer_sd = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "Outer")
        .expect("Outer struct");
    assert_eq!(outer_sd.fields[1].ty, TypeId::array_of(TypeId::STR, 2));
    assert_eq!(outer_sd.fields[2].ty, TypeId::vec_of(TypeId::STR));

    let echo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "echo_static")
        .expect("echo_static");
    assert_eq!(echo_fn.params[0].1, TypeId::STR);
    assert_eq!(echo_fn.return_ty, TypeId::STR);
    assert!(
        table
            .functions
            .iter()
            .any(|f| table.symbols.resolve(f.name) == "id__mono___str"),
        "id::<&'static str> must canonicalize to id__mono___str"
    );
}

