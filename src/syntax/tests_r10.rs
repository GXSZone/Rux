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

#[test]
fn test_r12_1_enum_pattern_ref_and_ref_mut_masks() {
    use crate::core::SymbolId;

    let src = r#"
enum PairOpt {
    Pair(String, i32, String),
    Empty,
}

fn check(o: Option<String>, mut p: PairOpt) -> usize {
    let n = match o {
        Some(ref s) => s.len(),
        None => 0,
    };
    if let Some(ref mut s2) = Some(String::from("hi")) {
        s2.push_str("!");
    }
    while let PairOpt::Pair(ref mut a, _, ref b) = p {
        a.push_str(b.as_str());
        break;
    }
    n
}
"#;
    let table = PodParser::parse_module(src).expect("ref and ref mut patterns must parse");
    let mut match_ref_masks: Vec<Vec<u8>> = Vec::new();
    let mut match_mut_masks: Vec<Vec<u8>> = Vec::new();
    let mut arm_bindings: Vec<(u8, Vec<String>)> = Vec::new();

    for idx in 0..table.pod.footprint().0 {
        if let Some((ExprView::Match { arm_start, arm_count, .. }, _)) =
            table.pod.expr_node(ExprId(idx as u32))
        {
            let arms = table.pod.match_arms(arm_start, arm_count);
            let refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
            let muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
            match_ref_masks.push(refs.to_vec());
            match_mut_masks.push(muts.to_vec());
            for a in arms {
                if !a.is_wildcard && a.binding_count > 0 {
                    let names: Vec<String> = (0..a.binding_count as usize)
                        .map(|bi| {
                            if a.bindings[bi] == SymbolId::NONE {
                                "_".to_string()
                            } else {
                                table.symbols.resolve(a.bindings[bi]).to_string()
                            }
                        })
                        .collect();
                    arm_bindings.push((a.binding_count, names));
                }
            }
        }
    }

    assert_eq!(arm_bindings.len(), 3);
    assert_eq!(arm_bindings[0], (1, vec!["s".to_string()]));
    assert_eq!(arm_bindings[1], (1, vec!["s2".to_string()]));
    assert_eq!(
        arm_bindings[2],
        (3, vec!["a".to_string(), "_".to_string(), "b".to_string()])
    );
    assert_eq!(match_ref_masks, vec![vec![1, 0], vec![1, 0], vec![0b101, 0]]);
    assert_eq!(match_mut_masks, vec![vec![0, 0], vec![1, 0], vec![0b001, 0]]);
}

#[test]
fn test_r14_shadow_match_preserves_scalar_hint_and_records_fn_ret_borrow() {
    use crate::core::pod_ast::StmtView;
    use crate::core::{BorrowKind, StmtId, TypeId};

    let src = r#"
enum BoxE {
    Pair(i32, i32),
    Empty,
}

fn get_ref_res(r: &Result<String, &str>) -> &Result<String, &str> {
    r
}

fn demo() -> i32 {
    let s = String::from("hello");
    let r = match Some(42) {
        Some(s) => s + 1,
        None => 0,
    };
    let b = BoxE::Pair(10, 20);
    let r2 = match b {
        BoxE::Pair(a, b) => a + b,
        BoxE::Empty => 0,
    };
    let s2 = String::from("world");
    let r3 = if let Some(s2) = Some(5) {
        s2 + 2
    } else {
        0
    };
    r + r2 + r3 + (s.len() as i32) + (s2.len() as i32)
}
"#;
    let table = PodParser::parse_module(src).expect("shadowing match & ret borrow fn must parse");
    let get_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "get_ref_res")
        .expect("get_ref_res fn");
    assert_eq!(table.ret_borrow(get_idx), Some(BorrowKind::Shared));

    let demo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "demo")
        .expect("demo fn");
    for off in 0..demo_fn.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            table.pod.stmt_node(StmtId(demo_fn.stmt_start + off))
        {
            let vname = table.symbols.resolve(name);
            if matches!(vname, "r" | "r2" | "r3") {
                assert_eq!(
                    ty,
                    TypeId::I32,
                    "Expected shadowed match/if-let binding `{}` to have TypeId::I32, got {:?}",
                    vname,
                    ty
                );
            }
        }
    }
}

#[test]
fn test_r15_bug4_untyped_array_lit_unifies_placeholder_and_mono_enums() {
    use crate::core::pod_ast::{ExprView, StmtView};
    use crate::core::{StmtId, TypeKind};

    let src = r#"
fn demo(s: &str) -> i32 {
    let refs = [Ok(25), Err(s)];
    let rev = [Err(s), Ok(25)];
    let opts = [Some(s), None];
    let rev_opts = [None, Some(s)];
    let bad = [Ok(25), Ok("mismatch")];
    0
}
"#;
    let table = PodParser::parse_module(src).expect("untyped mixed enum arrays must parse");
    let demo = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "demo")
        .expect("demo fn");

    let mut checked = 0usize;
    for off in 0..demo.stmt_len {
        if let Some((StmtView::Let { name, ty, init, .. }, _)) =
            table.pod.stmt_node(StmtId(demo.stmt_start + off))
        {
            let vname = table.symbols.resolve(name);
            if matches!(vname, "refs" | "rev" | "opts" | "rev_opts") {
                let expected_enum = if vname == "refs" || vname == "rev" {
                    "__Result_i32_Str"
                } else {
                    "__Option_Str"
                };
                match ty.classify() {
                    TypeKind::Array(elem_ty, 2) => {
                        let TypeKind::Enum(eidx) = elem_ty.classify() else {
                            panic!("expected enum array element for `{}`", vname);
                        };
                        assert_eq!(table.symbols.resolve(table.enums[eidx].name), expected_enum);
                    }
                    other => panic!("expected Array(_, 2) for `{}`, got {:?}", vname, other),
                }
                if let Some((ExprView::ArrayLit { list_start, list_len }, _)) =
                    table.pod.expr_node(init)
                {
                    for &eid in table.pod.expr_list(list_start, list_len) {
                        if let Some((ExprView::EnumInit { enum_name, .. }, _)) =
                            table.pod.expr_node(eid)
                        {
                            assert_eq!(table.symbols.resolve(enum_name), expected_enum);
                        }
                    }
                }
                checked += 1;
            } else if vname == "bad" {
                if let Some((ExprView::ArrayLit { list_start, list_len }, _)) =
                    table.pod.expr_node(init)
                {
                    let elems = table.pod.expr_list(list_start, list_len);
                    let e0 = match table.pod.expr_node(elems[0]).map(|(v, _)| v) {
                        Some(ExprView::EnumInit { enum_name, .. }) => {
                            table.symbols.resolve(enum_name)
                        }
                        _ => "",
                    };
                    let e1 = match table.pod.expr_node(elems[1]).map(|(v, _)| v) {
                        Some(ExprView::EnumInit { enum_name, .. }) => {
                            table.symbols.resolve(enum_name)
                        }
                        _ => "",
                    };
                    assert_ne!(e0, e1, "conflicting Ok(i32) vs Ok(&str) must not unify");
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 5);
}


#[test]
fn test_r16_untyped_vec_new_push_refines_elem_and_let_type() {
    use crate::core::pod_ast::{ExprView, StmtView};
    use crate::core::{StmtId, TypeId, TypeKind};

    let src = r#"
fn main() {
    let mut v1 = Vec::new();
    let mut v2 = Vec::new();
    v1.push(String::from("a"));
    v2.push(String::from("b"));
    let r = if true { &v1 } else { &v2 };
    r[0].push_str("!");
    (if true { &v1 } else { &v2 })[0].push_str("!");
}
"#;
    let table = PodParser::parse_module(src).expect("untyped vec push refinement must parse");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");
    let mut push_str_calls = 0usize;
    for off in 0..main_fn.stmt_len {
        let Some((st, _)) = table.pod.stmt_node(StmtId(main_fn.stmt_start + off)) else {
            continue;
        };
        if let StmtView::Let { name, ty, .. } = st {
            if matches!(table.symbols.resolve(name), "v1" | "v2" | "r") {
                assert_eq!(ty.classify(), TypeKind::Vec(TypeId::STRING));
            }
        } else if let StmtView::Expr(eid) = st {
            if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(eid) {
                let cname = table.symbols.resolve(callee);
                assert_ne!(cname, "Self::push_str");
                if cname == "String::push_str" {
                    push_str_calls += 1;
                }
            }
        }
    }
    assert_eq!(push_str_calls, 2);
}

#[test]
fn test_r18_tuple_borrow_mangle_isolation_and_struct_field_borrows() {
    use crate::core::pod_ast::StmtView;
    use crate::core::{BorrowKind, StmtId};

    let src = r#"
struct Holder { p: (i32, &Vec<String>) }
fn take_shared(t: ((i32, &Vec<String>), i32)) -> i32 { t.1 }
fn take_mut(mut t: ((i32, &mut Vec<String>), i32)) -> i32 { t.1 }
fn make_tup(r: &Result<String, &str>) -> ((i32, &Result<String, &str>), i32) { ((1, r), 2) }
fn move_tup(s: &String) -> i32 {
    let t1 = ((1, s), 2);
    let t2 = t1;
    t2.1
}
"#;
    let table = PodParser::parse_module(src).expect("R18 tuple borrow syntax must parse");
    let mut has_shared_tup = false;
    let mut has_mut_tup = false;
    for (sidx, sd) in table.structs.iter().enumerate() {
        let name = table.symbols.resolve(sd.name);
        if name == "__Tuple2_i32_Ref_Vec_String" {
            has_shared_tup = true;
            assert_eq!(table.struct_field_borrow(sidx, 0), None);
            assert_eq!(table.struct_field_borrow(sidx, 1), Some(BorrowKind::Shared));
        } else if name == "__Tuple2_i32_MutRef_Vec_String" {
            has_mut_tup = true;
            assert_eq!(table.struct_field_borrow(sidx, 0), None);
            assert_eq!(table.struct_field_borrow(sidx, 1), Some(BorrowKind::Mutable));
            assert!(!sd.is_copy);
        }
    }
    assert!(has_shared_tup, "expected __Tuple2_i32_Ref_Vec_String");
    assert!(has_mut_tup, "expected __Tuple2_i32_MutRef_Vec_String");

    let move_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "move_tup")
        .unwrap();
    let has_move = (0..move_fn.stmt_len).any(|i| {
        matches!(
            table.pod.stmt_node(StmtId(move_fn.stmt_start + i)),
            Some((StmtView::Move { .. }, _))
        )
    });
    assert!(has_move, "expected StmtView::Move for `let t2 = t1`");
}

#[test]
fn test_r19_bug2_container_and_enum_element_borrow_preservation() {
    use crate::core::BorrowKind;
    let src = r#"
use std::collections::HashMap;
fn mutate_arr(mut arr: [&Vec<String>; 1]) {}
fn ok_arr(mut arr: [&mut Vec<String>; 1]) {}
fn take_opt(opt: Option<&Result<String, &str>>) {}
fn take_res(res: Result<&Vec<String>, i32>) {}
fn mutate_vr(mut vr: Vec<&Vec<String>>) {}
fn take_map(m: HashMap<String, &Vec<String>>) {}
"#;
    let t = PodParser::parse_module(src).expect("R18-BUG2 containers must parse");
    let find_param = |name: &str| {
        t.functions
            .iter()
            .find(|f| t.symbols.resolve(f.name) == name)
            .unwrap()
            .params[0]
            .1
    };
    match find_param("mutate_arr").classify() {
        TypeKind::Array(elem, 1) => {
            assert!(elem.is_explicit_ref());
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Shared));
            assert_eq!(elem.strip_ref().classify(), TypeKind::Vec(TypeId::STRING));
        }
        other => panic!("expected [&Vec<String>; 1], got {other:?}"),
    }
    match find_param("ok_arr").classify() {
        TypeKind::Array(elem, 1) => {
            assert!(elem.is_explicit_ref());
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Mutable));
        }
        other => panic!("expected [&mut Vec<String>; 1], got {other:?}"),
    }
    match find_param("take_opt").classify() {
        TypeKind::Enum(eidx) => {
            let some_ty = t.enums[eidx]
                .variants
                .iter()
                .find(|v| t.symbols.resolve(v.name) == "Some")
                .unwrap()
                .payload_types[0];
            assert!(some_ty.is_explicit_ref());
            assert_eq!(some_ty.borrow_kind(), Some(BorrowKind::Shared));
        }
        other => panic!("expected Option<&Result>, got {other:?}"),
    }
    match find_param("take_res").classify() {
        TypeKind::Enum(eidx) => {
            let ok_ty = t.enums[eidx]
                .variants
                .iter()
                .find(|v| t.symbols.resolve(v.name) == "Ok")
                .unwrap()
                .payload_types[0];
            assert!(ok_ty.is_explicit_ref());
            assert_eq!(ok_ty.borrow_kind(), Some(BorrowKind::Shared));
            assert_eq!(ok_ty.strip_ref().classify(), TypeKind::Vec(TypeId::STRING));
        }
        other => panic!("expected Result<&Vec, i32>, got {other:?}"),
    }
    match find_param("mutate_vr").classify() {
        TypeKind::Vec(elem) => {
            assert!(elem.is_explicit_ref());
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Shared));
        }
        other => panic!("expected Vec<&Vec<String>>, got {other:?}"),
    }
    match find_param("take_map").classify() {
        TypeKind::Map(k, v) => {
            assert_eq!(k, TypeId::STRING);
            assert!(v.is_explicit_ref());
            assert_eq!(v.borrow_kind(), Some(BorrowKind::Shared));
        }
        other => panic!("expected HashMap<String, &Vec<String>>, got {other:?}"),
    }
}

#[test]
fn test_r20_mut_vs_shared_slots_deref_lvalue_and_readonly_side_effect_parse() {
    use crate::core::pod_ast::{ExprView, StmtView};
    use crate::core::{BorrowKind, StmtId};

    let src = r#"
use std::collections::HashMap;
struct Holder {
    r: &mut i32,
    s: &String,
}
fn parse_ops(arr: &mut [&mut i32; 2], h: &mut Holder, m: &HashMap<String, &String>, k: &String) {
    *arr[0] = 42;
    *h.r = 99;
    let a = m[k];
    let _b = a.len();
}
"#;
    let t = PodParser::parse_module(src).expect("R20 syntax must parse");
    let h_idx = t
        .structs
        .iter()
        .position(|s| t.symbols.resolve(s.name) == "Holder")
        .expect("Holder struct");
    let h_def = &t.structs[h_idx];
    assert_eq!(t.struct_field_borrow(h_idx, 0), Some(BorrowKind::Mutable));
    assert_eq!(h_def.fields[0].slot_index, 0);
    assert_eq!(t.struct_field_borrow(h_idx, 1), Some(BorrowKind::Shared));
    assert_eq!(h_def.fields[1].slot_index, 2);
    assert_eq!(h_def.total_slots, 6);
    assert!(!h_def.is_copy);

    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "parse_ops")
        .expect("parse_ops");
    let mut path_deref_assigns = 0usize;
    for off in 0..f.stmt_len {
        if let Some((StmtView::PathFieldAssign { target_expr, .. }, _)) =
            t.pod.stmt_node(StmtId(f.stmt_start + off))
        {
            if matches!(t.pod.expr_node(target_expr).map(|(v, _)| v), Some(ExprView::Deref(_))) {
                path_deref_assigns += 1;
            }
        }
    }
    assert_eq!(path_deref_assigns, 2, "expected PathFieldAssign(Deref) for *arr[0] and *h.r");
}

#[test]
fn test_r22_new2_paren_deref_lvalue_and_invalid_assign_error() {
    use crate::core::pod_ast::StmtView;
    use crate::core::StmtId;

    let ok_src = r#"
struct Pair { a: i32, b: i32 }
fn main() {
    let mut p = Pair { a: 1, b: 2 };
    let r = &mut p;
    (*r).b = 9;
    (*r).b += 5;
    let mut arr = [1, 2];
    let ra = &mut arr;
    (*ra)[0] = 99;
    (*r) = Pair { a: 7, b: 8 };
}
"#;
    let t = PodParser::parse_module(ok_src).expect("paren deref lvalues must parse");
    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "main")
        .unwrap();
    let mut path_assigns = 0usize;
    let mut deref_assigns = 0usize;
    for off in 0..f.stmt_len {
        match t.pod.stmt_node(StmtId(f.stmt_start + off)).map(|(s, _)| s) {
            Some(StmtView::PathFieldAssign { .. }) => path_assigns += 1,
            Some(StmtView::DerefAssign { .. }) => deref_assigns += 1,
            _ => {}
        }
    }
    assert_eq!(path_assigns, 3, "expected 3 PathFieldAssign statements");
    assert_eq!(deref_assigns, 1, "expected 1 DerefAssign for (*r) = ...");

    let bad_src = r#"
fn main() {
    let a = 1;
    let b = 2;
    (a + b) = 3;
}
"#;
    let err = PodParser::parse_module(bad_src).expect_err("invalid lvalue assign must error");
    assert!(
        err.iter().any(|e| e.message.contains("assignment")),
        "expected assignment diagnostic, got {err:?}"
    );
}

#[test]
fn test_r22_new3_nested_untyped_vec_push_backpatch() {
    use crate::core::pod_ast::StmtView;
    use crate::core::{BorrowKind, StmtId, TypeId, TypeKind};

    let src = r#"
fn main() {
    let mut ua = Vec::new();
    let mut vr = Vec::new();
    vr.push(&mut ua);
    vr[0].push(String::from("alpha"));
    vr[0].push(String::from("beta"));

    let mut u2 = Vec::new();
    let mut v2a = Vec::new();
    let mut v2b = Vec::new();
    v2a.push(&mut u2);
    v2b.push(&mut v2a);
    v2b[0][0].push(String::from("gamma"));
}
"#;
    let t = PodParser::parse_module(src).expect("nested untyped vec must parse");
    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "main")
        .unwrap();
    let mut let_tys = std::collections::HashMap::new();
    for off in 0..f.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            t.pod.stmt_node(StmtId(f.stmt_start + off))
        {
            let_tys.insert(t.symbols.resolve(name).to_string(), ty);
        }
    }
    assert_eq!(let_tys.get("ua").copied(), Some(TypeId::vec_of(TypeId::STRING)));
    match let_tys.get("vr").map(|ty| ty.classify()) {
        Some(TypeKind::Vec(elem)) => {
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Mutable));
            assert_eq!(elem.strip_ref(), TypeId::vec_of(TypeId::STRING));
        }
        other => panic!("expected vr: Vec<&mut Vec<String>>, got {other:?}"),
    }
    assert_eq!(let_tys.get("u2").copied(), Some(TypeId::vec_of(TypeId::STRING)));
    match let_tys.get("v2a").map(|ty| ty.classify()) {
        Some(TypeKind::Vec(elem)) => {
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Mutable));
            assert_eq!(elem.strip_ref(), TypeId::vec_of(TypeId::STRING));
        }
        other => panic!("expected v2a: Vec<&mut Vec<String>>, got {other:?}"),
    }
}

#[test]
fn test_r22_new5_builtin_method_prefix_not_self() {
    use crate::core::pod_ast::{ExprView, StmtView};
    use crate::core::StmtId;

    let src = r#"
fn main() {
    let s = String::from("hello");
    let _c1 = s.clone();
    let v = vec![String::from("world")];
    let _c2 = v[0].clone();
    let _c3 = v.clone();
}
"#;
    let t = PodParser::parse_module(src).expect("parse");
    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "main")
        .unwrap();
    let mut callees = Vec::new();
    for off in 0..f.stmt_len {
        if let Some((StmtView::Let { init, .. }, _)) = t.pod.stmt_node(StmtId(f.stmt_start + off)) {
            if let Some((ExprView::Call { callee, .. }, _)) = t.pod.expr_node(init) {
                callees.push(t.symbols.resolve(callee).to_string());
            }
        }
    }
    assert!(callees.contains(&"String::clone".to_string()), "got {callees:?}");
    assert!(callees.contains(&"Vec::clone".to_string()), "got {callees:?}");
    assert!(!callees.iter().any(|c| c.starts_with("Self::")), "got {callees:?}");
}

#[test]
fn test_r23_new4_multi_push_links_first_idx() {
    use crate::core::pod_ast::StmtView;
    use crate::core::{BorrowKind, StmtId};

    let src = r#"
fn main() {
    let mut ua = Vec::new();
    let mut ub = Vec::new();
    let mut vr = Vec::new();
    vr.push(&mut ua);
    vr.push(&mut ub);
    vr[0].push(String::from("hi_first"));
    println!("{} {} {}", ua.len(), ub.len(), ua[0]);
}
"#;
    let t = PodParser::parse_module(src).expect("multi-push untyped vec must parse");
    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "main")
        .unwrap();
    let mut let_tys = std::collections::HashMap::new();
    for off in 0..f.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            t.pod.stmt_node(StmtId(f.stmt_start + off))
        {
            let_tys.insert(t.symbols.resolve(name).to_string(), ty);
        }
    }
    assert_eq!(let_tys.get("ua").copied(), Some(TypeId::vec_of(TypeId::STRING)));
    assert_eq!(let_tys.get("ub").copied(), Some(TypeId::vec_of(TypeId::STRING)));
    match let_tys.get("vr").map(|ty| ty.classify()) {
        Some(TypeKind::Vec(elem)) => {
            assert_eq!(elem.borrow_kind(), Some(BorrowKind::Mutable));
            assert_eq!(elem.strip_ref(), TypeId::vec_of(TypeId::STRING));
        }
        other => panic!("expected vr: Vec<&mut Vec<String>>, got {other:?}"),
    }
}

#[test]
fn test_m2b_unsigned_ops_casts_literals_and_assert_fail() {
    use crate::core::BinaryOp;
    let src = r#"
fn calc(a: u32, b: u8, s: i32) -> u32 {
    let x = 0xFFFF_FFFFu32;
    let d = x / a;
    let r = x % a;
    let sh = x >> 1;
    let ssh = s >> (a as u32);
    let lt = (b as u16) < 300u16;
    assert!(lt);
    assert_eq!(d, r);
    return sh + (ssh as u32);
}
"#;
    let t = PodParser::parse_module(src).expect("M2-B unsigned/cast/assert must parse");
    let f = t
        .functions
        .iter()
        .find(|f| t.symbols.resolve(f.name) == "calc")
        .unwrap();
    assert_eq!(f.params[0].1, TypeId::U32);
    assert_eq!(f.params[1].1, TypeId::U8);
    assert_eq!(f.return_ty, TypeId::U32);

    let mut ops = Vec::new();
    let mut cast_tys = Vec::new();
    let mut saw_assert_fail = false;
    for off in 0..f.stmt_len {
        let Some((stmt, _)) = t.pod.stmt_node(StmtId(f.stmt_start + off)) else {
            continue;
        };
        match stmt {
            StmtView::Let { init, .. } | StmtView::Return(init) => {
                if let Some((ExprView::Binary { op, .. }, _)) = t.pod.expr_node(init) {
                    ops.push(op);
                }
                if let Some((ExprView::Cast { ty, .. }, _)) = t.pod.expr_node(init) {
                    cast_tys.push(ty);
                }
            }
            StmtView::IfStmt { then_start, .. } => {
                if let Some((StmtView::Expr(eid), _)) = t.pod.stmt_node(StmtId(then_start)) {
                    if let Some((ExprView::Call { callee, .. }, _)) = t.pod.expr_node(eid) {
                        if t.symbols.resolve(callee) == "__rux_assert_fail" {
                            saw_assert_fail = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    assert!(ops.contains(&BinaryOp::UDiv), "ops={ops:?}");
    assert!(ops.contains(&BinaryOp::URem), "ops={ops:?}");
    assert!(ops.contains(&BinaryOp::UShr), "ops={ops:?}");
    assert!(ops.contains(&BinaryOp::Shr), "ops={ops:?}");
    assert!(ops.contains(&BinaryOp::ULt), "ops={ops:?}");
    assert!(cast_tys.contains(&TypeId::U32), "cast_tys={cast_tys:?}");
    assert!(saw_assert_fail, "assert! must lower to __rux_assert_fail");
}