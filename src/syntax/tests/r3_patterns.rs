use super::collect_stmt_calls_and_vars;
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, StmtId, TypeId};
use crate::syntax::PodParser;

#[test]
fn test_syntax_r6_wildcard_slots_8bindings_block_arms_match_ret_and_indexed_field_assign() {
    use crate::core::SymbolId;

    let src = r#"
struct DropProbe { id: i32, buf: Vec<i32> }
impl Drop for DropProbe { fn drop(&mut self) {} }
struct Item { id: i32, vals: Vec<i32> }
struct Store { items: Vec<Item> }

enum Pair { P(i32, i32) }
enum Holder { Pair(DropProbe, String), Empty }
enum Multi {
    Triple(DropProbe, String, Vec<i32>),
    Oct(i32, i32, i32, i32, i32, String, Vec<i32>, DropProbe),
    Empty,
}

fn make_probe(id: i32) -> DropProbe {
    let mut v: Vec<i32> = Vec::new();
    v.push(id);
    DropProbe { id: id, buf: v }
}

fn make_res(ok: bool) -> Result<String, String> {
    if ok {
        return Ok(String::from("ok_val"));
    }
    Err(String::from("err_val"))
}

fn main() -> i32 {
    let p_i = Pair::P(11, 22);
    let y_val = match p_i {
        Pair::P(_, y) => y,
    };

    let h = Holder::Pair(make_probe(1), String::from("hello"));
    let h_len = match h {
        Holder::Pair(_, s) => s.len() as i32,
        Holder::Empty => 0,
    };

    let mut v3: Vec<i32> = Vec::new();
    v3.push(10);
    v3.push(20);
    let m1 = Multi::Triple(make_probe(2), String::from("tri"), v3);
    let m1_val = match m1 {
        Multi::Triple(_, s, v) => {
            let total = (s.len() as i32) + (v.len() as i32) + v[1];
            total * 2
        }
        Multi::Oct(a, b, c, d, e, s8, v8, p8) => {
            let head = a + b + c + d + e;
            head + (s8.len() as i32) + (v8.len() as i32) + p8.id
        }
        Multi::Empty => 0,
    };

    let m2 = Multi::Triple(make_probe(3), String::from("iflet"), Vec::new());
    let mut if_acc = 0;
    if let Multi::Triple(ip, is, iv) = m2 {
        if_acc = ip.id + (is.len() as i32) + (iv.len() as i32);
    }

    let r = make_res(true);
    let ret_s = match r {
        Ok(v) => v,
        Err(e) => e,
    };
    let ret_s_len = ret_s.len() as i32;

    let blk_s = match y_val > 0 {
        true => {
            let inner = String::from("blk");
            inner
        }
        false => String::from("no"),
    };
    let blk_s_len = blk_s.len() as i32;

    let mut items: Vec<Item> = Vec::new();
    items.push(Item { id: 1, vals: Vec::new() });
    items[0].id = 42;
    items[0].id += 8;
    items[0].vals.push(99);

    let mut store = Store { items: Vec::new() };
    store.items.push(Item { id: 5, vals: Vec::new() });
    store.items[0].id = 42;
    store.items[0].id *= 2;
    let keep_v = store.items[0].id;

    return y_val + h_len + m1_val + if_acc + ret_s_len + blk_s_len + items[0].id + keep_v;
}
"#;
    let table = PodParser::parse_module(src).expect("R6 syntax features must parse cleanly");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");

    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        main_fn.stmt_start as usize,
        main_fn.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );
    assert!(
        !callees.iter().any(|c| c.starts_with("Self::") || c.starts_with("DropProbe::len")),
        "Found unresolved/misbound method call: {:?}",
        callees
    );
    assert!(
        callees.iter().filter(|c| c.as_str() == "String::len").count() >= 5,
        "Expected >= 5 String::len calls (wildcard Pair, Triple, Oct, match-ret, block-ret): {:?}",
        callees
    );
    assert!(
        callees.iter().filter(|c| c.as_str() == "Vec::len").count() >= 3,
        "Expected >= 3 Vec::len calls (Triple, Oct, if-let Triple): {:?}",
        callees
    );

    // Verify PathFieldAssign for items[0].id = 42, items[0].id += 8, store.items[0].id = 42, store.items[0].id *= 2
    // and ensure trailing `return` is preserved (no silent truncation).
    let mut path_assigns = 0usize;
    let mut saw_return = false;
    for off in 0..main_fn.stmt_len {
        if let Some((stmt, _)) = table.pod.stmt_node(StmtId(main_fn.stmt_start + off)) {
            match stmt {
                StmtView::PathFieldAssign { .. } => path_assigns += 1,
                StmtView::Return(_) => saw_return = true,
                StmtView::Let { name, .. } => {
                    assert!(
                        !table.symbols.resolve(name).starts_with("__m_scrut_"),
                        "Must not lower block-arm match via multi-extract __m_scrut_"
                    );
                }
                _ => {}
            }
        }
    }
    assert_eq!(path_assigns, 4, "Expected 4 indexed PathFieldAssign statements in main");
    assert!(saw_return, "Body after items[0].id = 42 must not be truncated");

    // Verify MatchArm wildcard placeholder SymbolId::NONE, 8-binding arm, and native ExprView::Block.
    let mut saw_wildcard_slot0 = false;
    let mut saw_oct_8_bindings = false;
    let mut saw_block_expr = false;
    let mut ei = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(ei)) {
        match view {
            ExprView::Block { .. } => saw_block_expr = true,
            ExprView::Match { arm_start, arm_count, .. } => {
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    let vname = table.symbols.resolve(arm.variant_name);
                    if vname == "P" && arm.binding_count == 2 {
                        assert_eq!(arm.bindings[0], SymbolId::NONE);
                        assert_ne!(arm.bindings[1], SymbolId::NONE);
                        saw_wildcard_slot0 = true;
                    }
                    if vname == "Oct" && arm.binding_count == 8 {
                        for k in 0..8 {
                            assert_ne!(arm.bindings[k], SymbolId::NONE);
                        }
                        saw_oct_8_bindings = true;
                    }
                }
            }
            _ => {}
        }
        ei += 1;
    }
    assert!(saw_wildcard_slot0, "Expected SymbolId::NONE placeholder at slot 0 for Pair::P(_, y)");
    assert!(saw_oct_8_bindings, "Expected 8 bound slots on Multi::Oct(...)");
    assert!(saw_block_expr, "Expected native ExprView::Block for block-arm match");
}

#[test]
fn test_syntax_r6_chained_method_and_index_subslice_parse_and_types() {
    let src = r#"
fn make_str() -> String {
    String::from("abcdef")
}
fn main() -> i32 {
    let s = String::from("  hello_rux  ");
    let lit = "  world  ";
    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("alpha"));
    let mut vlit: Vec<&str> = Vec::new();
    vlit.push("omega");

    let sub_trim = &s.trim()[1..5];
    let sub_trim_open_end = &s.trim()[2..];
    let sub_trim_incl = &s.trim()[1..=4];
    let sub_lit_trim = &lit.trim()[..=3];
    let sub_vec = &vs[0][1..3];
    let sub_vlit = &vlit[0][1..4];
    let sub_direct = &lit[..4];
    let sub_call = &make_str()[..4];
    let sub_call_open = &make_str()[2..];

    let n_inline = (&s.trim()[1..5]).len();
    let n_var = sub_trim.len();
    let f_str = format!("[{}][{}]", s.trim(), &s.trim()[1..5]);
    println!("{}", &s.trim()[1..5]);
    println!("{}", f_str);

    return n_inline + n_var + (sub_vec.len() as i32) + (sub_vlit.len() as i32)
        + (sub_direct.len() as i32) + (sub_call.len() as i32)
        + (sub_call_open.len() as i32) + (sub_trim_open_end.len() as i32)
        + (sub_trim_incl.len() as i32) + (sub_lit_trim.len() as i32);
}
"#;
    let table = PodParser::parse_module(src)
        .expect("Chained method/index subslices must parse without errors");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");

    let expected_subslice_lets = [
        "sub_trim",
        "sub_trim_open_end",
        "sub_trim_incl",
        "sub_lit_trim",
        "sub_vec",
        "sub_vlit",
        "sub_direct",
        "sub_call",
        "sub_call_open",
    ];
    let mut seen_lets = Vec::new();
    let mut saw_print_subslice = false;
    let mut saw_slice_len_of_subslice = false;
    let mut saw_push_str_subslice = false;

    for off in 0..main_fn.stmt_len {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(main_fn.stmt_start + off)) else {
            continue;
        };
        match stmt {
            StmtView::Let { name, ty, init, .. } => {
                let vname = table.symbols.resolve(name);
                if expected_subslice_lets.contains(&vname) {
                    assert!(
                        matches!(ty, TypeId::BYTES | TypeId::STR),
                        "Expected slice type (BYTES/STR) for `{}`, got {:?}",
                        vname,
                        ty
                    );
                    let node = table.pod.expr_node(init).map(|(v, _)| v);
                    assert!(
                        matches!(node, Some(ExprView::SubSlice { .. })),
                        "Expected direct ExprView::SubSlice for `{}` (no outer Borrow), got {:?}",
                        vname,
                        node
                    );
                    seen_lets.push(vname.to_string());
                } else if vname == "n_inline" {
                    assert_eq!(ty, TypeId::I32);
                    if let Some((ExprView::SliceLen(inner), _)) = table.pod.expr_node(init) {
                        if matches!(table.pod.expr_node(inner), Some((ExprView::SubSlice { .. }, _))) {
                            saw_slice_len_of_subslice = true;
                        }
                    }
                }
            }
            StmtView::Print { value, .. } => {
                if matches!(table.pod.expr_node(value), Some((ExprView::SubSlice { .. }, _))) {
                    saw_print_subslice = true;
                }
            }
            StmtView::Expr(e) => {
                if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                    table.pod.expr_node(e)
                {
                    if table.symbols.resolve(callee) == "String::push_str" && arg_count >= 2 {
                        let arg1 = table.pod.expr_list(list_start, arg_count)[1];
                        if matches!(table.pod.expr_node(arg1), Some((ExprView::SubSlice { .. }, _)))
                        {
                            saw_push_str_subslice = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for exp in expected_subslice_lets {
        assert!(
            seen_lets.iter().any(|s| s == exp),
            "Missing verified SubSlice let binding `{}` in {:?}",
            exp,
            seen_lets
        );
    }
    assert!(saw_slice_len_of_subslice, "Expected SliceLen(SubSlice) for (&s.trim()[1..5]).len()");
    assert!(saw_print_subslice, "Expected StmtView::Print of SubSlice for println!(&s.trim()[1..5])");
    assert!(saw_push_str_subslice, "Expected String::push_str of SubSlice in format!");
}

#[test]
fn test_syntax_r7_single_pass_if_let_while_let_let_mut_and_nested_elem_borrow() {
    let src = r#"
struct Probe { id: i32 }
impl Drop for Probe { fn drop(&mut self) {} }
struct Leaf { vals: Vec<i32> }
struct Mid { sub: Vec<Leaf> }
struct Root { items: Vec<Mid> }

fn make_str() -> String {
    String::from("temp")
}

fn make_res(flag: i32) -> Result<String, Probe> {
    if flag > 0 { Ok(String::from("ok")) } else { Err(Probe { id: flag }) }
}

fn demo(opt: Option<String>, mut v: Vec<Probe>, mut r: Root, mut i: i32, j: i32) -> i32 {
    let mut acc = 0;
    if let Some(s) = opt {
        acc += s.len() as i32;
    } else if let Ok(v2) = make_res(1) {
        acc += v2.len() as i32;
    } else {
        make_str();
    }

    if let None = make_res(0) {
        acc += 1;
    }

    while let Some(p) = v.pop() {
        let guard = Probe { id: p.id };
        if guard.id < 0 {
            continue;
        }
        if guard.id > 10 {
            break;
        }
        acc += guard.id;
    }

    while let Some(x) = vec![1, 2].pop() {
        acc += x;
        break;
    }

    let p1 = Probe { id: 1 };
    let mut mv1 = p1;
    let p2 = Probe { id: 2 };
    let mut mv2 = move p2;
    let p3 = Probe { id: 3 };
    let imm3 = p3;
    acc += mv1.id + mv2.id + imm3.id;

    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("abcd"));
    let sub_slice = &vs[0][1..3];
    let elem_ref = &mut r.items[i].sub[j].vals;
    elem_ref.push(sub_slice.len() as i32);
    acc
}
"#;
    let table = PodParser::parse_module(src).expect("R7 syntax constructs must parse cleanly");
    let demo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "demo")
        .expect("demo fn");

    let mut saw_mv1_let_mut = false;
    let mut saw_mv2_let_mut = false;
    let mut saw_imm3_move = false;
    let mut saw_elem_ref_nested = false;
    let mut saw_sub_slice = false;
    let mut wlet_cont_count = 0usize;
    let mut saw_while_pending_vec_let = false;
    let mut saw_else_single_stmt_block = false;
    let mut saw_else_if_let_match = false;

    let mut si = 0u32;
    while let Some((stmt, _)) = table.pod.stmt_node(StmtId(si)) {
        match stmt {
            StmtView::Let { name, mutable, init, .. } => {
                let nm = table.symbols.resolve(name);
                assert!(!nm.starts_with("__iflet_scrut_"), "Obsolete two-pass __iflet_scrut emitted");
                assert!(!nm.starts_with("__wlet_scrut_"), "Obsolete two-pass __wlet_scrut emitted");
                if nm == "mv1" && mutable {
                    saw_mv1_let_mut = true;
                } else if nm == "mv2" && mutable {
                    saw_mv2_let_mut = true;
                } else if nm.starts_with("__wlet_cont_") && !mutable {
                    wlet_cont_count += 1;
                    assert!(matches!(
                        table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::Match { .. })
                    ));
                } else if nm == "sub_slice" {
                    saw_sub_slice = matches!(
                        table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::SubSlice { .. })
                    );
                } else if nm == "elem_ref" {
                    if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                        table.pod.expr_node(init)
                    {
                        if table.symbols.resolve(callee) == "__elem_borrow" && arg_count == 2 {
                            let args = table.pod.expr_list(list_start, arg_count);
                            let is_bf = matches!(
                                table.pod.expr_node(args[0]).map(|(v, _)| v),
                                Some(ExprView::BorrowField { kind: crate::core::BorrowKind::Mutable, .. })
                            );
                            let is_outer_fa = matches!(
                                table.pod.expr_node(args[1]).map(|(v, _)| v),
                                Some(ExprView::FieldAccess { field, .. })
                                    if table.symbols.resolve(field) == "vals"
                            );
                            saw_elem_ref_nested = is_bf && is_outer_fa;
                        }
                    }
                }
            }
            StmtView::Move { dest, .. } => {
                if table.symbols.resolve(dest) == "imm3" {
                    saw_imm3_move = true;
                }
            }
            StmtView::While { body_start, body_len, .. } => {
                for off in 0..body_len as u32 {
                    if let Some((StmtView::Let { name, .. }, _)) =
                        table.pod.stmt_node(StmtId(body_start + off))
                    {
                        if table.symbols.resolve(name).starts_with("__vec_lit_") {
                            saw_while_pending_vec_let = true;
                        }
                    }
                }
            }
            _ => {}
        }
        si += 1;
    }

    if let Some((StmtView::Expr(first_if_e), _)) = table.pod.stmt_node(StmtId(demo_fn.stmt_start + 1))
    {
        if let Some((ExprView::Match { arm_start, arm_count, .. }, _)) =
            table.pod.expr_node(first_if_e)
        {
            let arms = table.pod.match_arms(arm_start, arm_count);
            if arms.len() == 2 {
                if let Some((ExprView::Match { arm_start: ea_s, arm_count: ea_c, .. }, _)) =
                    table.pod.expr_node(arms[1].body)
                {
                    saw_else_if_let_match = true;
                    let earms = table.pod.match_arms(ea_s, ea_c);
                    if earms.len() == 2 {
                        saw_else_single_stmt_block = matches!(
                            table.pod.expr_node(earms[1].body).map(|(v, _)| v),
                            Some(ExprView::Block { stmt_len: 1, .. })
                        );
                    }
                }
            }
        }
    }

    assert!(saw_mv1_let_mut, "Expected `let mut mv1 = p1` to stay StmtView::Let {{ mutable: true }}");
    assert!(saw_mv2_let_mut, "Expected `let mut mv2 = move p2` to stay StmtView::Let {{ mutable: true }}");
    assert!(saw_imm3_move, "Expected `let imm3 = p3` to remain StmtView::Move");
    assert!(saw_elem_ref_nested, "Expected full nested path wrapped in single __elem_borrow");
    assert!(saw_sub_slice, "Expected &vs[0][1..3] to remain ExprView::SubSlice");
    assert_eq!(wlet_cont_count, 2, "Expected 2 single-pass while-let __wlet_cont loops");
    assert!(saw_while_pending_vec_let, "Expected scrutinee pending_stmts isolated inside while body");
    assert!(saw_else_if_let_match, "Expected else-if-let unwrapped directly to ExprView::Match");
    assert!(
        saw_else_single_stmt_block,
        "Expected single-stmt `make_str();` else branch wrapped in ExprView::Block for drop protection"
    );
}

#[test]
fn test_r7_2_pattern_mut_mask_while_let_if_let_and_match() {
    let src = r#"
enum PairOpt {
    Pair(Vec<i32>, Vec<i32>),
    Empty,
}

fn test_mut_patterns(mut outer: Vec<Vec<i32>>, opt: Option<Vec<i32>>, p: PairOpt) -> i32 {
    let mut acc = 0;
    while let Some(mut inner) = outer.pop() {
        inner.push(1);
        acc += inner.len() as i32;
    }
    if let Some(mut v) = opt {
        v.push(2);
        acc += v.len() as i32;
    }
    match p {
        PairOpt::Pair(_, mut b) => {
            b.push(3);
            acc += b.len() as i32;
        }
        PairOpt::Empty => {}
    }
    acc
}
"#;
    let table = PodParser::parse_module(src).expect("R7-2 mut patterns must parse");
    let fn_mut = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "test_mut_patterns")
        .unwrap();
    assert_eq!(fn_mut.stmt_len, 5, "Expected match without semicolon followed by tail return");
    let mut masks_found: Vec<Vec<u8>> = Vec::new();
    let mut ei = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(ei)) {
        if let ExprView::Match { arm_start, arm_count, .. } = view {
            masks_found.push(table.pod.match_arm_mut_masks(arm_start, arm_count).to_vec());
        }
        ei += 1;
    }
    assert!(
        masks_found.iter().any(|m| m.as_slice() == [1, 0]),
        "Expected [1, 0] mut_mask for while-let / if-let Some(mut x), got {:?}",
        masks_found
    );
    assert!(
        masks_found.iter().any(|m| m.as_slice() == [2, 0]),
        "Expected [2, 0] mut_mask for Pair(_, mut b), got {:?}",
        masks_found
    );
}

#[test]
fn test_r7_3_println_side_effect_hoisting_order() {
    let src = r#"
fn side_fx() -> i32 { 42 }
fn first_fx() -> i32 { 1 }
fn second_fx() -> i32 { 2 }

fn f_prefix() {
    println!("VAL={}", side_fx());
}

fn f_two_calls() {
    println!("{}{}", first_fx(), second_fx());
}

fn f_no_hoist(a: i32, b: i32) {
    println!("{}", side_fx());
    println!("a={}, b={}", a, b);
}
"#;
    let table = PodParser::parse_module(src).expect("R7-3 println! source must parse");
    let get_stmts = |name: &str| -> Vec<StmtView> {
        let f = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name) == name)
            .unwrap();
        (0..f.stmt_len)
            .map(|i| table.pod.stmt_node(StmtId(f.stmt_start + i)).unwrap().0)
            .collect()
    };

    let s_prefix = get_stmts("f_prefix");
    assert_eq!(s_prefix.len(), 3, "Expected let + print(\"VAL=\") + print(tmp)");
    assert!(matches!(s_prefix[0], StmtView::Let { .. }));
    assert!(matches!(s_prefix[1], StmtView::Print { newline: false, .. }));
    assert!(matches!(s_prefix[2], StmtView::Print { newline: true, .. }));

    let s_two = get_stmts("f_two_calls");
    assert_eq!(s_two.len(), 4, "Expected two hoisted lets then two prints");
    let mut hoisted_callees = Vec::new();
    for st in &s_two[0..2] {
        if let StmtView::Let { init, .. } = *st {
            if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(init) {
                hoisted_callees.push(table.symbols.resolve(callee).to_string());
            }
        }
    }
    assert_eq!(hoisted_callees, vec!["first_fx", "second_fx"]);
    assert!(matches!(s_two[2], StmtView::Print { newline: false, .. }));
    assert!(matches!(s_two[3], StmtView::Print { newline: true, .. }));

    let s_no = get_stmts("f_no_hoist");
    assert!(
        !s_no.iter().any(|st| matches!(st, StmtView::Let { .. })),
        "Expected zero hoisted lets when no prior output precedes side-effectful arg"
    );
}

#[test]
fn test_r9_str_4slot_as_str_hm_borrow_index_and_b5_02_println_hoist() {
    let src = r#"
use std::collections::HashMap;

struct Counter { val: i32 }
#[derive(Copy, Clone)]
struct SlicePair { a: &str, b: &[u8] }

fn bump(c: &mut Counter) -> i32 {
    c.val += 10;
    c.val
}

fn side_fx() -> i32 { 7 }

fn test_all() -> i32 {
    let mut c = Counter { val: 1 };
    println!("a={} b={}", c.val + 0, bump(&mut c));

    let s = String::from("  hi  ");
    let sr: &str = s.as_str();
    let trimmed = sr.trim();
    let slen = s.as_str().len();

    let s_owned = String::from("abc");
    println!("{} {}", s_owned, side_fx());

    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("v0"));
    println!("{} {}", vs[0], side_fx());
    println!("{} {}", &c.val, side_fx());

    let mut hm: HashMap<String, String> = HashMap::new();
    hm.insert(String::from("k"), String::from("val"));
    let hv = &hm["k"];

    let pair = SlicePair { a: "aa", b: b"bb" };
    let tup: (i32, &str) = (1, pair.a);
    let opt: Option<&str> = Some(sr);
    let _u = trimmed.len() + hv.len() + pair.b.len();
    let _o = if opt.is_some() { tup.0 } else { 0 };
    slen as i32
}
"#;
    let table = PodParser::parse_module(src).expect("R9 syntax cases must parse");

    let sp_def = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "SlicePair")
        .expect("SlicePair struct");
    assert_eq!(sp_def.total_slots, 8, "Two 4-slot slice fields must occupy 8 slots");
    assert_eq!(sp_def.fields[0].slot_index, 0);
    assert_eq!(sp_def.fields[1].slot_index, 4);
    assert!(sp_def.is_copy, "SlicePair with &str/&[u8] fields must remain Copy");

    let tup_meta = table
        .cold
        .pools().tuples
        .iter()
        .find(|t| t.elem_types == [TypeId::I32, TypeId::STR])
        .expect("(i32, &str) TupleMeta");
    assert_eq!(tup_meta.elem_offsets.len(), 2);
    assert!(tup_meta.is_copy, "(i32, &str) tuple must remain Copy");

    let opt_def = table
        .enums
        .iter()
        .find(|e| table.symbols.resolve(e.name) == "__Option_Str")
        .expect("__Option_Str enum");
    assert_eq!(opt_def.max_payload_slots, 4);
    assert_eq!(opt_def.total_slots, 5);

    let f_test = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "test_all")
        .unwrap();
    let stmts: Vec<StmtView> = (0..f_test.stmt_len)
        .map(|i| table.pod.stmt_node(StmtId(f_test.stmt_start + i)).unwrap().0)
        .collect();

    // Statement 0: let mut c = ...; Statements 1..=6: hoisted a={} b={} println!
    assert!(
        matches!(stmts[1], StmtView::Let { .. }) && matches!(stmts[2], StmtView::Let { .. }),
        "Expected b5_02 to hoist both `c.val + 0` and `bump(&mut c)` in order"
    );
    if let StmtView::Let { init, .. } = stmts[1] {
        assert!(
            matches!(table.pod.expr_node(init).map(|(v, _)| v), Some(ExprView::Binary { .. })),
            "Expected first hoisted arg to be Binary `c.val + 0`"
        );
    }
    if let StmtView::Let { init, .. } = stmts[2] {
        assert!(
            matches!(table.pod.expr_node(init).map(|(v, _)| v), Some(ExprView::Call { .. })),
            "Expected second hoisted arg to be Call `bump(&mut c)`"
        );
    }
    assert!(matches!(stmts[3], StmtView::Print { newline: false, .. }));
    assert!(matches!(stmts[6], StmtView::Print { newline: true, .. }));

    let mut saw_as_str_call = false;
    let mut saw_as_str_len = false;
    let mut saw_hm_index = false;
    let mut saw_owned_str_borrow_hoist = false;
    let mut fmt_hoist_inits = Vec::new();

    for st in &stmts {
        if let StmtView::Let { name, ty, init, .. } = *st {
            let nm = table.symbols.resolve(name);
            if nm == "sr" {
                assert_eq!(ty, TypeId::STR);
                if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(init) {
                    if table.symbols.resolve(callee) == "String::as_str" {
                        saw_as_str_call = true;
                    }
                }
            } else if nm == "slen" {
                if let Some((ExprView::SliceLen(inner), _)) = table.pod.expr_node(init) {
                    if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(inner) {
                        if table.symbols.resolve(callee) == "String::as_str" {
                            saw_as_str_len = true;
                        }
                    }
                }
            } else if nm == "hv" {
                if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(init) {
                    if table.symbols.resolve(callee) == "HashMap::index" {
                        saw_hm_index = true;
                    }
                }
            } else if nm.starts_with("__fmt_arg_") {
                if let Some((v, _)) = table.pod.expr_node(init) {
                    fmt_hoist_inits.push(v);
                    if let ExprView::Borrow { kind: crate::core::BorrowKind::Shared, target } = v {
                        if table.symbols.resolve(target) == "s_owned" {
                            saw_owned_str_borrow_hoist = true;
                        }
                    }
                }
            }
        }
    }

    assert!(saw_as_str_call, "Expected s.as_str() to lower to String::as_str");
    assert!(saw_as_str_len, "Expected s.as_str().len() to lower to SliceLen(String::as_str)");
    assert!(saw_hm_index, "Expected &hm[\"k\"] to lower to HashMap::index");
    assert!(
        saw_owned_str_borrow_hoist,
        "Expected owned String var in println!(\"{{}} {{}}\", s_owned, side_fx()) to hoist as &s_owned"
    );
    assert!(
        !fmt_hoist_inits.iter().any(|v| matches!(v, ExprView::ArrayIndex { .. })),
        "Non-Copy Vec<String> index vs[0] must not be hoisted into __fmt_arg_*"
    );
    assert!(
        !fmt_hoist_inits.iter().any(|v| matches!(v, ExprView::BorrowField { .. })),
        "Scalar BorrowField &c.val must not be hoisted into __fmt_arg_*"
    );
}




