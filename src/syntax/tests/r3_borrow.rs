use super::collect_stmt_calls_and_vars;
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{StmtId, TypeId};
use crate::syntax::PodParser;

#[test]
fn test_syntax_r3_lowers_hashmap_borrowed_aliases_iter_loop_continue_and_tuple_fields() {
    let src = r#"
use std::collections::HashMap;
struct Guard { id: i32, buf: Vec<i32> }
impl Drop for Guard { fn drop(&mut self) {} }
fn take(g: Guard) -> i32 { return g.id; }
fn main() -> i32 {
    let mut m: HashMap<String, String> = HashMap::new();
    let k = String::from("a");
    let v = String::from("b");
    m.insert(k, v);
    if let Some(got) = m.get("a") {
        let alias_got = got;
        let _l = alias_got.len();
    }
    for (_hk, hv) in &m {
        let alias_hv = hv;
        let _hl = alias_hv.len();
    }
    let mut xs: Vec<i32> = Vec::new();
    xs.push(1);
    for _x in xs.iter() {
        let _y = _x;
    }
    let mut i = 0;
    let mut acc = 0;
    while i < 2 {
        let g = Guard { id: i, buf: Vec::new() };
        if i == 0 {
            acc = acc + take(g);
            i = i + 1;
            continue;
        }
        acc = acc + g.id;
        i = i + 1;
    }
    let g1 = Guard { id: 1, buf: Vec::new() };
    let g2 = Guard { id: 2, buf: Vec::new() };
    let p = (g1, g2);
    let _r0 = take(p.0);
    let _r1 = take(p.1);
    return acc;
}
"#;
    let table = PodParser::parse_module(src).expect("Parse R3 syntax patterns");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");
    let mut callees = Vec::new();
    let mut has_continue = false;
    collect_stmt_calls_and_vars(
        &table,
        main_fn.stmt_start as usize,
        main_fn.stmt_len as usize,
        &mut callees,
        &mut has_continue,
    );

    assert!(callees.iter().any(|c| c == "HashMap::insert"), "callees={:?}", callees);
    assert_eq!(
        callees.iter().filter(|c| c.as_str() == "HashMap::get").count(),
        1,
        "Expected single-pass if-let to evaluate HashMap::get exactly once: {:?}",
        callees
    );
    assert!(callees.iter().any(|c| c == "__rux_hashmap_slot_key"), "callees={:?}", callees);
    assert!(callees.iter().any(|c| c == "__rux_hashmap_slot_val"), "callees={:?}", callees);
    assert!(callees.iter().any(|c| c == "__rux_hashmap_slot_occupied"), "callees={:?}", callees);
    assert!(callees.iter().any(|c| c == "Vec::push"), "callees={:?}", callees);
    assert!(has_continue, "expected Continue inside While->IfStmt");

    // Verify untyped aliases over borrowed `if let` & `&m` keep `ty == TypeId::UNKNOWN` for Sema alias propagation.
    let mut found_alias_got = false;
    let mut found_alias_hv = false;
    let mut idx = 0u32;
    while let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx)) {
        if let StmtView::Let { name, ty, .. } = stmt {
            let nm = table.symbols.resolve(name);
            if nm == "alias_got" {
                assert_eq!(ty, TypeId::UNKNOWN, "`alias_got` must remain UNKNOWN for borrowed alias propagation");
                found_alias_got = true;
            }
            if nm == "alias_hv" {
                assert_eq!(ty, TypeId::UNKNOWN, "`alias_hv` must remain UNKNOWN for borrowed alias propagation");
                found_alias_hv = true;
            }
        }
        idx += 1;
    }
    assert!(found_alias_got && found_alias_hv);
}

#[test]
fn test_syntax_r4_format_borrows_tuple_field_assign_and_combo_enumerate_filter_map() {
    let src = r#"
struct Outer { tag: String }
struct Probe { id: i32, buf: Vec<i32> }
impl Drop for Probe { fn drop(&mut self) {} }
fn make_probe(id: i32) -> Probe {
    let mut v: Vec<i32> = Vec::new();
    v.push(id);
    return Probe { id: id, buf: v };
}
fn main() -> i32 {
    let o = Outer { tag: String::from("outer") };
    let mut k = 0;
    let mut fmt_sum = 0;
    while k < 10 {
        let s = format!("k={}:{}", k, o.tag);
        fmt_sum += s.len() as i32;
        k += 1;
    }
    let after = o.tag.len() as i32;

    let mut p = (make_probe(3), make_probe(4));
    p.0 = make_probe(5);
    let psum = p.0.id + p.1.id;

    let mut t = (10, 20);
    t.0 += 2;
    let tsum = t.0 + t.1;

    let mut xs: Vec<i32> = Vec::new();
    xs.push(10);
    xs.push(20);
    xs.push(3);
    xs.push(5);
    let r1 = xs.iter().copied().enumerate().filter(|(i, _x)| *i > 1).map(|(_i, x)| x).sum();
    let r2 = xs.iter().copied().enumerate().filter(|(i, _x)| *i > 1).map(|(j, x)| j + x).sum();
    return fmt_sum + after + psum + tsum + r1 + r2;
}
"#;
    let table = PodParser::parse_module(src).expect("R4 syntax regressions must parse");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");

    let mut saw_tuple_field_assign_0 = false;
    let mut saw_return = false;
    let mut saw_fmt_move_let = false;
    let mut scan_idx = main_fn.stmt_start as usize;
    let end_idx = scan_idx + main_fn.stmt_len as usize;
    while scan_idx < end_idx {
        if let Some((stmt, _)) = table.pod.stmt_node(StmtId(scan_idx as u32)) {
            match stmt {
                StmtView::FieldAssign { base, field, .. } => {
                    if table.symbols.resolve(base) == "p"
                        && table.symbols.resolve(field) == "_0"
                    {
                        saw_tuple_field_assign_0 = true;
                    }
                }
                StmtView::Return(_) => saw_return = true,
                StmtView::Let { name, init, .. } => {
                    if table.symbols.resolve(name).starts_with("__fmt_s_")
                        && matches!(table.pod.expr_node(init).map(|(v, _)| v), Some(ExprView::FieldAccess { .. }))
                    {
                        saw_fmt_move_let = true;
                    }
                }
                _ => {}
            }
        }
        scan_idx += 1;
    }
    assert!(saw_tuple_field_assign_0, "Expected StmtView::FieldAssign for p.0 = ...");
    assert!(saw_return, "Function body after p.0 = ... must not be truncated");
    assert!(!saw_fmt_move_let, "format! must not move o.tag into temporary String Let");

    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        main_fn.stmt_start as usize,
        main_fn.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );
    assert!(callees.iter().any(|c| c == "String::push_str"));
    assert!(callees.iter().any(|c| c == "__rux_push_int"));
}

#[test]
fn test_syntax_r5_path_field_assign_elem_borrow_and_concrete_adt_match_and_block_arms() {
    let src = r#"
struct Inner { id: i32, name: String }
struct Outer { inner: Inner, vals: Vec<i32> }
impl Outer {
    fn set_inner(&mut self, v: i32) {
        self.inner.id = v;
    }
    fn get_id(&self) -> i32 { self.inner.id }
}
struct Item { id: i32, vals: Vec<i32> }
struct Store { items: Vec<Vec<i32>> }
struct DropProbe { id: i32, buf: Vec<i32> }
impl Drop for DropProbe { fn drop(&mut self) {} }
enum Holder { One(DropProbe), Pair(DropProbe, String), Empty }

fn make_probe(id: i32) -> DropProbe {
    let mut v: Vec<i32> = Vec::new();
    v.push(id);
    DropProbe { id: id, buf: v }
}

fn step_str(x: i32) -> Result<i32, String> {
    if x < 0 {
        return Err(String::from("bad_neg"));
    }
    Ok(x + 1)
}

fn step_probe(flag: i32) -> Result<DropProbe, i32> {
    if flag < 0 {
        return Err(-1);
    }
    Ok(make_probe(flag))
}

fn try_caller(flag: i32) -> Result<i32, i32> {
    let p = step_probe(flag)?;
    Ok(p.id)
}

fn main() -> i32 {
    let mut nested = ((make_probe(1), String::from("alpha")), (make_probe(2), String::from("beta")));
    nested.0.1 = String::from("gamma_long");
    nested.1.0 = make_probe(3);

    let mut o = Outer { inner: Inner { id: 1, name: String::from("a") }, vals: Vec::new() };
    o.inner.id = 42;
    o.inner.id += 8;
    let _oid = o.inner.get_id();

    let mut items: Vec<Item> = Vec::new();
    items.push(Item { id: 1, vals: Vec::new() });
    let r = &mut items[0].vals;
    r.push(99);

    let mut store = Store { items: Vec::new() };
    let mut inner_v: Vec<i32> = Vec::new();
    inner_v.push(7);
    store.items.push(inner_v);
    let r2 = &mut store.items[0];
    r2.push(88);

    let e_len = match step_str(-3) {
        Ok(v) => v,
        Err(e) => e.len() as i32,
    };
    let h = Holder::Pair(make_probe(5), String::from("hello"));
    let hv = match h {
        Holder::One(p) => p.id,
        Holder::Pair(p, s) => p.id + (s.len() as i32),
        Holder::Empty => 0,
    };

    let fs_r = std::fs::read_to_string("none.txt");
    let fs_b = std::fs::read("none.bin");
    let _is_ok = fs_r.is_ok();
    let _is_err = fs_b.is_err();

    let blk_v = match e_len {
        0 => { return 99; },
        _ => {
            let tmp = hv + 1;
            tmp + o.inner.id
        }
    };
    return blk_v + (nested.0.1.len() as i32) + try_caller(1).unwrap_or(0);
}
"#;
    let table = PodParser::parse_module(src).expect("R5 syntax features must parse cleanly");

    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");
    let mut path_assigns = 0usize;
    let mut saw_main_return = false;
    for off in 0..main_fn.stmt_len {
        if let Some((stmt, _)) = table.pod.stmt_node(StmtId(main_fn.stmt_start + off)) {
            match stmt {
                StmtView::PathFieldAssign { .. } => path_assigns += 1,
                StmtView::Return(_) => saw_main_return = true,
                _ => {}
            }
        }
    }
    assert_eq!(path_assigns, 4, "Expected 4 PathFieldAssign statements in main");
    assert!(saw_main_return, "Statements after nested field assign must not be truncated");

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
        !callees.iter().any(|c| c.starts_with("Self::")),
        "Found unresolved Self:: method call: {:?}",
        callees
    );
    assert!(
        callees.iter().filter(|c| c.as_str() == "String::len").count() >= 3,
        "Expected String::len for Err(e), Holder::Pair(p, s), and nested.0.1: {:?}",
        callees
    );
    assert!(
        callees.iter().filter(|c| c.as_str() == "__elem_borrow").count() >= 2,
        "Expected __elem_borrow for &mut items[0].vals and &mut store.items[0]: {:?}",
        callees
    );

    // Verify monomorphized Result enums and concrete EnumInit binding.
    let res_str = table
        .enums
        .iter()
        .find(|e| table.symbols.resolve(e.name) == "__Result_i32_String")
        .expect("Expected __Result_i32_String enum");
    assert_eq!(res_str.variants[0].discriminant, 0);
    assert_eq!(res_str.variants[0].payload_types, vec![TypeId::STRING]);
    assert_eq!(res_str.variants[1].discriminant, 1);
    assert_eq!(res_str.variants[1].payload_types, vec![TypeId::I32]);
    assert!(
        table
            .enums
            .iter()
            .any(|e| table.symbols.resolve(e.name) == "__Result_DropProbe_i32")
    );
    assert!(
        table
            .enums
            .iter()
            .any(|e| table.symbols.resolve(e.name) == "__Result_String_i32")
    );
    assert!(
        table
            .enums
            .iter()
            .any(|e| table.symbols.resolve(e.name).starts_with("__Result_Vec_"))
    );

    let step_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "step_str")
        .unwrap();
    let mut step_callees = Vec::new();
    let mut has_enum_concrete = false;
    for off in 0..step_fn.stmt_len {
        if let Some((StmtView::Return(e), _)) = table.pod.stmt_node(StmtId(step_fn.stmt_start + off)) {
            if let Some((ExprView::EnumInit { enum_name, .. }, _)) = table.pod.expr_node(e) {
                if table.symbols.resolve(enum_name) == "__Result_i32_String" {
                    has_enum_concrete = true;
                }
            }
        }
        if let Some((StmtView::IfStmt { then_start, then_len, .. }, _)) =
            table.pod.stmt_node(StmtId(step_fn.stmt_start + off))
        {
            collect_stmt_calls_and_vars(&table, then_start as usize, then_len as usize, &mut step_callees, &mut has_cont);
            if let Some((StmtView::Return(e), _)) = table.pod.stmt_node(StmtId(then_start)) {
                if let Some((ExprView::EnumInit { enum_name, .. }, _)) = table.pod.expr_node(e) {
                    if table.symbols.resolve(enum_name) == "__Result_i32_String" {
                        has_enum_concrete = true;
                    }
                }
            }
        }
    }
    assert!(has_enum_concrete, "step_str Ok/Err must instantiate __Result_i32_String");
}

#[test]
fn test_syntax_r5_format_str_params_views_borrows_and_vec_str_index() {
    let src = r#"
struct InnerLabel { label: String, slice_tag: &str }
struct OuterBox { inner: InnerLabel, tag: String }

fn fmt_pair(a: &str, b: &str) -> String {
    return format!("{}_{}", a, b);
}

fn fmt_with_int(a: &str, n: i32) -> String {
    return format!("{}:{}", a, n);
}

fn main() -> i32 {
    let s = String::from("owned");
    let o = OuterBox {
        inner: InnerLabel { label: String::from("inner_lbl"), slice_tag: "sl" },
        tag: String::from("outer"),
    };
    let view: &str = "tail";
    let view_ref: &str = &s;
    let view_trim = "  mid  ".trim();
    let mut vs: Vec<&str> = Vec::new();
    vs.push("vec_el");

    let r1 = fmt_pair(&o.tag, view);
    let r2 = format!("{}_{}_{}_{}_{}_{}_{}", view, view_ref, view_trim, &s, &o.inner.label, &o.inner.slice_tag, vs[0]);
    let r3 = fmt_with_int(view, 42);
    return (r1.len() + r2.len() + r3.len()) as i32;
}
"#;
    let table = PodParser::parse_module(src).expect("format! with &str params and slice views must parse");

    let fmt_pair_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "fmt_pair")
        .expect("fmt_pair fn");
    let mut pair_callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        fmt_pair_fn.stmt_start as usize,
        fmt_pair_fn.stmt_len as usize,
        &mut pair_callees,
        &mut has_cont,
    );
    assert!(
        pair_callees.iter().filter(|c| c.as_str() == "String::push_str").count() >= 3,
        "fmt_pair must lower `&str` params `a` and `b` + `_` literal via String::push_str: {:?}",
        pair_callees
    );
    assert!(
        !pair_callees.iter().any(|c| c == "__rux_push_int"),
        "fmt_pair must never lower `&str` params to __rux_push_int: {:?}",
        pair_callees
    );

    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");
    let mut main_callees = Vec::new();
    collect_stmt_calls_and_vars(
        &table,
        main_fn.stmt_start as usize,
        main_fn.stmt_len as usize,
        &mut main_callees,
        &mut has_cont,
    );
    assert!(
        main_callees.iter().filter(|c| c.as_str() == "String::push_str").count() >= 13,
        "main format! over &str views/borrows/Vec<&str> index must emit String::push_str: {:?}",
        main_callees
    );
    assert!(
        !main_callees.iter().any(|c| c == "__rux_push_int"),
        "main format! over string/slice args must never emit __rux_push_int: {:?}",
        main_callees
    );

    let fmt_int_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "fmt_with_int")
        .expect("fmt_with_int fn");
    let mut int_callees = Vec::new();
    collect_stmt_calls_and_vars(
        &table,
        fmt_int_fn.stmt_start as usize,
        fmt_int_fn.stmt_len as usize,
        &mut int_callees,
        &mut has_cont,
    );
    assert!(int_callees.iter().any(|c| c == "String::push_str"));
    assert!(int_callees.iter().any(|c| c == "__rux_push_int"));
}

