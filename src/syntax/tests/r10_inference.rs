use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, StmtId, TypeId, TypeKind};
use crate::syntax::PodParser;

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
fn move_tup(s: String) -> i32 {
    let t1 = ((1, s), 2);
    let t2 = t1;
    t2.1
}
"#;
    let table = PodParser::parse_module(src).expect("R18 tuple borrow syntax must parse");
    let mut has_shared_tup = false;
    let mut has_mut_tup = false;
    for t in table.cold.pools().tuples {
        if t.elem_types.len() == 2 && t.elem_types[0] == TypeId::I32 {
            if t.elem_types[1].borrow_kind() == Some(BorrowKind::Shared)
                && matches!(t.elem_types[1].strip_ref().classify(), TypeKind::Vec(TypeId::STRING))
            {
                has_shared_tup = true;
                assert!(t.is_copy);
            } else if t.elem_types[1].borrow_kind() == Some(BorrowKind::Mutable)
                && matches!(t.elem_types[1].strip_ref().classify(), TypeKind::Vec(TypeId::STRING))
            {
                has_mut_tup = true;
                assert!(!t.is_copy);
            }
        }
    }
    assert!(has_shared_tup, "expected (i32, &Vec<String>) TupleMeta");
    assert!(has_mut_tup, "expected (i32, &mut Vec<String>) TupleMeta");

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