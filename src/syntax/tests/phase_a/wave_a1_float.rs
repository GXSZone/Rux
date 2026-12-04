use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, TypeId, TypeKind};
use crate::syntax::PodParser;

#[test]
fn test_wave_a1_float_types_slots_and_composite_annotations() {
    let src = r#"
struct Vec2 {
    x: f64,
    y: f32,
}

fn mix_types(
    a: f32,
    b: &f64,
    c: &mut f64,
    arr: [f64; 3],
    vec_f: Vec<f32>,
    opt: Option<f64>,
) -> f64 {
    let local_f32: f32 = a;
    let local_ref: &f64 = b;
    let local_mut_ref: &mut f64 = c;
    let _arr_el: f64 = arr[0];
    let _vec_len = vec_f.len();
    let _opt = opt;
    *local_mut_ref = *local_ref + (local_f32 as f64);
    *b
}
"#;
    let table = PodParser::parse_module(src).expect("float composite types must parse");

    let vec2 = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "Vec2")
        .expect("Vec2 struct");
    assert_eq!(vec2.fields[0].ty, TypeId::F64);
    assert_eq!(vec2.fields[0].slot_index, 0);
    assert_eq!(vec2.fields[1].ty, TypeId::F32);
    assert_eq!(vec2.fields[1].slot_index, 2);
    assert_eq!(vec2.total_slots, 3);

    let fn_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "mix_types")
        .expect("mix_types fn");
    let fdef = &table.functions[fn_idx];
    assert_eq!(fdef.return_ty, TypeId::F64);
    assert_eq!(fdef.params[0].1, TypeId::F32);
    assert_eq!(fdef.params[1].1.strip_ref(), TypeId::F64);
    assert_eq!(fdef.params[1].1.borrow_kind(), Some(BorrowKind::Shared));
    assert_eq!(fdef.params[2].1.strip_ref(), TypeId::F64);
    assert_eq!(fdef.params[2].1.borrow_kind(), Some(BorrowKind::Mutable));
    assert_eq!(
        fdef.params[3].1.classify(),
        TypeKind::Array(TypeId::F64, 3)
    );
    assert_eq!(fdef.params[4].1.classify(), TypeKind::Vec(TypeId::F32));
    assert!(matches!(fdef.params[5].1.classify(), TypeKind::Enum(_)));
    assert_eq!(table.param_borrow(fn_idx, 1), Some(BorrowKind::Shared));
    assert_eq!(table.param_borrow(fn_idx, 2), Some(BorrowKind::Mutable));

    let mut saw_local_ref_f64 = false;
    let mut saw_local_mut_ref_f64 = false;
    for off in 0..fdef.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            table.pod.stmt_node(StmtId(fdef.stmt_start + off))
        {
            match table.symbols.resolve(name) {
                "local_ref" => {
                    assert_eq!(ty.strip_ref(), TypeId::F64);
                    assert_eq!(ty.borrow_kind(), Some(BorrowKind::Shared));
                    saw_local_ref_f64 = true;
                }
                "local_mut_ref" => {
                    assert_eq!(ty.strip_ref(), TypeId::F64);
                    assert_eq!(ty.borrow_kind(), Some(BorrowKind::Mutable));
                    saw_local_mut_ref_f64 = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_local_ref_f64 && saw_local_mut_ref_f64);
}

#[test]
fn test_wave_a1_float_lit_pool_dedup_f32_narrowing_and_unary_neg() {
    let dedup_src = r#"
fn take_f32(v: f32) -> f32 {
    if v < 0.0 {
        return -1.5;
    }
    v
}

fn check_dedup() -> f32 {
    let a: f32 = 1.5;
    let b: f32 = -1.5;
    let c: f32 = 1.5;
    let d = take_f32(1.5);
    let e = d + 1.5;
    a + e + c - b
}
"#;
    let dedup_table = PodParser::parse_module(dedup_src).expect("dedup f32 must parse");
    let expected_f32_bits = 1.5f32.to_bits() as u64;
    let expected_pos_zero_f32 = 0.0f32.to_bits() as u64;
    assert_eq!(
        dedup_table.cold.float_consts,
        vec![expected_pos_zero_f32, expected_f32_bits],
        "Known f32 contexts must intern only deduped f32 bit patterns without leftover f64 entries"
    );

    let src = r#"
fn take_f32(v: f32) -> f32 {
    if v < 0.0 {
        return -1.5;
    }
    v
}

fn check_literals() -> f64 {
    let a: f32 = 1.5;
    let b: f32 = -1.5;
    let c: f32 = 1.5;
    let d = take_f32(1.5);
    let e = d + 1.5;
    let f = 1.5 + d;
    let nz = -0.0;
    let neg_var = -e;
    let neg_int = -42;
    let _keep1 = (a, b);
    let _keep2 = (c, f);
    let _keep3 = (neg_var, neg_int);
    nz
}
"#;
    let table = PodParser::parse_module(src).expect("float literal narrowing must parse");

    let expected_pos_zero_f64 = 0.0f64.to_bits();
    assert!(table.cold.float_consts.contains(&expected_f32_bits));
    assert!(table.cold.float_consts.contains(&expected_pos_zero_f64));
    assert!(table.cold.float_consts.contains(&expected_pos_zero_f32));

    let check_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "check_literals")
        .expect("check_literals fn");

    let mut seen_a = false;
    let mut seen_b = false;
    let mut seen_d = false;
    let mut seen_e = false;
    let mut seen_f = false;
    let mut seen_nz = false;
    let mut seen_neg_var = false;
    let mut seen_neg_int = false;

    for off in 0..check_fn.stmt_len {
        if let Some((StmtView::Let { name, ty, init, .. }, _)) =
            table.pod.stmt_node(StmtId(check_fn.stmt_start + off))
        {
            match table.symbols.resolve(name) {
                "a" => {
                    seen_a = true;
                    assert_eq!(ty, TypeId::F32);
                    let Some((ExprView::FloatLit { is_f64, pool_idx }, _)) =
                        table.pod.expr_node(init)
                    else {
                        panic!("expected FloatLit for a");
                    };
                    assert!(!is_f64);
                    assert_eq!(table.cold.const64_bits(Const64Kind::Float, pool_idx), Some(expected_f32_bits));
                }
                "b" => {
                    seen_b = true;
                    assert_eq!(ty, TypeId::F32);
                    let Some((ExprView::UnaryNeg(inner), _)) = table.pod.expr_node(init) else {
                        panic!("expected UnaryNeg for b");
                    };
                    let Some((ExprView::FloatLit { is_f64, pool_idx }, _)) =
                        table.pod.expr_node(inner)
                    else {
                        panic!("expected inner FloatLit for b");
                    };
                    assert!(!is_f64);
                    assert_eq!(table.cold.const64_bits(Const64Kind::Float, pool_idx), Some(expected_f32_bits));
                }
                "d" => {
                    seen_d = true;
                    assert_eq!(ty, TypeId::F32);
                    let Some((ExprView::Call { list_start, arg_count, .. }, _)) =
                        table.pod.expr_node(init)
                    else {
                        panic!("expected Call for d");
                    };
                    assert_eq!(arg_count, 1);
                    let arg0 = table.pod.expr_list(list_start, arg_count)[0];
                    let Some((ExprView::FloatLit { is_f64, pool_idx }, _)) =
                        table.pod.expr_node(arg0)
                    else {
                        panic!("expected FloatLit arg for take_f32");
                    };
                    assert!(!is_f64);
                    assert_eq!(table.cold.const64_bits(Const64Kind::Float, pool_idx), Some(expected_f32_bits));
                }
                "e" => {
                    seen_e = true;
                    assert_eq!(ty, TypeId::F32);
                    let Some((ExprView::Binary { rhs, .. }, _)) = table.pod.expr_node(init) else {
                        panic!("expected Binary for e");
                    };
                    assert!(matches!(
                        table.pod.expr_node(rhs),
                        Some((ExprView::FloatLit { is_f64: false, .. }, _))
                    ));
                }
                "f" => {
                    seen_f = true;
                    assert_eq!(ty, TypeId::F32);
                    let Some((ExprView::Binary { lhs, .. }, _)) = table.pod.expr_node(init) else {
                        panic!("expected Binary for f");
                    };
                    assert!(matches!(
                        table.pod.expr_node(lhs),
                        Some((ExprView::FloatLit { is_f64: false, .. }, _))
                    ));
                }
                "nz" => {
                    seen_nz = true;
                    assert_eq!(ty, TypeId::F64);
                    let Some((ExprView::UnaryNeg(inner), _)) = table.pod.expr_node(init) else {
                        panic!("expected UnaryNeg for -0.0 (never 0 - x)");
                    };
                    let Some((ExprView::FloatLit { is_f64, pool_idx }, _)) =
                        table.pod.expr_node(inner)
                    else {
                        panic!("expected FloatLit inside UnaryNeg for -0.0");
                    };
                    assert!(is_f64);
                    assert_eq!(table.cold.const64_bits(Const64Kind::Float, pool_idx), Some(expected_pos_zero_f64));
                }
                "neg_var" => {
                    seen_neg_var = true;
                    assert_eq!(ty, TypeId::F32);
                    assert!(matches!(
                        table.pod.expr_node(init),
                        Some((ExprView::UnaryNeg(_), _))
                    ));
                }
                "neg_int" => {
                    seen_neg_int = true;
                    assert_eq!(ty, TypeId::I32);
                    assert!(matches!(
                        table.pod.expr_node(init),
                        Some((ExprView::IntLit(-42), _))
                    ));
                }
                _ => {}
            }
        }
    }
    assert!(
        seen_a && seen_b && seen_d && seen_e && seen_f && seen_nz && seen_neg_var && seen_neg_int
    );
}

#[test]
fn test_wave_a1_float_casts_compound_assign_and_method_sugar() {
    let src = r#"
fn math_ops(mut x: f64, mut y: f32) -> f64 {
    x += 2.0;
    x -= 1.0;
    x *= 3.0;
    x /= 2.0;
    x %= 5.0;
    y /= 2.0;
    y %= 1.5;
    let _a = x.abs();
    let _s = x.sqrt();
    let _mn = x.min(10.0);
    let _mx = y.max(1.0);
    let bits64 = x.to_bits();
    let bits32 = y.to_bits();
    let r64 = f64::from_bits(bits64);
    let r32 = f32::from_bits(bits32);
    let _i = r64 as i32;
    let _u = r32 as u64;
    let _up = r32 as f64;
    let _dn = r64 as f32;
    println!("{}", r64);
    r64 + (r32 as f64)
}
"#;
    let table = PodParser::parse_module(src).expect("float casts, compound assign & methods must parse");

    let mut callees = Vec::new();
    let mut saw_div = false;
    let mut saw_rem = false;
    let mut saw_cast_f64 = false;
    let mut saw_cast_f32 = false;
    let mut saw_cast_i32 = false;
    let mut saw_cast_u64 = false;
    let mut idx = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(idx)) {
        match view {
            ExprView::Call { callee, .. } => {
                callees.push(table.symbols.resolve(callee).to_string());
            }
            ExprView::Binary { op: BinaryOp::Div, .. } => saw_div = true,
            ExprView::Binary { op: BinaryOp::Rem, .. } => saw_rem = true,
            ExprView::Cast { ty, .. } => match ty {
                TypeId::F64 => saw_cast_f64 = true,
                TypeId::F32 => saw_cast_f32 = true,
                TypeId::I32 => saw_cast_i32 = true,
                TypeId::U64 => saw_cast_u64 = true,
                _ => {}
            },
            _ => {}
        }
        idx += 1;
    }

    assert!(saw_div && saw_rem, "Expected /= and %= lowered to Div and Rem");
    assert!(saw_cast_f64 && saw_cast_f32 && saw_cast_i32 && saw_cast_u64);
    for expected in [
        "f64::abs",
        "f64::sqrt",
        "f64::min",
        "f32::max",
        "f64::to_bits",
        "f32::to_bits",
        "f64::from_bits",
        "f32::from_bits",
    ] {
        assert!(
            callees.iter().any(|c| c == expected),
            "Expected call `{}` in {:?}",
            expected,
            callees
        );
    }

    let fn_def = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "math_ops")
        .unwrap();
    let mut let_types = std::collections::HashMap::new();
    for off in 0..fn_def.stmt_len {
        if let Some((StmtView::Let { name, ty, .. }, _)) =
            table.pod.stmt_node(StmtId(fn_def.stmt_start + off))
        {
            let_types.insert(table.symbols.resolve(name).to_string(), ty);
        }
    }
    assert_eq!(let_types.get("bits64"), Some(&TypeId::U64));
    assert_eq!(let_types.get("bits32"), Some(&TypeId::U32));
    assert_eq!(let_types.get("r64"), Some(&TypeId::F64));
    assert_eq!(let_types.get("r32"), Some(&TypeId::F32));
    assert_eq!(let_types.get("_mx"), Some(&TypeId::F32));
}
