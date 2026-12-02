use super::{add_test_fn, push_call};
use crate::core::pod_ast::{AstTable, ExprView, StmtView, StructDef, StructFieldDef};
use crate::core::{BinaryOp, BorrowKind, Span, TypeId};
use crate::sema::{populate_ast_view_masks, SemaAnalyzer};

fn sp() -> Span {
    Span::new(0, 1)
}

#[test]
fn test_a1_sema_float_copy_ops_methods_and_containers_pass() {
    let mut t = AstTable::default();
    let f64_p = t.cold.intern_float(2.5f64.to_bits());
    let f32_p = t.cold.intern_float(1.5f32.to_bits() as u64);
    let bits32 = t.cold.intern_float(0x3F80_0000u64);

    let pt_sym = t.symbols.intern("Point");
    let fx = t.symbols.intern("x");
    let fy = t.symbols.intern("y");
    let pt_ty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: pt_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: fx,
                ty: TypeId::F64,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: fy,
                ty: TypeId::F32,
                offset_bytes: 8,
                slot_index: 2,
                span: sp(),
            },
        ],
        size_bytes: 12,
        align_bytes: 4,
        total_slots: 3,
        is_copy: true,
        span: sp(),
    });

    let a = t.symbols.intern("a");
    let b = t.symbols.intern("b");
    let c = t.symbols.intern("c");
    let p = t.symbols.intern("p");
    let v = t.symbols.intern("v");
    let arr = t.symbols.intern("arr");
    let neg_v = t.symbols.intern("neg_v");

    let e_f64 = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx: f64_p,
        },
        sp(),
    );
    let e_f32 = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx: f32_p,
        },
        sp(),
    );
    let e_a = t.pod.push_expr(ExprView::Var(a), sp());
    let e_b = t.pod.push_expr(ExprView::Var(b), sp());
    let e_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: e_b,
            ty: TypeId::F64,
        },
        sp(),
    );
    let e_add = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_a,
            rhs: e_cast,
        },
        sp(),
    );
    let e_neg = t.pod.push_expr(ExprView::UnaryNeg(e_a), sp());
    let e_abs = push_call(&mut t, "f64::abs", &[e_neg], sp());
    let e_sqrt = push_call(&mut t, "f64::sqrt", &[e_abs], sp());
    let e_bits = push_call(&mut t, "f32::to_bits", &[e_b], sp());
    let e_from = push_call(&mut t, "f32::from_bits", &[e_bits], sp());
    let _ = bits32;

    let (sls, sll) = t.pod.push_expr_list(&[e_sqrt, e_from]);
    let e_sinit = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: pt_sym,
            list_start: sls,
            list_len: sll,
        },
        sp(),
    );

    let e_vec_new = push_call(&mut t, "Vec::new", &[], sp());
    let e_v = t.pod.push_expr(ExprView::Var(v), sp());
    let e_push = push_call(&mut t, "Vec::push", &[e_v, e_a], sp());
    let (als, all) = t.pod.push_expr_list(&[e_b, e_from]);
    let e_arr_lit = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: als,
            list_len: all,
        },
        sp(),
    );
    let e_p = t.pod.push_expr(ExprView::Var(p), sp());
    let e_px = t.pod.push_expr(
        ExprView::FieldAccess {
            base: e_p,
            field: fx,
        },
        sp(),
    );
    // Use `a` twice to verify Copy scalar semantics.
    let e_cmp = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: e_px,
            rhs: e_a,
        },
        sp(),
    );
    let e_c_var = t.pod.push_expr(ExprView::Var(c), sp());

    add_test_fn(
        &mut t,
        "main",
        vec![],
        TypeId::F64,
        false,
        vec![
            (
                StmtView::Let {
                    name: a,
                    mutable: true,
                    ty: TypeId::F64,
                    init: e_f64,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: b,
                    mutable: false,
                    ty: TypeId::F32,
                    init: e_f32,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: c,
                    mutable: false,
                    ty: TypeId::F64,
                    init: e_add,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: neg_v,
                    mutable: false,
                    ty: TypeId::F64,
                    init: e_neg,
                },
                sp(),
            ),
            (
                StmtView::Assign {
                    target: a,
                    value: e_c_var,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: p,
                    mutable: false,
                    ty: pt_ty,
                    init: e_sinit,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: v,
                    mutable: true,
                    ty: TypeId::vec_of(TypeId::F64),
                    init: e_vec_new,
                },
                sp(),
            ),
            (StmtView::Expr(e_push), sp()),
            (
                StmtView::Let {
                    name: arr,
                    mutable: false,
                    ty: TypeId::array_of(TypeId::F32, 2),
                    init: e_arr_lit,
                },
                sp(),
            ),
            (
                StmtView::Print {
                    value: e_cmp,
                    newline: true,
                },
                sp(),
            ),
            (
                StmtView::Print {
                    value: e_a,
                    newline: true,
                },
                sp(),
            ),
            (StmtView::Return(e_a), sp()),
        ],
    );

    populate_ast_view_masks(&mut t);
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        rep.diagnostics.is_empty(),
        "expected no sema errors, got: {:?}",
        rep.diagnostics
    );
}

#[test]
fn test_a1_sema_rejects_float_mixing_unsigned_neg_and_bad_casts() {
    let mut t = AstTable::default();
    let f64_p = t.cold.intern_float(1.0f64.to_bits());
    let f32_p = t.cold.intern_float(2.0f32.to_bits() as u64);

    let e_f64 = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx: f64_p,
        },
        sp(),
    );
    let e_f32 = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx: f32_p,
        },
        sp(),
    );
    let e_i32 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let e_bool = t.pod.push_expr(ExprView::BoolLit(true), sp());

    // 1) f32 + f64 -> E0308
    let e_mix1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_f32,
            rhs: e_f64,
        },
        sp(),
    );
    // 2) i32 + f64 -> E0308
    let e_mix2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_i32,
            rhs: e_f64,
        },
        sp(),
    );
    // 3) f32 & f32 -> E0369
    let e_bit = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::BitAnd,
            lhs: e_f32,
            rhs: e_f32,
        },
        sp(),
    );
    // 4) -u32 -> E0600
    let u_sym = t.symbols.intern("u");
    let e_u = t.pod.push_expr(ExprView::Var(u_sym), sp());
    let e_neg_u = t.pod.push_expr(ExprView::UnaryNeg(e_u), sp());
    // 5) bool as f64 -> E0605
    let e_bad_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: e_bool,
            ty: TypeId::F64,
        },
        sp(),
    );
    // 6) Vec<f32>.push(f64) -> E0308
    let vf_sym = t.symbols.intern("vf");
    let e_vnew = push_call(&mut t, "Vec::new", &[], sp());
    let e_vf = t.pod.push_expr(ExprView::Var(vf_sym), sp());
    let e_bad_push = push_call(&mut t, "Vec::push", &[e_vf, e_f64], sp());
    // 7) Return f32 when signature expects f64 -> E0308
    let bad_let = t.symbols.intern("bad_let");

    add_test_fn(
        &mut t,
        "bad_fn",
        vec![(u_sym, TypeId::U32)],
        TypeId::F64,
        false,
        vec![
            (
                StmtView::Let {
                    name: bad_let,
                    mutable: false,
                    ty: TypeId::F32,
                    init: e_f64,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: vf_sym,
                    mutable: true,
                    ty: TypeId::vec_of(TypeId::F32),
                    init: e_vnew,
                },
                sp(),
            ),
            (StmtView::Expr(e_mix1), sp()),
            (StmtView::Expr(e_mix2), sp()),
            (StmtView::Expr(e_bit), sp()),
            (StmtView::Expr(e_neg_u), sp()),
            (StmtView::Expr(e_bad_cast), sp()),
            (StmtView::Expr(e_bad_push), sp()),
            (StmtView::Return(e_f32), sp()),
        ],
    );

    let rep = SemaAnalyzer::analyze(&t);
    let codes: Vec<&str> = rep.diagnostics.iter().map(|d| d.code).collect();
    assert!(codes.contains(&"E0308"), "missing E0308 in {:?}", codes);
    assert!(codes.contains(&"E0369"), "missing E0369 in {:?}", codes);
    assert!(codes.contains(&"E0600"), "missing E0600 in {:?}", codes);
    assert!(codes.contains(&"E0605"), "missing E0605 in {:?}", codes);
    assert!(
        rep.diagnostics.len() >= 8,
        "expected >= 8 diagnostics, got {:?}",
        rep.diagnostics
    );
}

#[test]
fn test_a1_sema_float_lit_preserves_borrow_view_mask_check() {
    let mut t = AstTable::default();
    let f64_p = t.cold.intern_float(0.5f64.to_bits());
    let s_sym = t.symbols.intern("BoxF");
    let f_val = t.symbols.intern("val");
    let sty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: s_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_val,
            ty: TypeId::F64,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });

    let self_sym = t.symbols.intern("self");
    let e_self = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let e_field = t.pod.push_expr(
        ExprView::FieldAccess {
            base: e_self,
            field: f_val,
        },
        sp(),
    );
    let e_lit = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx: f64_p,
        },
        sp(),
    );
    let e_neg = t.pod.push_expr(ExprView::UnaryNeg(e_lit), sp());
    let e_sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_field,
            rhs: e_neg,
        },
        sp(),
    );
    let (ss, sl) = t.pod.push_stmts(&[(StmtView::Return(e_sum), sp())]);
    let mname = t.symbols.intern("BoxF::get");
    t.functions.push(crate::core::pod_ast::FunctionDef {
        name: mname,
        name_span: sp(),
        params: vec![(self_sym, TypeId::ref_of_elem(sty, BorrowKind::Shared))],
        return_ty: TypeId::F64,
        is_generic: false,
        receiver_struct: Some(0),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    populate_ast_view_masks(&mut t);
    assert_eq!(t.functions[0].self_read_mask, 1);
    assert_eq!(t.functions[0].self_write_mask, 0);
    let rep = SemaAnalyzer::analyze(&t);
    assert!(rep.diagnostics.is_empty(), "got: {:?}", rep.diagnostics);
}
