use crate::core::cold_meta::{CrateAttrOp, Const64Kind};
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
    let f64_p = t.cold.intern_const64(Const64Kind::Float, 2.5f64.to_bits());
    let f32_p = t.cold.intern_const64(Const64Kind::Float, 1.5f32.to_bits() as u64);
    let bits32 = t.cold.intern_const64(Const64Kind::Float, 0x3F80_0000u64);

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
    let f64_p = t.cold.intern_const64(Const64Kind::Float, 1.0f64.to_bits());
    let f32_p = t.cold.intern_const64(Const64Kind::Float, 2.0f32.to_bits() as u64);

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
    let f64_p = t.cold.intern_const64(Const64Kind::Float, 0.5f64.to_bits());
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

#[test]
fn test_a3_sema_int64_literals_ops_casts_and_non_copy_atomic() {
    use crate::core::pod_ast::FunctionDef;
    let mut t = AstTable::default();
    let p_wide = t.cold.intern_const64(Const64Kind::Int, 0x1_0000_0005);
    let p_u64 = t.cold.intern_const64(Const64Kind::Int, u64::MAX - 5);
    let x = t.symbols.intern("x");
    let y = t.symbols.intern("y");
    let z = t.symbols.intern("z");
    let a1 = t.symbols.intern("a1");
    let a2 = t.symbols.intern("a2");
    let a3 = t.symbols.intern("a3");

    let e_lit64 = t.pod.push_expr(ExprView::Int64Lit { is_unsigned: false, pool_idx: p_wide }, sp());
    let e_litu64 = t.pod.push_expr(ExprView::Int64Lit { is_unsigned: true, pool_idx: p_u64 }, sp());
    let vx = t.pod.push_expr(ExprView::Var(x), sp());
    let e_cast_u = t.pod.push_expr(ExprView::Cast { expr: vx, ty: TypeId::USIZE }, sp());
    let vy = t.pod.push_expr(ExprView::Var(y), sp());
    let e_add = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_cast_u, rhs: vy }, sp());

    let new_i32 = t.symbols.intern("AtomicI32::new");
    let e_zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let (ls0, lc0) = t.pod.push_expr_list(&[e_zero]);
    let e_anew = t.pod.push_expr(ExprView::Call { callee: new_i32, list_start: ls0, arg_count: lc0 }, sp());
    let e_va1 = t.pod.push_expr(ExprView::Var(a1), sp());
    let e_va1_again = t.pod.push_expr(ExprView::Var(a1), sp());

    let (ss, sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: x, mutable: false, ty: TypeId::I64, init: e_lit64 }, sp()),
        (StmtView::Let { name: y, mutable: false, ty: TypeId::USIZE, init: e_litu64 }, sp()),
        (StmtView::Let { name: z, mutable: false, ty: TypeId::USIZE, init: e_add }, sp()),
        (StmtView::Let { name: a1, mutable: false, ty: TypeId::UNKNOWN, init: e_anew }, sp()),
        (StmtView::Let { name: a2, mutable: false, ty: TypeId::ATOMIC_I32, init: e_va1 }, sp()),
        (StmtView::Let { name: a3, mutable: false, ty: TypeId::ATOMIC_I32, init: e_va1_again }, sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Atomic* must be non-Copy and fail move check on second use, got: {:?}",
        rep.diagnostics
    );
    assert!(
        !rep.diagnostics.iter().any(|d| d.code == "E0308" || d.code == "E0605"),
        "Valid 64-bit casts and arithmetic should not error: {:?}",
        rep.diagnostics
    );
}

#[test]
fn test_a3_sema_atomic_interior_mutability_ordering_and_ptr_guards() {
    use crate::core::pod_ast::FunctionDef;
    let mut t = AstTable::default();
    let atom = t.symbols.intern("atom");
    let aptr = t.symbols.intern("aptr");
    let p_var = t.symbols.intern("p");

    let e_zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let e_one = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_ord_acq = {
        let code = t.pod.push_expr(ExprView::IntLit(1), sp());
        t.pod.push_expr(ExprView::Cast { expr: code, ty: TypeId::ORDERING }, sp())
    };
    let e_ord_rel = {
        let code = t.pod.push_expr(ExprView::IntLit(2), sp());
        t.pod.push_expr(ExprView::Cast { expr: code, ty: TypeId::ORDERING }, sp())
    };
    let e_ord_seq = {
        let code = t.pod.push_expr(ExprView::IntLit(4), sp());
        t.pod.push_expr(ExprView::Cast { expr: code, ty: TypeId::ORDERING }, sp())
    };

    let c_new = t.symbols.intern("AtomicI32::new");
    let c_store = t.symbols.intern("AtomicI32::store");
    let c_load = t.symbols.intern("AtomicI32::load");
    let c_fadd = t.symbols.intern("AtomicI32::fetch_add");
    let c_ptr_null = t.symbols.intern("core::ptr::null_mut");
    let c_aptr_new = t.symbols.intern("AtomicPtr::new");
    let c_aptr_fadd = t.symbols.intern("AtomicPtr::fetch_add");

    let (ls_new, lc_new) = t.pod.push_expr_list(&[e_zero]);
    let init_atom = t.pod.push_expr(ExprView::Call { callee: c_new, list_start: ls_new, arg_count: lc_new }, sp());
    let ref_atom = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: atom }, sp());

    // Valid &self interior mutability writes on immutable `let atom`
    let (ls_st, lc_st) = t.pod.push_expr_list(&[ref_atom, e_one, e_ord_rel]);
    let call_st_ok = t.pod.push_expr(ExprView::Call { callee: c_store, list_start: ls_st, arg_count: lc_st }, sp());
    let (ls_fa, lc_fa) = t.pod.push_expr_list(&[ref_atom, e_one, e_ord_seq]);
    let call_fa_ok = t.pod.push_expr(ExprView::Call { callee: c_fadd, list_start: ls_fa, arg_count: lc_fa }, sp());

    // Invalid: load(Release) & store(Acquire)
    let (ls_bad_ld, lc_bad_ld) = t.pod.push_expr_list(&[ref_atom, e_ord_rel]);
    let call_bad_ld = t.pod.push_expr(ExprView::Call { callee: c_load, list_start: ls_bad_ld, arg_count: lc_bad_ld }, sp());
    let (ls_bad_st, lc_bad_st) = t.pod.push_expr_list(&[ref_atom, e_one, e_ord_acq]);
    let call_bad_st = t.pod.push_expr(ExprView::Call { callee: c_store, list_start: ls_bad_st, arg_count: lc_bad_st }, sp());

    // Invalid: AtomicPtr::fetch_add
    let (ls_pn, lc_pn) = t.pod.push_expr_list(&[]);
    let call_null = t.pod.push_expr(ExprView::Call { callee: c_ptr_null, list_start: ls_pn, arg_count: lc_pn }, sp());
    let vp = t.pod.push_expr(ExprView::Var(p_var), sp());
    let (ls_apn, lc_apn) = t.pod.push_expr_list(&[vp]);
    let init_aptr = t.pod.push_expr(ExprView::Call { callee: c_aptr_new, list_start: ls_apn, arg_count: lc_apn }, sp());
    let ref_aptr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: aptr }, sp());
    let (ls_bad_pa, lc_bad_pa) = t.pod.push_expr_list(&[ref_aptr, e_one, e_ord_seq]);
    let call_bad_pa = t.pod.push_expr(ExprView::Call { callee: c_aptr_fadd, list_start: ls_bad_pa, arg_count: lc_bad_pa }, sp());

    let (ss, sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: atom, mutable: false, ty: TypeId::ATOMIC_I32, init: init_atom }, sp()),
        (StmtView::Expr(call_st_ok), sp()),
        (StmtView::Expr(call_fa_ok), sp()),
        (StmtView::Expr(call_bad_ld), sp()),
        (StmtView::Expr(call_bad_st), sp()),
        (StmtView::Let { name: p_var, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: call_null }, sp()),
        (StmtView::Let { name: aptr, mutable: false, ty: TypeId::atomic_ptr_of(TypeId::I32), init: init_aptr }, sp()),
        (StmtView::Expr(call_bad_pa), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        !rep.diagnostics.iter().any(|d| d.code == "E0596"),
        "Atomics allow interior mutability through `&self`, got E0596: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().filter(|d| d.code == "E0308").count() >= 2,
        "Expected E0308 for invalid load/store Ordering, got: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0599"),
        "Expected E0599 for AtomicPtr::fetch_add, got: {:?}",
        rep.diagnostics
    );
}

#[test]
fn test_a3_sema_inline_asm_e0133_and_operand_mutability() {
    use crate::core::cold_meta::{AsmDir, AsmOperand, AsmOptions, InlineAsmSpec};
    use crate::core::pod_ast::FunctionDef;
    let mut t = AstTable::default();
    let imut_v = t.symbols.intern("imut_v");
    let mut_v = t.symbols.intern("mut_v");
    let e_zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let e_imut = t.pod.push_expr(ExprView::Var(imut_v), sp());
    let e_mut = t.pod.push_expr(ExprView::Var(mut_v), sp());

    let asm_safe_idx = t.cold.push_inline_asm(InlineAsmSpec {
        template: "mov $0, $1".to_string(),
        operands: vec![
            AsmOperand { dir: AsmDir::Out, fixed_reg: None, expr: e_mut, out_target: Some(mut_v) },
            AsmOperand { dir: AsmDir::In, fixed_reg: None, expr: e_imut, out_target: None },
        ],
        options: AsmOptions::default(),
    });
    let e_asm_outside = t.pod.push_expr(ExprView::InlineAsm(asm_safe_idx), sp());

    let asm_immut_out = t.cold.push_inline_asm(InlineAsmSpec {
        template: "mov $0, #1".to_string(),
        operands: vec![AsmOperand {
            dir: AsmDir::Out,
            fixed_reg: None,
            expr: e_imut,
            out_target: Some(imut_v),
        }],
        options: AsmOptions::default(),
    });
    let e_asm_bad_out = t.pod.push_expr(ExprView::InlineAsm(asm_immut_out), sp());
    let e_asm_in_unsafe = t.pod.push_expr(ExprView::UnsafeBlock(e_asm_bad_out), sp());
    let e_asm_ok_unsafe = t.pod.push_expr(ExprView::UnsafeBlock(e_asm_outside), sp());

    let (ss, sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: imut_v, mutable: false, ty: TypeId::I64, init: e_zero }, sp()),
        (StmtView::Let { name: mut_v, mutable: true, ty: TypeId::I64, init: e_zero }, sp()),
        (StmtView::Expr(e_asm_outside), sp()),
        (StmtView::Expr(e_asm_in_unsafe), sp()),
        (StmtView::Expr(e_asm_ok_unsafe), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0133"),
        "asm! outside unsafe must report E0133: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| matches!(d.code, "E0384" | "E0596")),
        "asm! out(reg) immutable var must report E0384/E0596: {:?}",
        rep.diagnostics
    );
    assert_eq!(rep.diagnostics.len(), 2, "Expected exactly E0133 and E0384/E0596, got: {:?}", rep.diagnostics);
}

#[test]
fn test_a5_sema_transmute_e0133_e0512_and_valid_same_size() {
    use crate::core::pod_ast::FunctionDef;
    let mut t = AstTable::default();
    let pair16 = t.symbols.intern("Pair16");
    let fa = t.symbols.intern("a");
    let fb = t.symbols.intern("b");
    let pair_ty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: pair16,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: fa, ty: TypeId::U16, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: fb, ty: TypeId::U16, offset_bytes: 2, slot_index: 0, span: sp() },
        ],
        size_bytes: 4,
        align_bytes: 2,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });
    let empty_sym = t.symbols.intern("EmptyZst");
    let empty_ty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: empty_sym,
        name_span: sp(),
        fields: Vec::new(),
        size_bytes: 0,
        align_bytes: 1,
        total_slots: 0,
        is_copy: true,
        span: sp(),
    });

    let vf = t.symbols.intern("vf");
    let vd = t.symbols.intern("vd");
    let varr = t.symbols.intern("varr");
    let vptr = t.symbols.intern("vptr");
    let vpair = t.symbols.intern("vpair");
    let vempty = t.symbols.intern("vempty");
    let vunk = t.symbols.intern("vunk");

    let e_vf = t.pod.push_expr(ExprView::Var(vf), sp());
    let e_vd = t.pod.push_expr(ExprView::Var(vd), sp());
    let e_varr = t.pod.push_expr(ExprView::Var(varr), sp());
    let e_vptr = t.pod.push_expr(ExprView::Var(vptr), sp());
    let e_vpair = t.pod.push_expr(ExprView::Var(vpair), sp());
    let e_vempty = t.pod.push_expr(ExprView::Var(vempty), sp());
    let e_vunk = t.pod.push_expr(ExprView::Var(vunk), sp());

    let e_f32_lit = t.pod.push_expr(ExprView::FloatLit { is_f64: false, pool_idx: t.cold.intern_const64(Const64Kind::Float, 1.5f32.to_bits() as u64) }, sp());
    let e_f64_lit = t.pod.push_expr(ExprView::FloatLit { is_f64: true, pool_idx: t.cold.intern_const64(Const64Kind::Float, 2.5f64.to_bits()) }, sp());
    let e_1_lit = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_u8 = t.pod.push_expr(ExprView::Cast { expr: e_1_lit, ty: TypeId::U8 }, sp());
    let (al_s, al_l) = t.pod.push_expr_list(&[e_u8, e_u8, e_u8, e_u8]);
    let e_arr_init = t.pod.push_expr(ExprView::ArrayLit { list_start: al_s, list_len: al_l }, sp());
    let e_null = push_call(&mut t, "core::ptr::null", &[], sp());
    let e_3_lit = t.pod.push_expr(ExprView::IntLit(3), sp());
    let e_u16 = t.pod.push_expr(ExprView::Cast { expr: e_3_lit, ty: TypeId::U16 }, sp());
    let (ps, pl) = t.pod.push_expr_list(&[e_u16, e_u16]);
    let e_pair_init = t.pod.push_expr(ExprView::StructInit { struct_name: pair16, list_start: ps, list_len: pl }, sp());
    let (es, el) = t.pod.push_expr_list(&[]);
    let e_empty_init = t.pod.push_expr(ExprView::StructInit { struct_name: empty_sym, list_start: es, list_len: el }, sp());
    let e_zero = t.pod.push_expr(ExprView::IntLit(0), sp());

    let tm_safe_e0133 = t.pod.push_expr(ExprView::Transmute { expr: e_vf, target_ty: TypeId::U32 }, sp());
    let r_1 = t.pod.push_expr(ExprView::Transmute { expr: e_vf, target_ty: TypeId::U32 }, sp());
    let tm_ok_1 = t.pod.push_expr(ExprView::UnsafeBlock(r_1), sp());
    let r_2 = t.pod.push_expr(ExprView::Transmute { expr: e_vd, target_ty: TypeId::I64 }, sp());
    let tm_ok_2 = t.pod.push_expr(ExprView::UnsafeBlock(r_2), sp());
    let r_3 = t.pod.push_expr(ExprView::Transmute { expr: e_varr, target_ty: TypeId::U32 }, sp());
    let tm_ok_3 = t.pod.push_expr(ExprView::UnsafeBlock(r_3), sp());
    let r_4 = t.pod.push_expr(ExprView::Transmute { expr: e_vptr, target_ty: TypeId::USIZE }, sp());
    let tm_ok_4 = t.pod.push_expr(ExprView::UnsafeBlock(r_4), sp());
    let r_5 = t.pod.push_expr(ExprView::Transmute { expr: e_vpair, target_ty: TypeId::U32 }, sp());
    let tm_ok_5 = t.pod.push_expr(ExprView::UnsafeBlock(r_5), sp());
    let r_6 = t.pod.push_expr(ExprView::Transmute { expr: e_vempty, target_ty: TypeId::UNIT }, sp());
    let tm_ok_6 = t.pod.push_expr(ExprView::UnsafeBlock(r_6), sp());

    let b_1 = t.pod.push_expr(ExprView::Transmute { expr: e_vf, target_ty: TypeId::U64 }, sp());
    let tm_bad_sz1 = t.pod.push_expr(ExprView::UnsafeBlock(b_1), sp());
    let b_2 = t.pod.push_expr(ExprView::Transmute { expr: e_vpair, target_ty: TypeId::U64 }, sp());
    let tm_bad_sz2 = t.pod.push_expr(ExprView::UnsafeBlock(b_2), sp());
    let b_3 = t.pod.push_expr(ExprView::Transmute { expr: e_vunk, target_ty: TypeId::GENERIC_T }, sp());
    let tm_bad_unk = t.pod.push_expr(ExprView::UnsafeBlock(b_3), sp());

    let (ss, sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: vf, mutable: false, ty: TypeId::F32, init: e_f32_lit }, sp()),
        (StmtView::Let { name: vd, mutable: false, ty: TypeId::F64, init: e_f64_lit }, sp()),
        (StmtView::Let { name: varr, mutable: false, ty: TypeId::array_of(TypeId::U8, 4), init: e_arr_init }, sp()),
        (StmtView::Let { name: vptr, mutable: false, ty: TypeId::raw_ptr_of(TypeId::U8, false), init: e_null }, sp()),
        (StmtView::Let { name: vpair, mutable: false, ty: pair_ty, init: e_pair_init }, sp()),
        (StmtView::Let { name: vempty, mutable: false, ty: empty_ty, init: e_empty_init }, sp()),
        (StmtView::Let { name: vunk, mutable: false, ty: TypeId::UNKNOWN, init: e_zero }, sp()),
        (StmtView::Expr(tm_safe_e0133), sp()),
        (StmtView::Expr(tm_ok_1), sp()),
        (StmtView::Expr(tm_ok_2), sp()),
        (StmtView::Expr(tm_ok_3), sp()),
        (StmtView::Expr(tm_ok_4), sp()),
        (StmtView::Expr(tm_ok_5), sp()),
        (StmtView::Expr(tm_ok_6), sp()),
        (StmtView::Expr(tm_bad_sz1), sp()),
        (StmtView::Expr(tm_bad_sz2), sp()),
        (StmtView::Expr(tm_bad_unk), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    let rep = SemaAnalyzer::analyze(&t);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0133").count(), 1, "{:?}", rep.diagnostics);
    let e0512: Vec<_> = rep.diagnostics.iter().filter(|d| d.code == "E0512").collect();
    assert_eq!(e0512.len(), 3, "Expected 3 E0512 diagnostics: {:?}", rep.diagnostics);
    assert!(e0512.iter().all(|d| d.message.contains("transmute called with types of different sizes")), "{:?}", e0512);
    assert_eq!(rep.diagnostics.len(), 4, "No unexpected diagnostics allowed: {:?}", rep.diagnostics);
}

#[test]
fn test_a5_sema_intrinsics_unsafe_never_covariance_and_lang_items() {
    use crate::core::cold_meta::LangItem;
    use crate::core::pod_ast::{TraitDef, TraitImplDef};
    let mut t = AstTable::default();
    let add_trait = t.symbols.intern("Add");
    let add_method = t.symbols.intern("add");
    let num_sym = t.symbols.intern("Num");
    let num_ty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: num_sym,
        name_span: sp(),
        fields: vec![StructFieldDef { name: t.symbols.intern("v"), ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });
    t.traits.push(TraitDef {
        name: add_trait,
        name_span: sp(),
        required_methods: vec![add_method],
        span: sp(),
    });
    t.trait_impls.push(TraitImplDef {
        trait_name: add_trait,
        struct_name: num_sym,
        implemented_methods: vec![add_method],
        span: sp(),
    });
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Add, add_trait));
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::ManuallyDrop, num_sym));

    let p_src = t.symbols.intern("p_src");
    let p_dst = t.symbols.intern("p_dst");
    let x = t.symbols.intern("x");
    let b = t.symbols.intern("b");
    let e_null = push_call(&mut t, "core::ptr::null", &[], sp());
    let e_null_mut = push_call(&mut t, "core::ptr::null_mut", &[], sp());
    let e_ps = t.pod.push_expr(ExprView::Var(p_src), sp());
    let e_pd = t.pod.push_expr(ExprView::Var(p_dst), sp());
    let e_x = t.pod.push_expr(ExprView::Var(x), sp());
    let e_b = t.pod.push_expr(ExprView::Var(b), sp());
    let e_1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let e_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let e_f64 = t.pod.push_expr(ExprView::FloatLit { is_f64: true, pool_idx: t.cold.intern_const64(Const64Kind::Float, 3.0f64.to_bits()) }, sp());

    let c_copy_bad = push_call(&mut t, "intrinsic::copy_nonoverlapping", &[e_ps, e_pd, e_1], sp());
    let c_copy_ov_bad = push_call(&mut t, "intrinsic::copy", &[e_ps, e_pd, e_1], sp());
    let c_wb_bad = push_call(&mut t, "intrinsic::write_bytes", &[e_pd, e_1, e_2], sp());
    let c_abort_bad = push_call(&mut t, "intrinsic::abort", &[], sp());

    let c_ctlz = push_call(&mut t, "intrinsic::ctlz", &[e_x], sp());
    let c_cttz = push_call(&mut t, "intrinsic::cttz", &[e_x], sp());
    let c_ctpop = push_call(&mut t, "intrinsic::ctpop", &[e_x], sp());
    let c_bswap = push_call(&mut t, "intrinsic::bswap", &[e_x], sp());
    let c_rol = push_call(&mut t, "intrinsic::rol", &[e_x, e_2], sp());
    let c_ror = push_call(&mut t, "intrinsic::ror", &[e_x, e_2], sp());
    let c_likely = push_call(&mut t, "intrinsic::likely", &[e_b], sp());
    let c_unlikely = push_call(&mut t, "intrinsic::unlikely", &[e_b], sp());
    let c_bb = push_call(&mut t, "intrinsic::black_box", &[e_x], sp());
    let e_nd_arg = t.pod.push_expr(ExprView::Cast { expr: e_1, ty: num_ty }, sp());
    let c_nd = push_call(&mut t, "intrinsic::needs_drop", &[e_nd_arg], sp());

    let c_abort_raw = push_call(&mut t, "intrinsic::abort", &[], sp());
    let c_abort_unsafe = t.pod.push_expr(ExprView::UnsafeBlock(c_abort_raw), sp());
    let c_copy_raw = push_call(&mut t, "intrinsic::copy_nonoverlapping", &[e_ps, e_pd, e_1], sp());
    let c_copy_unsafe = t.pod.push_expr(ExprView::UnsafeBlock(c_copy_raw), sp());
    let e_if_never_f64 = t.pod.push_expr(
        ExprView::If { cond: e_b, then_expr: e_f64, else_expr: c_abort_unsafe, has_else: true },
        sp(),
    );
    let e_if_never_ptr = t.pod.push_expr(
        ExprView::If { cond: e_b, then_expr: e_ps, else_expr: c_abort_unsafe, has_else: true },
        sp(),
    );
    let _ = num_ty;
    let stmts = vec![
        (StmtView::Let { name: p_src, mutable: false, ty: TypeId::raw_ptr_of(TypeId::U8, false), init: e_null }, sp()),
        (StmtView::Let { name: p_dst, mutable: false, ty: TypeId::raw_ptr_of(TypeId::U8, true), init: e_null_mut }, sp()),
        (StmtView::Let { name: x, mutable: false, ty: TypeId::U32, init: e_1 }, sp()),
        (StmtView::Let { name: b, mutable: false, ty: TypeId::BOOL, init: e_true }, sp()),
        (StmtView::Expr(c_copy_bad), sp()),
        (StmtView::Expr(c_copy_ov_bad), sp()),
        (StmtView::Expr(c_wb_bad), sp()),
        (StmtView::Expr(c_abort_bad), sp()),
        (StmtView::Expr(c_ctlz), sp()),
        (StmtView::Expr(c_cttz), sp()),
        (StmtView::Expr(c_ctpop), sp()),
        (StmtView::Expr(c_bswap), sp()),
        (StmtView::Expr(c_rol), sp()),
        (StmtView::Expr(c_ror), sp()),
        (StmtView::Expr(c_likely), sp()),
        (StmtView::Expr(c_unlikely), sp()),
        (StmtView::Expr(c_bb), sp()),
        (StmtView::Expr(c_nd), sp()),
        (StmtView::Expr(c_copy_unsafe), sp()),
        (StmtView::Let { name: t.symbols.intern("nf"), mutable: false, ty: TypeId::F64, init: e_if_never_f64 }, sp()),
        (StmtView::Let { name: t.symbols.intern("np"), mutable: false, ty: TypeId::raw_ptr_of(TypeId::U8, false), init: e_if_never_ptr }, sp()),
    ];
    add_test_fn(&mut t, "main", Vec::new(), TypeId::UNIT, false, stmts);
    let rep = SemaAnalyzer::analyze(&t);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0133").count(), 4, "{:?}", rep.diagnostics);
    assert_eq!(rep.diagnostics.len(), 4, "Safe intrinsics, NEVER covariance, and #[lang] must emit 0 false positives: {:?}", rep.diagnostics);
}
