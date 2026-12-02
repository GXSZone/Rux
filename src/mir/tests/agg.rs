use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, TypeId};
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn call(table: &mut AstTable, name: &str, args: &[ExprId]) -> ExprId {
    let sym = table.symbols.intern(name);
    let (ls, ll) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee: sym,
            list_start: ls,
            arg_count: ll,
        },
        sp(),
    )
}

fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let l = table.pod.push_expr(ExprView::StrLit(table.symbols.intern(lit)), sp());
    call(table, "String::from", &[l])
}

fn setup_nested_structs(t: &mut AstTable) -> (TypeId, TypeId) {
    let inner_name = t.symbols.intern("Inner");
    let outer_name = t.symbols.intern("Outer");
    let f_vals = t.symbols.intern("vals");
    let f_label = t.symbols.intern("label");
    let f_inner = t.symbols.intern("inner");
    let f_tag = t.symbols.intern("tag");

    t.structs.push(StructDef {
        name: inner_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_vals, ty: TypeId::VEC_I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_label, ty: TypeId::STRING, offset_bytes: 16, slot_index: 4, span: sp() },
        ],
        size_bytes: 32,
        align_bytes: 4,
        total_slots: 8,
        is_copy: false,
        span: sp(),
    });
    let inner_ty = TypeId::struct_type(0);

    t.structs.push(StructDef {
        name: outer_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_inner, ty: inner_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_tag, ty: TypeId::STRING, offset_bytes: 32, slot_index: 8, span: sp() },
        ],
        size_bytes: 48,
        align_bytes: 4,
        total_slots: 12,
        is_copy: false,
        span: sp(),
    });
    (inner_ty, TypeId::struct_type(1))
}

#[test]
fn test_nested_field_borrow_vec_and_str_view_args_and_outer_realloc_zero_leak() {
    let mut t = AstTable::default();
    let (_inner_ty, outer_ty) = setup_nested_structs(&mut t);
    let inner_name = t.symbols.intern("Inner");
    let outer_name = t.symbols.intern("Outer");
    let f_vals = t.symbols.intern("vals");
    let f_label = t.symbols.intern("label");
    let f_inner = t.symbols.intern("inner");
    let f_tag = t.symbols.intern("tag");

    // fn sum_inner_view(vals: &[i32], s: &str) -> i32
    let p_vals = t.symbols.intern("vals");
    let p_s = t.symbols.intern("s");
    let acc_s = t.symbols.intern("acc");
    let idx_s = t.symbols.intern("i");
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let p_vals_var = t.pod.push_expr(ExprView::Var(p_vals), sp());
    let p_s_var = t.pod.push_expr(ExprView::Var(p_s), sp());
    let acc_var = t.pod.push_expr(ExprView::Var(acc_s), sp());
    let idx_var = t.pod.push_expr(ExprView::Var(idx_s), sp());

    let v_len = call(&mut t, "Vec::len", &[p_vals_var]);
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: idx_var, rhs: v_len }, sp());
    let elem = t.pod.push_expr(ExprView::ArrayIndex { base: p_vals, index: idx_var }, sp());
    let acc_plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: elem }, sp());
    let idx_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: idx_var, rhs: c1 }, sp());
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::Assign { target: acc_s, value: acc_plus }, sp()),
        (StmtView::Assign { target: idx_s, value: idx_next }, sp()),
    ]);

    let s_len = t.pod.push_expr(ExprView::SliceLen(p_s_var), sp());
    let pfx_ab = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("ab")), sp());
    let sw = call(&mut t, "__rux_str_starts_with", &[p_s_var, pfx_ab]);
    let trimmed = call(&mut t, "__rux_str_trim", &[p_s_var]);
    let trim_len = t.pod.push_expr(ExprView::SliceLen(trimmed), sp());
    let ret_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: s_len }, sp());
    let ret_2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: ret_1, rhs: sw }, sp());
    let ret_sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: ret_2, rhs: trim_len }, sp());

    let (vs, vl) = t.pod.push_stmts(&[
        (StmtView::Let { name: acc_s, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::Let { name: idx_s, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::While { cond, body_start: ws, body_len: wl }, sp()),
        (StmtView::Return(ret_sum), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("sum_inner_view"),
        name_span: sp(),
        params: vec![(p_vals, TypeId::VEC_I32), (p_s, TypeId::STR)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: vs,
        stmt_len: vl,
        span: sp(),
    });
    t.set_fn_param_borrows(0, vec![Some(BorrowKind::Shared), Some(BorrowKind::Shared)]);

    // main(): build o with inner.vals=[1..12], inner.label="abc ", call sum_inner_view(&o.inner.vals, &o.inner.label),
    // also call via rebound `let rv = &o.inner.vals; let rs = &o.inner.label;`, then push(100) to o.inner.vals.
    let v_sym = t.symbols.intern("v");
    let o_sym = t.symbols.intern("o");
    let rv_sym = t.symbols.intern("rv");
    let rs_sym = t.symbols.intern("rs");
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let rv_var = t.pod.push_expr(ExprView::Var(rv_sym), sp());
    let rs_var = t.pod.push_expr(ExprView::Var(rs_sym), sp());

    let mut main_stmts = vec![
        (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: call(&mut t, "Vec::new", &[]) }, sp()),
    ];
    for n in 1..=12 {
        let lit = t.pod.push_expr(ExprView::IntLit(n), sp());
        main_stmts.push((StmtView::Expr(call(&mut t, "Vec::push", &[v_var, lit])), sp()));
    }
    let lbl_init = str_from(&mut t, "abc ");
    let tag_init = str_from(&mut t, "outer");
    let (il, ill) = t.pod.push_expr_list(&[v_var, lbl_init]);
    let inner_init = t.pod.push_expr(ExprView::StructInit { struct_name: inner_name, list_start: il, list_len: ill }, sp());
    let (ol, oll) = t.pod.push_expr_list(&[inner_init, tag_init]);
    let outer_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: ol, list_len: oll }, sp());

    let b_inner = t.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o_sym, field: f_inner }, sp());
    let b_vals = t.pod.push_expr(ExprView::FieldAccess { base: b_inner, field: f_vals }, sp());
    let b_label = t.pod.push_expr(ExprView::FieldAccess { base: b_inner, field: f_label }, sp());

    let v1_sym = t.symbols.intern("v1_res");
    let v2_sym = t.symbols.intern("v2_res");
    let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let view1 = call(&mut t, "sum_inner_view", &[b_vals, b_label]);
    let view2 = call(&mut t, "sum_inner_view", &[rv_var, rs_var]);
    let o_inner = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_inner }, sp());
    let o_inner_vals = t.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_vals }, sp());
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
    let push_100 = call(&mut t, "Vec::push", &[o_inner_vals, c100]);
    let len_after = call(&mut t, "Vec::len", &[o_inner_vals]);
    let o_tag = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_tag }, sp());
    let tag_len = call(&mut t, "String::len", &[o_tag]);

    let s_a = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: v1_var, rhs: v2_var }, sp());
    let s_b = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s_a, rhs: len_after }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s_b, rhs: tag_len }, sp());

    main_stmts.extend([
        (StmtView::Let { name: o_sym, mutable: true, ty: outer_ty, init: outer_init }, sp()),
        (StmtView::Let { name: rv_sym, mutable: false, ty: TypeId::UNKNOWN, init: b_vals }, sp()),
        (StmtView::Let { name: rs_sym, mutable: false, ty: TypeId::STR, init: b_label }, sp()),
        (StmtView::Let { name: v1_sym, mutable: false, ty: TypeId::I32, init: view1 }, sp()),
        (StmtView::Let { name: v2_sym, mutable: false, ty: TypeId::I32, init: view2 }, sp()),
        (StmtView::Expr(push_100), sp()),
        (StmtView::Return(total), sp()),
    ]);
    let (ms, ml) = t.pod.push_stmts(&main_stmts);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    // sum(1..=12)=78 + len("abc ")=4 + starts_with("ab")=1 + trim("abc ").len()=3 => 86 per call.
    // 86 + 86 + 13 + 5 = 190
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("nested view exec failed");
        assert_eq!(ret, 190);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_str_only_param_handles_literal_borrow_var_and_nested_field_zero_leak() {
    let mut t = AstTable::default();
    let (_inner_ty, outer_ty) = setup_nested_structs(&mut t);
    let inner_name = t.symbols.intern("Inner");
    let outer_name = t.symbols.intern("Outer");
    let f_inner = t.symbols.intern("inner");
    let f_label = t.symbols.intern("label");
    let f_tag = t.symbols.intern("tag");

    // fn measure_str(s: &str) -> i32
    let p_s = t.symbols.intern("s");
    let p_s_var = t.pod.push_expr(ExprView::Var(p_s), sp());
    let s_len = t.pod.push_expr(ExprView::SliceLen(p_s_var), sp());
    let pfx_hi = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hi")), sp());
    let sw = call(&mut t, "__rux_str_starts_with", &[p_s_var, pfx_hi]);
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let trimmed = call(&mut t, "__rux_str_trim", &[p_s_var]);
    let t_len = t.pod.push_expr(ExprView::SliceLen(trimmed), sp());
    let m1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: s_len, rhs: c100 }, sp());
    let m2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: sw, rhs: c10 }, sp());
    let m12 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: m1, rhs: m2 }, sp());
    let res = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: m12, rhs: t_len }, sp());
    let (fs, fl) = t.pod.push_stmts(&[(StmtView::Return(res), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("measure_str"),
        name_span: sp(),
        params: vec![(p_s, TypeId::STR)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });
    t.set_fn_param_borrows(0, vec![Some(BorrowKind::Shared)]);

    let o_sym = t.symbols.intern("o");
    let sl_sym = t.symbols.intern("sl");
    let r_sym = t.symbols.intern("r");
    let v_init = call(&mut t, "Vec::new", &[]);
    let lbl_init = str_from(&mut t, "hi ");
    let tag_init = str_from(&mut t, "ok");
    let sl_init = str_from(&mut t, "hi there");
    let (il, ill) = t.pod.push_expr_list(&[v_init, lbl_init]);
    let inner_init = t.pod.push_expr(ExprView::StructInit { struct_name: inner_name, list_start: il, list_len: ill }, sp());
    let (ol, oll) = t.pod.push_expr_list(&[inner_init, tag_init]);
    let outer_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: ol, list_len: oll }, sp());

    let lit_arg = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hi ")), sp());
    let b_sl = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: sl_sym }, sp());
    let b_tag = t.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o_sym, field: f_tag }, sp());
    let b_inner = t.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o_sym, field: f_inner }, sp());
    let b_label = t.pod.push_expr(ExprView::FieldAccess { base: b_inner, field: f_label }, sp());
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());

    let c_lit = call(&mut t, "measure_str", &[lit_arg]); // 3*100 + 1*10 + 2 = 312
    let c_sl = call(&mut t, "measure_str", &[b_sl]); // 8*100 + 1*10 + 8 = 818
    let c_tag = call(&mut t, "measure_str", &[b_tag]); // 2*100 + 0*10 + 2 = 202
    let c_lbl = call(&mut t, "measure_str", &[b_label]); // 3*100 + 1*10 + 2 = 312
    let c_r = call(&mut t, "measure_str", &[r_var]); // 312

    let mut acc_e = c_lit;
    for term in [c_sl, c_tag, c_lbl, c_r] {
        acc_e = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_e, rhs: term }, sp());
    }

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: o_sym, mutable: false, ty: outer_ty, init: outer_init }, sp()),
        (StmtView::Let { name: sl_sym, mutable: false, ty: TypeId::STRING, init: sl_init }, sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::STR, init: b_label }, sp()),
        (StmtView::Return(acc_e), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("str-only view exec failed");
        assert_eq!(ret, 312 + 818 + 202 + 312 + 312);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}
