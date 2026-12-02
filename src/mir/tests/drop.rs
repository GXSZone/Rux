use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, MatchArm, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BorrowKind, ExprId, OptLevel, Span, TypeId};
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

fn assert_o0_eq_o2(table: &AstTable, args: &[i32]) -> (i32, String, crate::mir::HeapAudit) {
    let m0 = MirLowerer::lower_module(table, OptLevel::O0);
    let m2 = MirLowerer::lower_module(table, OptLevel::O2);
    let r0 = MirVm::execute_audited(&m0, args).unwrap();
    let r2 = MirVm::execute_audited(&m2, args).unwrap();
    assert_eq!(r0.0, r2.0, "O0 vs O2 return value mismatch");
    assert_eq!(r0.1, r2.1, "O0 vs O2 stdout mismatch");
    assert_eq!(r0.2.live_allocs, r2.2.live_allocs, "O0 vs O2 live_allocs mismatch");
    assert_eq!(r0.2.live_bytes, r2.2.live_bytes, "O0 vs O2 live_bytes mismatch");
    r2
}

#[test]
fn test_user_drop_lifo_reassignment_early_return_and_nested_vec_zero_leak() {
    let mut t = AstTable::default();
    let inner_name = t.symbols.intern("Inner");
    let outer_name = t.symbols.intern("Outer");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let f_tag = t.symbols.intern("tag");
    let f_inner = t.symbols.intern("inner");
    let vec_i32 = TypeId::VEC_I32;

    // Inner: { id: i32 (slot 0), buf: Vec<i32> (slots 1..5) }, total 5 slots
    t.structs.push(StructDef {
        name: inner_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f_id,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f_buf,
                ty: vec_i32,
                offset_bytes: 4,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(0, true);

    // Outer: { tag: i32 (slot 0), inner: Inner (slots 1..6) }, total 6 slots
    t.structs.push(StructDef {
        name: outer_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f_tag,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f_inner,
                ty: TypeId::struct_type(0),
                offset_bytes: 4,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(1, true);

    // Inner::drop(&mut self) { print("I"); println(self.id); }
    let self_sym = t.symbols.intern("self");
    let lbl_i = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("I:")), sp());
    let self_var_i = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let acc_id = t.pod.push_expr(
        ExprView::FieldAccess {
            base: self_var_i,
            field: f_id,
        },
        sp(),
    );
    let (ds0, dl0) = t.pod.push_stmts(&[
        (StmtView::Print { value: lbl_i, newline: false }, sp()),
        (StmtView::Print { value: acc_id, newline: true }, sp()),
    ]);
    let inner_drop_fn = t.symbols.intern("Inner::drop");
    t.functions.push(FunctionDef {
        name: inner_drop_fn,
        name_span: sp(),
        params: vec![(self_sym, TypeId::struct_type(0))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(0),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ds0,
        stmt_len: dl0,
        span: sp(),
    });

    // Outer::drop(&mut self) { print("O:"); println(self.tag); }
    let lbl_o = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("O:")), sp());
    let self_var_o = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let acc_tag = t.pod.push_expr(
        ExprView::FieldAccess {
            base: self_var_o,
            field: f_tag,
        },
        sp(),
    );
    let (ds1, dl1) = t.pod.push_stmts(&[
        (StmtView::Print { value: lbl_o, newline: false }, sp()),
        (StmtView::Print { value: acc_tag, newline: true }, sp()),
    ]);
    let outer_drop_fn = t.symbols.intern("Outer::drop");
    t.functions.push(FunctionDef {
        name: outer_drop_fn,
        name_span: sp(),
        params: vec![(self_sym, TypeId::struct_type(1))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(1),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ds1,
        stmt_len: dl1,
        span: sp(),
    });

    // Helper constructor: make_outer(tag, id) -> Outer
    let p_tag = t.symbols.intern("ptag");
    let p_id = t.symbols.intern("pid");
    let v_sym = t.symbols.intern("v");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let pid_var = t.pod.push_expr(ExprView::Var(p_id), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, pid_var]);
    let (il, ill) = t.pod.push_expr_list(&[pid_var, v_var]);
    let inner_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: inner_name,
            list_start: il,
            list_len: ill,
        },
        sp(),
    );
    let ptag_var = t.pod.push_expr(ExprView::Var(p_tag), sp());
    let (ol, oll) = t.pod.push_expr_list(&[ptag_var, inner_init]);
    let outer_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: outer_name,
            list_start: ol,
            list_len: oll,
        },
        sp(),
    );
    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: v_sym,
                mutable: true,
                ty: vec_i32,
                init: v_new,
            },
            sp(),
        ),
        (StmtView::Expr(v_push), sp()),
        (StmtView::Return(outer_init), sp()),
    ]);
    let make_fn = t.symbols.intern("make_outer");
    t.functions.push(FunctionDef {
        name: make_fn,
        name_span: sp(),
        params: vec![(p_tag, TypeId::I32), (p_id, TypeId::I32)],
        return_ty: TypeId::struct_type(1),
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    let flag_sym = t.symbols.intern("flag");
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c30 = t.pod.push_expr(ExprView::IntLit(30), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let c88 = t.pod.push_expr(ExprView::IntLit(88), sp());
    let call_a = call(&mut t, "make_outer", &[c1, c10]);
    let call_b = call(&mut t, "make_outer", &[c2, c20]);
    let call_a2 = call(&mut t, "make_outer", &[c3, c30]);
    let flag_var = t.pod.push_expr(ExprView::Var(flag_sym), sp());
    let cond = t.pod.push_expr(
        ExprView::Binary {
            op: crate::core::BinaryOp::Eq,
            lhs: flag_var,
            rhs: c0,
        },
        sp(),
    );
    let (ts, tl) = t.pod.push_stmts(&[
        (StmtView::Assign { target: a_sym, value: call_a2 }, sp()),
        (StmtView::Return(c77), sp()),
    ]);
    let (hs, hl) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: a_sym,
                mutable: true,
                ty: TypeId::struct_type(1),
                init: call_a,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: b_sym,
                mutable: false,
                ty: TypeId::struct_type(1),
                init: call_b,
            },
            sp(),
        ),
        (
            StmtView::IfStmt {
                cond,
                then_start: ts,
                then_len: tl as u16,
                else_len: 0,
            },
            sp(),
        ),
        (StmtView::Return(c88), sp()),
    ]);
    let work_fn = t.symbols.intern("work");
    t.functions.push(FunctionDef {
        name: work_fn,
        name_span: sp(),
        params: vec![(flag_sym, TypeId::I32)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: hs,
        stmt_len: hl,
        span: sp(),
    });

    let mp = t.symbols.intern("p");
    let mp_var = t.pod.push_expr(ExprView::Var(mp), sp());
    let wcall = call(&mut t, "work", &[mp_var]);
    let (mains, mainl) = t.pod.push_stmts(&[(StmtView::Return(wcall), sp())]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp(),
        params: vec![(mp, TypeId::I32)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: mains,
        stmt_len: mainl,
        span: sp(),
    });

    let (ret0, out0, audit0) = assert_o0_eq_o2(&t, &[0]);
    assert_eq!(ret0, 77);
    assert_eq!(out0, "O:1\nI:10\nO:2\nI:20\nO:3\nI:30\n");
    assert_eq!(audit0.total_allocs, 3);
    assert_eq!(audit0.total_frees, 3);
    assert_eq!(audit0.live_allocs, 0);
    assert_eq!(audit0.live_bytes, 0);

    let (ret1, out1, audit1) = assert_o0_eq_o2(&t, &[1]);
    assert_eq!(ret1, 88);
    assert_eq!(out1, "O:2\nI:20\nO:1\nI:10\n");
    assert_eq!(audit1.total_allocs, 2);
    assert_eq!(audit1.total_frees, 2);
    assert_eq!(audit1.live_allocs, 0);
    assert_eq!(audit1.live_bytes, 0);
}

#[test]
fn test_user_drop_self_reentrancy_guard_prevents_infinite_recursion() {
    let mut t = AstTable::default();
    let guard_name = t.symbols.intern("Guard");
    let f_val = t.symbols.intern("val");
    t.structs.push(StructDef {
        name: guard_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_val,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(0, true);

    let self_sym = t.symbols.intern("self");
    let tmp_sym = t.symbols.intern("tmp");
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let (tl, tll) = t.pod.push_expr_list(&[c99]);
    let tmp_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: guard_name,
            list_start: tl,
            list_len: tll,
        },
        sp(),
    );
    let self_var_g = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let self_val = t.pod.push_expr(
        ExprView::FieldAccess {
            base: self_var_g,
            field: f_val,
        },
        sp(),
    );
    let cond = t.pod.push_expr(
        ExprView::Binary {
            op: crate::core::BinaryOp::Ne,
            lhs: self_val,
            rhs: c99,
        },
        sp(),
    );
    let (ifs, ifl) = t.pod.push_stmts(&[(
        StmtView::Let {
            name: tmp_sym,
            mutable: false,
            ty: TypeId::struct_type(0),
            init: tmp_init,
        },
        sp(),
    )]);
    let (ds, dl) = t.pod.push_stmts(&[
        (
            StmtView::IfStmt {
                cond,
                then_start: ifs,
                then_len: ifl as u16,
                else_len: 0,
            },
            sp(),
        ),
        (StmtView::Print { value: self_val, newline: true }, sp()),
    ]);
    let drop_fn = t.symbols.intern("Guard::drop");
    t.functions.push(FunctionDef {
        name: drop_fn,
        name_span: sp(),
        params: vec![(self_sym, TypeId::struct_type(0))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(0),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ds,
        stmt_len: dl,
        span: sp(),
    });

    let g_sym = t.symbols.intern("g");
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let (gl, gll) = t.pod.push_expr_list(&[c5]);
    let g_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: guard_name,
            list_start: gl,
            list_len: gll,
        },
        sp(),
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: g_sym,
                mutable: false,
                ty: TypeId::struct_type(0),
                init: g_init,
            },
            sp(),
        ),
        (StmtView::Return(c0), sp()),
    ]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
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

    let (ret, out, _) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 0);
    assert_eq!(out, "99\n5\n");
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(crate::core::SymbolId, TypeId)>,
    return_ty: TypeId,
    receiver_struct: Option<usize>,
    stmts: &[(StmtView, Span)],
) {
    let (stmt_start, stmt_len) = t.pod.push_stmts(stmts);
    let fname = t.symbols.intern(name);
    t.functions.push(FunctionDef {
        name: fname,
        name_span: sp(),
        params,
        return_ty,
        is_generic: false,
        receiver_struct,
        receiver_borrow: receiver_struct.map(|_| BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp(),
    });
}

fn register_guard_with_buf(t: &mut AstTable, name: &str, print_prefix: &str) -> (usize, TypeId) {
    let g_sym = t.symbols.intern(name);
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: g_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_buf, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(sidx, true);

    let self_sym = t.symbols.intern("self");
    let pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern(print_prefix)), sp());
    let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let acc = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_id }, sp());
    push_fn(
        t,
        &format!("{}::drop", name),
        vec![(self_sym, TypeId::struct_type(sidx as u32))],
        TypeId::UNIT,
        Some(sidx),
        &[
            (StmtView::Print { value: pfx, newline: false }, sp()),
            (StmtView::Print { value: acc, newline: true }, sp()),
        ],
    );
    (sidx, TypeId::struct_type(sidx as u32))
}

#[test]
fn test_struct_init_move_and_return_zeroes_source_no_double_drop_or_double_free() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "G:");
    let g_name = t.symbols.intern("Guard");
    let w_name = t.symbols.intern("Wrapper");
    let f_inner = t.symbols.intern("inner");
    let w_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: w_name,
        name_span: sp(),
        fields: vec![StructFieldDef { name: f_inner, ty: g_ty, offset_bytes: 0, slot_index: 0, span: sp() }],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    let w_ty = TypeId::struct_type(w_sidx as u32);

    let pid = t.symbols.intern("id");
    let v_sym = t.symbols.intern("v");
    let g_sym = t.symbols.intern("g");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let c123 = t.pod.push_expr(ExprView::IntLit(123), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, c123]);
    let id_var = t.pod.push_expr(ExprView::Var(pid), sp());
    let (gl, gll) = t.pod.push_expr_list(&[id_var, v_var]);
    let g_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: gl, list_len: gll }, sp());
    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let (wl, wll) = t.pod.push_expr_list(&[g_var]);
    let w_init = t.pod.push_expr(ExprView::StructInit { struct_name: w_name, list_start: wl, list_len: wll }, sp());
    push_fn(
        &mut t,
        "make_wrapper",
        vec![(pid, TypeId::I32)],
        w_ty,
        None,
        &[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g_init }, sp()),
            (StmtView::Return(w_init), sp()),
        ],
    );

    let w_sym = t.symbols.intern("w");
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let mk = call(&mut t, "make_wrapper", &[c7]);
    let w_var = t.pod.push_expr(ExprView::Var(w_sym), sp());
    let f_buf = t.symbols.intern("buf");
    let w_inner = t.pod.push_expr(ExprView::FieldAccess { base: w_var, field: f_inner }, sp());
    let inner_buf = t.pod.push_expr(ExprView::FieldAccess { base: w_inner, field: f_buf }, sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let elem0 = t.pod.push_expr(ExprView::SliceIndex { base: inner_buf, index: c0 }, sp());
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: w_sym, mutable: false, ty: w_ty, init: mk }, sp()),
            (StmtView::Return(elem0), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 123);
    assert_eq!(out, "G:7\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
}

#[test]
fn test_if_branch_single_sided_move_drops_on_untaken_path_and_skips_on_taken_path() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "D:");
    let g_name = t.symbols.intern("Guard");

    let cg = t.symbols.intern("cg");
    let f_id = t.symbols.intern("id");
    let cg_v = t.pod.push_expr(ExprView::Var(cg), sp());
    let cg_id = t.pod.push_expr(ExprView::FieldAccess { base: cg_v, field: f_id }, sp());
    push_fn(&mut t, "consume", vec![(cg, g_ty)], TypeId::I32, None, &[(StmtView::Return(cg_id), sp())]);

    let mode = t.symbols.intern("mode");
    let v_sym = t.symbols.intern("v");
    let g_sym = t.symbols.intern("g");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let c55 = t.pod.push_expr(ExprView::IntLit(55), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, c55]);
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let (gl, gll) = t.pod.push_expr_list(&[c9, v_var]);
    let g_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: gl, list_len: gll }, sp());
    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let call_c1 = call(&mut t, "consume", &[g_var]);
    let call_c2 = call(&mut t, "consume", &[g_var]);
    let mode_var = t.pod.push_expr(ExprView::Var(mode), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let cond1 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Eq, lhs: mode_var, rhs: c1 }, sp());
    let cond2 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Eq, lhs: mode_var, rhs: c2 }, sp());
    let (e2_s, e2_l) = t.pod.push_stmts(&[(StmtView::Expr(call_c2), sp())]);
    let inner_if = (StmtView::IfStmt { cond: cond2, then_start: e2_s, then_len: e2_l as u16, else_len: 0 }, sp());
    let (if_s, _) = t.pod.push_stmts(&[(StmtView::Expr(call_c1), sp()), inner_if]);
    let outer_if = (StmtView::IfStmt { cond: cond1, then_start: if_s, then_len: 1, else_len: 1 }, sp());

    // Double-sided consume block: `if mode == 3 { consume(g2); } else { consume(g2); }`
    let g2_sym = t.symbols.intern("g2");
    let v2_sym = t.symbols.intern("v2");
    let v2_new = call(&mut t, "Vec::new", &[]);
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let v2_push = call(&mut t, "Vec::push", &[v2_var, c55]);
    let c8 = t.pod.push_expr(ExprView::IntLit(8), sp());
    let (g2l, g2ll) = t.pod.push_expr_list(&[c8, v2_var]);
    let g2_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g2l, list_len: g2ll }, sp());
    let g2_var = t.pod.push_expr(ExprView::Var(g2_sym), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let cond3 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Eq, lhs: mode_var, rhs: c3 }, sp());
    let call_c3 = call(&mut t, "consume", &[g2_var]);
    let call_c4 = call(&mut t, "consume", &[g2_var]);
    let (both_s, _) = t.pod.push_stmts(&[(StmtView::Expr(call_c3), sp()), (StmtView::Expr(call_c4), sp())]);
    let both_if = (StmtView::IfStmt { cond: cond3, then_start: both_s, then_len: 1, else_len: 1 }, sp());

    push_fn(
        &mut t,
        "main",
        vec![(mode, TypeId::I32)],
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g_init }, sp()),
            outer_if,
            (StmtView::Let { name: v2_sym, mutable: true, ty: TypeId::VEC_I32, init: v2_new }, sp()),
            (StmtView::Expr(v2_push), sp()),
            (StmtView::Let { name: g2_sym, mutable: false, ty: g_ty, init: g2_init }, sp()),
            both_if,
            (StmtView::Return(c1), sp()),
        ],
    );

    for m in [0i32, 1, 2, 3] {
        let (ret, out, audit) = assert_o0_eq_o2(&t, &[m]);
        assert_eq!(ret, 1);
        let expected = if m == 1 || m == 2 {
            "D:9\nD:8\n"
        } else {
            "D:8\nD:9\n"
        };
        assert_eq!(out, expected, "mode={} must drop both guards exactly once", m);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
        assert_eq!(audit.live_allocs, 0);
    }
}

#[test]
fn test_let_rebinding_borrowed_hashmap_key_propagates_ref_agg_vars() {
    let mut t = AstTable::default();
    let map_sym = t.symbols.intern("m");
    let cap_sym = t.symbols.intern("cap");
    let idx_sym = t.symbols.intern("i");
    let k_sym = t.symbols.intern("k");
    let k2_sym = t.symbols.intern("k2");
    let sum_sym = t.symbols.intern("sum");
    let map_ty = TypeId::map_of(TypeId::STRING, TypeId::I32);

    let m_new = call(&mut t, "HashMap::new", &[]);
    let m_var = t.pod.push_expr(ExprView::Var(map_sym), sp());
    let k_lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
    let s_alpha = call(&mut t, "String::from", &[k_lit]);
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let ins = call(&mut t, "HashMap::insert", &[m_var, s_alpha, c42]);
    let cap_c = call(&mut t, "__rux_hashmap_cap", &[m_var]);
    let cap_var = t.pod.push_expr(ExprView::Var(cap_sym), sp());
    let idx_var = t.pod.push_expr(ExprView::Var(idx_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let occ = call(&mut t, "__rux_hashmap_slot_occupied", &[m_var, idx_var]);
    let slot_k = call(&mut t, "__rux_hashmap_slot_key", &[m_var, idx_var]);
    let k_var = t.pod.push_expr(ExprView::Var(k_sym), sp());
    let k2_var = t.pod.push_expr(ExprView::Var(k2_sym), sp());
    let k2_len = call(&mut t, "String::len", &[k2_var]);
    let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
    let add_sum = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: sum_var, rhs: k2_len }, sp());
    let (occ_s, occ_l) = t.pod.push_stmts(&[
        (StmtView::Let { name: k_sym, mutable: false, ty: TypeId::STRING, init: slot_k }, sp()),
        (StmtView::Let { name: k2_sym, mutable: false, ty: TypeId::STRING, init: k_var }, sp()),
        (StmtView::Assign { target: sum_sym, value: add_sum }, sp()),
    ]);
    let inc_i = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: idx_var, rhs: c1 }, sp());
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: occ, then_start: occ_s, then_len: occ_l as u16, else_len: 0 }, sp()),
        (StmtView::Assign { target: idx_sym, value: inc_i }, sp()),
    ]);
    let w_cond = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Lt, lhs: idx_var, rhs: cap_var }, sp());
    let k_lit_check = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
    let has_key = call(&mut t, "HashMap::contains_key", &[m_var, k_lit_check]);
    let final_res = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: sum_var, rhs: has_key }, sp());
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: map_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins), sp()),
            (StmtView::Let { name: cap_sym, mutable: false, ty: TypeId::I32, init: cap_c }, sp()),
            (StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::Let { name: sum_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: w_cond, body_start: ws, body_len: wl }, sp()),
            (StmtView::Return(final_res), sp()),
        ],
    );

    let (ret, _, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 6);
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
}

#[test]
fn test_vec_of_user_drop_structs_invokes_element_drops_on_scope_exit() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "E:");
    let g_name = t.symbols.intern("Guard");
    let vec_g_ty = TypeId::vec_of(g_ty);
    let vg_sym = t.symbols.intern("vg");
    let b1_sym = t.symbols.intern("b1");
    let b2_sym = t.symbols.intern("b2");

    let vg_new = call(&mut t, "Vec::new", &[]);
    let b1_new = call(&mut t, "Vec::new", &[]);
    let b2_new = call(&mut t, "Vec::new", &[]);
    let b1_var = t.pod.push_expr(ExprView::Var(b1_sym), sp());
    let b2_var = t.pod.push_expr(ExprView::Var(b2_sym), sp());
    let vg_var = t.pod.push_expr(ExprView::Var(vg_sym), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let p1 = call(&mut t, "Vec::push", &[b1_var, c10]);
    let p2 = call(&mut t, "Vec::push", &[b2_var, c20]);
    let (g1l, g1ll) = t.pod.push_expr_list(&[c10, b1_var]);
    let g1_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g1l, list_len: g1ll }, sp());
    let (g2l, g2ll) = t.pod.push_expr_list(&[c20, b2_var]);
    let g2_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g2l, list_len: g2ll }, sp());
    let push_g1 = call(&mut t, "Vec::push", &[vg_var, g1_init]);
    let push_g2 = call(&mut t, "Vec::push", &[vg_var, g2_init]);
    let vg_len = call(&mut t, "Vec::len", &[vg_var]);
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: vg_sym, mutable: true, ty: vec_g_ty, init: vg_new }, sp()),
            (StmtView::Let { name: b1_sym, mutable: true, ty: TypeId::VEC_I32, init: b1_new }, sp()),
            (StmtView::Expr(p1), sp()),
            (StmtView::Let { name: b2_sym, mutable: true, ty: TypeId::VEC_I32, init: b2_new }, sp()),
            (StmtView::Expr(p2), sp()),
            (StmtView::Expr(push_g1), sp()),
            (StmtView::Expr(push_g2), sp()),
            (StmtView::Return(vg_len), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 2);
    assert_eq!(out, "E:10\nE:20\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
}

#[test]
fn test_field_access_aggregate_destructure_for_tuple_and_struct() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "P:");
    let g_name = t.symbols.intern("Guard");
    let pair_name = t.symbols.intern("__Tuple2_Guard_String");
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let pair_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: pair_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: g_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: TypeId::STRING, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 36,
        align_bytes: 4,
        total_slots: 9,
        is_copy: false,
        span: sp(),
    });
    let pair_ty = TypeId::struct_type(pair_sidx as u32);

    let b_sym = t.symbols.intern("b");
    let b_new = call(&mut t, "Vec::new", &[]);
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let c33 = t.pod.push_expr(ExprView::IntLit(33), sp());
    let bp = call(&mut t, "Vec::push", &[b_var, c33]);
    let (gl, gll) = t.pod.push_expr_list(&[c33, b_var]);
    let g_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: gl, list_len: gll }, sp());
    let lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello")), sp());
    let s_from = call(&mut t, "String::from", &[lit]);
    let (pl, pll) = t.pod.push_expr_list(&[g_init, s_from]);
    let pair_init = t.pod.push_expr(ExprView::StructInit { struct_name: pair_name, list_start: pl, list_len: pll }, sp());
    push_fn(
        &mut t,
        "make_pair",
        Vec::new(),
        pair_ty,
        None,
        &[
            (StmtView::Let { name: b_sym, mutable: true, ty: TypeId::VEC_I32, init: b_new }, sp()),
            (StmtView::Expr(bp), sp()),
            (StmtView::Return(pair_init), sp()),
        ],
    );

    let pair_sym = t.symbols.intern("pair");
    let g_out = t.symbols.intern("g");
    let s_out = t.symbols.intern("s");
    let mk_c = call(&mut t, "make_pair", &[]);
    let p_var = t.pod.push_expr(ExprView::Var(pair_sym), sp());
    let ext0 = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f0 }, sp());
    let ext1 = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f1 }, sp());
    let s_var = t.pod.push_expr(ExprView::Var(s_out), sp());
    let slen = call(&mut t, "String::len", &[s_var]);
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: pair_sym, mutable: false, ty: pair_ty, init: mk_c }, sp()),
            (StmtView::Let { name: g_out, mutable: false, ty: g_ty, init: ext0 }, sp()),
            (StmtView::Let { name: s_out, mutable: false, ty: TypeId::STRING, init: ext1 }, sp()),
            (StmtView::Return(slen), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 5);
    assert_eq!(out, "P:33\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
}

#[test]
fn test_shadowed_user_drop_block_restores_outer_bindings_and_preserves_outer_drop() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "D:");
    let g_name = t.symbols.intern("Guard");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");

    let tg = t.symbols.intern("tg");
    let tg_var = t.pod.push_expr(ExprView::Var(tg), sp());
    let tg_id = t.pod.push_expr(ExprView::FieldAccess { base: tg_var, field: f_id }, sp());
    let p_take = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("take:")), sp());
    push_fn(
        &mut t,
        "take",
        vec![(tg, g_ty)],
        TypeId::UNIT,
        None,
        &[
            (StmtView::Print { value: p_take, newline: false }, sp()),
            (StmtView::Print { value: tg_id, newline: true }, sp()),
        ],
    );

    let g_sym = t.symbols.intern("g");
    let mut_x_sym = t.symbols.intern("mx");
    let v1_sym = t.symbols.intern("v1");
    let v2_sym = t.symbols.intern("v2");
    let v3_sym = t.symbols.intern("v3");
    let v1_new = call(&mut t, "Vec::new", &[]);
    let v2_new = call(&mut t, "Vec::new", &[]);
    let v3_new = call(&mut t, "Vec::new", &[]);
    let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let v3_var = t.pod.push_expr(ExprView::Var(v3_sym), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c11 = t.pod.push_expr(ExprView::IntLit(11), sp());
    let c22 = t.pod.push_expr(ExprView::IntLit(22), sp());
    let c33 = t.pod.push_expr(ExprView::IntLit(33), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let c40 = t.pod.push_expr(ExprView::IntLit(40), sp());
    let p1 = call(&mut t, "Vec::push", &[v1_var, c11]);
    let p2 = call(&mut t, "Vec::push", &[v2_var, c22]);
    let p3 = call(&mut t, "Vec::push", &[v3_var, c33]);
    let (g1l, g1ll) = t.pod.push_expr_list(&[c1, v1_var]);
    let g1_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g1l, list_len: g1ll }, sp());
    let (g2l, g2ll) = t.pod.push_expr_list(&[c2, v2_var]);
    let g2_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g2l, list_len: g2ll }, sp());
    let (g3l, g3ll) = t.pod.push_expr_list(&[c3, v3_var]);
    let g3_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g3l, list_len: g3ll }, sp());

    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let take_inner = call(&mut t, "take", &[g_var]);
    let g_id = t.pod.push_expr(ExprView::FieldAccess { base: g_var, field: f_id }, sp());
    let g_buf = t.pod.push_expr(ExprView::FieldAccess { base: g_var, field: f_buf }, sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let g_buf0 = t.pod.push_expr(ExprView::SliceIndex { base: g_buf, index: c0 }, sp());

    let (b1s, b1l) = t.pod.push_stmts(&[
        (StmtView::Let { name: v2_sym, mutable: true, ty: TypeId::VEC_I32, init: v2_new }, sp()),
        (StmtView::Expr(p2), sp()),
        (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g2_init }, sp()),
        (StmtView::Expr(take_inner), sp()),
        (StmtView::Assign { target: mut_x_sym, value: c40 }, sp()),
    ]);
    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let blk1 = (StmtView::IfStmt { cond: b_true, then_start: b1s, then_len: b1l as u16, else_len: 0 }, sp());

    let p_in = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("in:")), sp());
    let (b2s, b2l) = t.pod.push_stmts(&[
        (StmtView::Let { name: v3_sym, mutable: true, ty: TypeId::VEC_I32, init: v3_new }, sp()),
        (StmtView::Expr(p3), sp()),
        (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g3_init }, sp()),
        (StmtView::Print { value: p_in, newline: false }, sp()),
        (StmtView::Print { value: g_id, newline: true }, sp()),
    ]);
    let blk2 = (StmtView::IfStmt { cond: b_true, then_start: b2s, then_len: b2l as u16, else_len: 0 }, sp());

    let p_after = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("after:")), sp());
    let mx_var = t.pod.push_expr(ExprView::Var(mut_x_sym), sp());
    let sum1 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: mx_var, rhs: g_id }, sp());
    let ret_val = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: sum1, rhs: g_buf0 }, sp());

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: mut_x_sym, mutable: true, ty: TypeId::I32, init: c5 }, sp()),
            (StmtView::Let { name: v1_sym, mutable: true, ty: TypeId::VEC_I32, init: v1_new }, sp()),
            (StmtView::Expr(p1), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g1_init }, sp()),
            blk1,
            blk2,
            (StmtView::Print { value: p_after, newline: false }, sp()),
            (StmtView::Print { value: g_id, newline: true }, sp()),
            (StmtView::Return(ret_val), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 52);
    assert_eq!(out, "take:2\nD:2\nin:3\nD:3\nafter:1\nD:1\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
    assert_eq!(audit.live_bytes, 0);
}

#[test]
fn test_hashmap_string_values_and_user_drop_values_zero_leak() {
    let mut t = AstTable::default();
    let m_sym = t.symbols.intern("m");
    let m_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
    let m_new = call(&mut t, "HashMap::new", &[]);
    let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());

    let k1 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("k1")), sp());
    let k2 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("k2")), sp());
    let v1 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("val_one")), sp());
    let v1b = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("val_one_updated")), sp());
    let v2 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("val_two")), sp());
    let sv1 = call(&mut t, "String::from", &[v1]);
    let sv1b = call(&mut t, "String::from", &[v1b]);
    let sv2 = call(&mut t, "String::from", &[v2]);
    let sk1 = call(&mut t, "String::from", &[k1]);
    let sk2 = call(&mut t, "String::from", &[k2]);

    let ins1 = call(&mut t, "HashMap::insert", &[m_var, sk1, sv1]);
    let ins1b = call(&mut t, "HashMap::insert", &[m_var, k1, sv1b]);
    let ins2 = call(&mut t, "HashMap::insert", &[m_var, sk2, sv2]);
    let rem2 = call(&mut t, "HashMap::remove", &[m_var, k2]);
    let m_len = call(&mut t, "HashMap::len", &[m_var]);
    let clr = call(&mut t, "HashMap::clear", &[m_var]);
    let sv_after = call(&mut t, "String::from", &[v1]);
    let ins_after = call(&mut t, "HashMap::insert", &[m_var, k1, sv_after]);

    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "M:");
    let g_name = t.symbols.intern("Guard");
    let mg_sym = t.symbols.intern("mg");
    let mg_ty = TypeId::map_of(TypeId::I32, g_ty);
    let mg_new = call(&mut t, "HashMap::new", &[]);
    let mg_var = t.pod.push_expr(ExprView::Var(mg_sym), sp());
    let vb_sym = t.symbols.intern("vb");
    let vb_new = call(&mut t, "Vec::new", &[]);
    let vb_var = t.pod.push_expr(ExprView::Var(vb_sym), sp());
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let pb = call(&mut t, "Vec::push", &[vb_var, c77]);
    let (gl, gll) = t.pod.push_expr_list(&[c77, vb_var]);
    let g_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: gl, list_len: gll }, sp());
    let ins_g = call(&mut t, "HashMap::insert", &[mg_var, c77, g_init]);

    let l_sym = t.symbols.intern("cnt");
    let l_var = t.pod.push_expr(ExprView::Var(l_sym), sp());
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: m_sym, mutable: true, ty: m_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins1b), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(rem2), sp()),
            (StmtView::Let { name: l_sym, mutable: false, ty: TypeId::I32, init: m_len }, sp()),
            (StmtView::Expr(clr), sp()),
            (StmtView::Expr(ins_after), sp()),
            (StmtView::Let { name: mg_sym, mutable: true, ty: mg_ty, init: mg_new }, sp()),
            (StmtView::Let { name: vb_sym, mutable: true, ty: TypeId::VEC_I32, init: vb_new }, sp()),
            (StmtView::Expr(pb), sp()),
            (StmtView::Expr(ins_g), sp()),
            (StmtView::Return(l_var), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 1);
    assert_eq!(out, "M:77\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
    assert_eq!(audit.live_bytes, 0);
}

#[test]
fn test_same_scope_shadowing_and_scalar_shadowing_preserve_outer_state() {
    let mut t = AstTable::default();
    let (_, g_ty) = register_guard_with_buf(&mut t, "Guard", "S:");
    let g_name = t.symbols.intern("Guard");
    let f_id = t.symbols.intern("id");
    let tg = t.symbols.intern("tg");
    let tg_var = t.pod.push_expr(ExprView::Var(tg), sp());
    let tg_id = t.pod.push_expr(ExprView::FieldAccess { base: tg_var, field: f_id }, sp());
    push_fn(&mut t, "take_s", vec![(tg, g_ty)], TypeId::I32, None, &[(StmtView::Return(tg_id), sp())]);

    let g_sym = t.symbols.intern("g");
    let x_sym = t.symbols.intern("x");
    let v1_sym = t.symbols.intern("v1");
    let v2_sym = t.symbols.intern("v2");
    let v1_new = call(&mut t, "Vec::new", &[]);
    let v2_new = call(&mut t, "Vec::new", &[]);
    let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let p1 = call(&mut t, "Vec::push", &[v1_var, c1]);
    let p2 = call(&mut t, "Vec::push", &[v2_var, c10]);

    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let g_id = t.pod.push_expr(ExprView::FieldAccess { base: g_var, field: f_id }, sp());
    let g2_id_expr = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: g_id, rhs: c10 }, sp());

    let (g1l, g1ll) = t.pod.push_expr_list(&[c1, v1_var]);
    let g1_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g1l, list_len: g1ll }, sp());
    let (g2l, g2ll) = t.pod.push_expr_list(&[g2_id_expr, v2_var]);
    let g2_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_name, list_start: g2l, list_len: g2ll }, sp());
    let take_g2 = call(&mut t, "take_s", &[g_var]);

    let (bs, bl) = t.pod.push_stmts(&[(StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: c99 }, sp())]);
    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let blk = (StmtView::IfStmt { cond: b_true, then_start: bs, then_len: bl as u16, else_len: 0 }, sp());

    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let ret_sum = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: x_var, rhs: take_g2 }, sp());

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: c20 }, sp()),
            blk,
            (StmtView::Let { name: v1_sym, mutable: true, ty: TypeId::VEC_I32, init: v1_new }, sp()),
            (StmtView::Expr(p1), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g1_init }, sp()),
            (StmtView::Let { name: v2_sym, mutable: true, ty: TypeId::VEC_I32, init: v2_new }, sp()),
            (StmtView::Expr(p2), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: g_ty, init: g2_init }, sp()),
            (StmtView::Return(ret_sum), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 31);
    assert_eq!(out, "S:11\nS:1\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
    assert_eq!(audit.live_bytes, 0);
}

fn register_make_probe(t: &mut AstTable) -> TypeId {
    let (_, probe_ty) = register_guard_with_buf(t, "DropProbe", "D:");
    let p_sym = t.symbols.intern("DropProbe");
    let pid = t.symbols.intern("id");
    let v_sym = t.symbols.intern("v");
    let v_new = call(t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let pid_var = t.pod.push_expr(ExprView::Var(pid), sp());
    let v_push = call(t, "Vec::push", &[v_var, pid_var]);
    let (pl, pll) = t.pod.push_expr_list(&[pid_var, v_var]);
    let p_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: p_sym, list_start: pl, list_len: pll },
        sp(),
    );
    push_fn(
        t,
        "make_probe",
        vec![(pid, TypeId::I32)],
        probe_ty,
        None,
        &[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Return(p_init), sp()),
        ],
    );
    probe_ty
}

#[test]
fn test_r4_field_assign_struct_tuple_and_partial_reinit_drop_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = register_make_probe(&mut t);

    let outer_name = t.symbols.intern("Outer");
    let f_a = t.symbols.intern("a");
    let f_b = t.symbols.intern("b");
    let f_id = t.symbols.intern("id");
    let outer_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: outer_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_a, ty: probe_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_b, ty: probe_ty, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 40,
        align_bytes: 4,
        total_slots: 10,
        is_copy: false,
        span: sp(),
    });
    let outer_ty = TypeId::struct_type(outer_sidx as u32);

    let wrap_name = t.symbols.intern("Wrap");
    let wrap_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: wrap_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_a, ty: probe_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_b, ty: probe_ty, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 40,
        align_bytes: 4,
        total_slots: 10,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(wrap_sidx, true);
    let wrap_ty = TypeId::struct_type(wrap_sidx as u32);
    let self_sym = t.symbols.intern("self");
    let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let s_a = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_a }, sp());
    let s_a_id = t.pod.push_expr(ExprView::FieldAccess { base: s_a, field: f_id }, sp());
    let w_pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("W:")), sp());
    push_fn(
        &mut t,
        "Wrap::drop",
        vec![(self_sym, wrap_ty)],
        TypeId::UNIT,
        Some(wrap_sidx),
        &[
            (StmtView::Print { value: w_pfx, newline: false }, sp()),
            (StmtView::Print { value: s_a_id, newline: true }, sp()),
        ],
    );

    let tup_name = t.symbols.intern("__Tuple2_DropProbe_DropProbe");
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let tup_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: tup_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: probe_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: probe_ty, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 40,
        align_bytes: 4,
        total_slots: 10,
        is_copy: false,
        span: sp(),
    });
    let tup_ty = TypeId::struct_type(tup_sidx as u32);

    let tg = t.symbols.intern("tg");
    let tg_var = t.pod.push_expr(ExprView::Var(tg), sp());
    let tg_id = t.pod.push_expr(ExprView::FieldAccess { base: tg_var, field: f_id }, sp());
    push_fn(&mut t, "take", vec![(tg, probe_ty)], TypeId::I32, None, &[(StmtView::Return(tg_id), sp())]);

    let c = |tbl: &mut AstTable, n: i32| tbl.pod.push_expr(ExprView::IntLit(n), sp());
    let mk = |tbl: &mut AstTable, n: i32| {
        let cn = tbl.pod.push_expr(ExprView::IntLit(n), sp());
        call(tbl, "make_probe", &[cn])
    };

    let (p6, p7, p8) = (mk(&mut t, 6), mk(&mut t, 7), mk(&mut t, 8));
    let (ol, oll) = t.pod.push_expr_list(&[p6, p7]);
    let o_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: ol, list_len: oll }, sp());

    let (p10, p20, p30) = (mk(&mut t, 10), mk(&mut t, 20), mk(&mut t, 30));
    let (wl, wll) = t.pod.push_expr_list(&[p10, p20]);
    let w_init = t.pod.push_expr(ExprView::StructInit { struct_name: wrap_name, list_start: wl, list_len: wll }, sp());

    let (p3, p4, p5) = (mk(&mut t, 3), mk(&mut t, 4), mk(&mut t, 5));
    let (tl, tll) = t.pod.push_expr_list(&[p3, p4]);
    let tup_init = t.pod.push_expr(ExprView::StructInit { struct_name: tup_name, list_start: tl, list_len: tll }, sp());

    let (p1, p2, p9) = (mk(&mut t, 1), mk(&mut t, 2), mk(&mut t, 9));
    let (o2l, o2ll) = t.pod.push_expr_list(&[p1, p2]);
    let o2_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: o2l, list_len: o2ll }, sp());

    let o_sym = t.symbols.intern("o");
    let w_sym = t.symbols.intern("w");
    let p_sym = t.symbols.intern("p");
    let o2_sym = t.symbols.intern("o2");

    let o2_var = t.pod.push_expr(ExprView::Var(o2_sym), sp());
    let o2_a = t.pod.push_expr(ExprView::FieldAccess { base: o2_var, field: f_a }, sp());
    let take_o2a = call(&mut t, "take", &[o2_a]);
    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let (reinit_s, reinit_l) = t.pod.push_stmts(&[
        (StmtView::FieldAssign { base: o2_sym, field: f_a, value: p9 }, sp()),
    ]);
    let reinit_if = (
        StmtView::IfStmt { cond: b_true, then_start: reinit_s, then_len: reinit_l as u16, else_len: 0 },
        sp(),
    );

    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let o_a = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_a }, sp());
    let o_a_id = t.pod.push_expr(ExprView::FieldAccess { base: o_a, field: f_id }, sp());
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let p_0 = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f0 }, sp());
    let p_0_id = t.pod.push_expr(ExprView::FieldAccess { base: p_0, field: f_id }, sp());
    let o2_a_id = t.pod.push_expr(ExprView::FieldAccess { base: o2_a, field: f_id }, sp());
    let s1 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: o_a_id, rhs: p_0_id }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: s1, rhs: o2_a_id }, sp());
    let _ = c(&mut t, 0);

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Let { name: o_sym, mutable: true, ty: outer_ty, init: o_init }, sp()),
            (StmtView::FieldAssign { base: o_sym, field: f_a, value: p8 }, sp()),
            (StmtView::Let { name: w_sym, mutable: true, ty: wrap_ty, init: w_init }, sp()),
            (StmtView::FieldAssign { base: w_sym, field: f_a, value: p30 }, sp()),
            (StmtView::Let { name: p_sym, mutable: true, ty: tup_ty, init: tup_init }, sp()),
            (StmtView::FieldAssign { base: p_sym, field: f0, value: p5 }, sp()),
            (StmtView::Let { name: o2_sym, mutable: true, ty: outer_ty, init: o2_init }, sp()),
            (StmtView::Expr(take_o2a), sp()),
            reinit_if,
            (StmtView::Return(s2), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 8 + 5 + 9);
    assert_eq!(
        out,
        "D:6\nD:10\nD:3\nD:1\nD:9\nD:2\nD:5\nD:4\nW:30\nD:30\nD:20\nD:8\nD:7\n"
    );
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
    assert_eq!(audit.live_bytes, 0);
}

#[test]
fn test_r4_discarded_temp_struct_call_literal_and_match_invoke_user_drop_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = register_make_probe(&mut t);
    let p_sym = t.symbols.intern("DropProbe");
    let f_id = t.symbols.intern("id");

    let c101 = t.pod.push_expr(ExprView::IntLit(101), sp());
    let c102 = t.pod.push_expr(ExprView::IntLit(102), sp());
    let c103 = t.pod.push_expr(ExprView::IntLit(103), sp());
    let c104 = t.pod.push_expr(ExprView::IntLit(104), sp());
    let c105 = t.pod.push_expr(ExprView::IntLit(105), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());

    let call_101 = call(&mut t, "make_probe", &[c101]);

    let v_sym = t.symbols.intern("v");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, c103]);
    let (sl, sll) = t.pod.push_expr_list(&[c103, v_var]);
    let lit_103 = t.pod.push_expr(
        ExprView::StructInit { struct_name: p_sym, list_start: sl, list_len: sll },
        sp(),
    );

    let call_104 = call(&mut t, "make_probe", &[c104]);
    let call_105 = call(&mut t, "make_probe", &[c105]);
    let (arm_s, arm_c) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: crate::core::SymbolId::NONE,
            variant_name: t.symbols.intern("0"),
            bindings: [crate::core::SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: call_104,
            span: sp(),
        },
        MatchArm {
            enum_name: crate::core::SymbolId::NONE,
            variant_name: t.symbols.intern("_"),
            bindings: [crate::core::SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: true,
            body: call_105,
            span: sp(),
        },
    ]);
    let disc_match = t.pod.push_expr(
        ExprView::Match { scrutinee: c0, arm_start: arm_s, arm_count: arm_c },
        sp(),
    );

    let tmp_sym = t.symbols.intern("tmp");
    let call_102 = call(&mut t, "make_probe", &[c102]);
    let tmp_var = t.pod.push_expr(ExprView::Var(tmp_sym), sp());
    let tmp_id = t.pod.push_expr(ExprView::FieldAccess { base: tmp_var, field: f_id }, sp());

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        None,
        &[
            (StmtView::Expr(call_101), sp()),
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Expr(lit_103), sp()),
            (StmtView::Expr(disc_match), sp()),
            (StmtView::Let { name: tmp_sym, mutable: false, ty: probe_ty, init: call_102 }, sp()),
            (StmtView::Return(tmp_id), sp()),
        ],
    );

    let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
    assert_eq!(ret, 102);
    assert_eq!(out, "D:101\nD:103\nD:104\nD:102\n");
    assert_eq!(audit.double_frees, 0);
    assert_eq!(audit.use_after_frees, 0);
    assert_eq!(audit.live_allocs, 0);
    assert_eq!(audit.live_bytes, 0);
}
