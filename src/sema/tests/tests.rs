use super::{
    AstTable, BinaryOp, BorrowKind, ExprView, FnAttrFlags, FunctionDef, SemaAnalyzer, Span,
    StmtView, StructDef, StructFieldDef, SymbolId, TypeId,
};

fn make_fn(table: &mut AstTable, name: &str, stmts: Vec<(StmtView, Span)>) -> usize {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: sym,
        name_span: Span::new(0, 4),
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: Span::new(0, 10),
    });
    idx
}

#[test]
fn test_sema_unsigned_copy_and_builtin_calls_pass() {
    let mut table = AstTable::default();
    let x = table.symbols.intern("x");
    let y = table.symbols.intern("y");
    let z = table.symbols.intern("z");
    let s = table.symbols.intern("s");

    let lit1 = table.pod.push_expr(ExprView::IntLit(10), Span::new(0, 2));
    let vx = table.pod.push_expr(ExprView::Var(x), Span::new(3, 4));
    let lit2 = table.pod.push_expr(ExprView::IntLit(2), Span::new(5, 6));
    let shl = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Shl, lhs: vx, rhs: lit2 },
        Span::new(3, 7),
    );
    let vx2 = table.pod.push_expr(ExprView::Var(x), Span::new(8, 9));
    let vy = table.pod.push_expr(ExprView::Var(y), Span::new(10, 11));
    let cmp = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Lt, lhs: vx2, rhs: vy },
        Span::new(8, 12),
    );

    let str_arg = table.pod.push_expr(ExprView::StrLit(s), Span::new(13, 16));
    let mut stmts = vec![
        (StmtView::Let { name: x, mutable: false, ty: TypeId::U32, init: lit1 }, Span::new(0, 2)),
        (StmtView::Let { name: y, mutable: false, ty: TypeId::U64, init: shl }, Span::new(3, 7)),
        (StmtView::Let { name: z, mutable: false, ty: TypeId::USIZE, init: cmp }, Span::new(8, 12)),
    ];
    for bname in [
        "__rux_str_trim",
        "__rux_fs_read_to_string",
        "__rux_cli_argc",
        "__rux_push_int",
        "__rux_assert_fail",
        "__rux_hashmap_cap",
    ] {
        let callee = table.symbols.intern(bname);
        let (ls, lc) = table.pod.push_expr_list(&[str_arg]);
        let call = table.pod.push_expr(
            ExprView::Call { callee, list_start: ls, arg_count: lc },
            Span::new(14, 20),
        );
        stmts.push((StmtView::Expr(call), Span::new(14, 20)));
    }

    let fn_idx = make_fn(&mut table, "test_unsigned", stmts);
    table.set_fn_attrs(fn_idx, FnAttrFlags { is_test: true, is_cfg_test: true });
    assert!(table.fn_attrs.get(fn_idx).is_some_and(|a| a.is_test && a.is_cfg_test));
    let report = SemaAnalyzer::analyze(&table);
    assert!(report.is_ok(), "Unexpected diagnostics: {:?}", report.diagnostics);
}

#[test]
fn test_sema_has_drop_struct_enforces_move_and_scope() {
    let mut table = AstTable::default();
    let s_name = table.symbols.intern("Guard");
    let f_name = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: s_name,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: f_name,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let a = table.symbols.intern("a");
    let b = table.symbols.intern("b");
    let init_val = table.pod.push_expr(ExprView::IntLit(1), Span::new(10, 11));
    let (ls, ll) = table.pod.push_expr_list(&[init_val]);
    let sinit = table.pod.push_expr(
        ExprView::StructInit { struct_name: s_name, list_start: ls, list_len: ll },
        Span::new(10, 20),
    );
    let va = table.pod.push_expr(ExprView::Var(a), Span::new(21, 22));
    let va_after = table.pod.push_expr(ExprView::Var(a), Span::new(23, 24));
    let stmts = vec![
        (StmtView::Let { name: a, mutable: false, ty: TypeId::struct_type(0), init: sinit }, Span::new(10, 20)),
        (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(0), init: va }, Span::new(21, 22)),
        (StmtView::Expr(va_after), Span::new(23, 24)),
    ];
    make_fn(&mut table, "drop_move_fn", stmts);

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.diagnostics.iter().any(|d| d.code == "E0382"),
        "Expected E0382 move error for has_drop struct, got: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_sema_lexical_scope_rejects_inner_var_leak() {
    let mut table = AstTable::default();
    let inner = table.symbols.intern("inner_v");
    let cond = table.pod.push_expr(ExprView::BoolLit(true), Span::new(0, 4));
    let lit = table.pod.push_expr(ExprView::IntLit(5), Span::new(5, 6));
    let (then_start, then_len) = table.pod.push_stmts(&[(
        StmtView::Let { name: inner, mutable: false, ty: TypeId::I32, init: lit },
        Span::new(5, 10),
    )]);
    let read_inner = table.pod.push_expr(ExprView::Var(inner), Span::new(15, 22));
    let stmts = vec![
        (
            StmtView::IfStmt {
                cond,
                then_start,
                then_len: then_len as u16,
                else_len: 0,
            },
            Span::new(0, 12),
        ),
        (StmtView::Expr(read_inner), Span::new(15, 22)),
    ];
    make_fn(&mut table, "scope_test", stmts);

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.diagnostics.iter().any(|d| d.code == "E0425"),
        "Expected E0425 for inner variable used outside block, got: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_sema_over_130_symbols_no_bitmask_collision() {
    let mut table = AstTable::default();
    let s_name = table.symbols.intern("Owned");
    let f_name = table.symbols.intern("val");
    table.structs.push(StructDef {
        name: s_name,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: f_name,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 9),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let mut vars = Vec::with_capacity(140);
    for i in 0..140 {
        vars.push(table.symbols.intern(&format!("v_{}", i)));
    }
    assert!(vars[139].0 >= 139);

    let mut stmts = Vec::new();
    let zero_lit = table.pod.push_expr(ExprView::IntLit(42), Span::new(0, 2));
    for (i, &vsym) in vars.iter().enumerate() {
        let (ls, ll) = table.pod.push_expr_list(&[zero_lit]);
        let init = if i == 0 || i == 135 {
            table.pod.push_expr(
                ExprView::StructInit {
                    struct_name: s_name,
                    list_start: ls,
                    list_len: ll,
                },
                Span::new(10, 20),
            )
        } else {
            zero_lit
        };
        let ty = if i == 0 || i == 135 {
            TypeId::struct_type(0)
        } else {
            TypeId::I32
        };
        stmts.push((
            StmtView::Let {
                name: vsym,
                mutable: i >= 128,
                ty,
                init,
            },
            Span::new(10, 20),
        ));
    }

    let moved_dest = table.symbols.intern("moved_dest");
    stmts.push((
        StmtView::Move {
            source: vars[0],
            dest: moved_dest,
        },
        Span::new(30, 40),
    ));
    let read_v128 = table.pod.push_expr(ExprView::Var(vars[128]), Span::new(41, 45));
    stmts.push((StmtView::Expr(read_v128), Span::new(41, 45)));
    stmts.push((
        StmtView::Assign {
            target: vars[128],
            value: zero_lit,
        },
        Span::new(46, 55),
    ));

    let moved_hi = table.symbols.intern("moved_hi");
    stmts.push((
        StmtView::Move {
            source: vars[135],
            dest: moved_hi,
        },
        Span::new(56, 65),
    ));
    let read_v7 = table.pod.push_expr(ExprView::Var(vars[7]), Span::new(66, 70));
    stmts.push((StmtView::Expr(read_v7), Span::new(66, 70)));

    make_fn(&mut table, "many_syms_fn", stmts);
    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.is_ok(),
        "Expected zero false-positive borrow/move errors for >130 symbols, got: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_sema_call_by_value_move_enforces_e0382_and_allows_borrow() {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let copy_sym = table.symbols.intern("Point");
    let f_sym = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: f_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);
    table.structs.push(StructDef {
        name: copy_sym,
        name_span: Span::new(11, 16),
        fields: vec![StructFieldDef {
            name: f_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(17, 19),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: Span::new(11, 20),
    });

    let p_sym = table.symbols.intern("g");
    let consume_sym = table.symbols.intern("consume");
    table.functions.push(FunctionDef {
        name: consume_sym,
        name_span: Span::new(20, 27),
        params: vec![(p_sym, TypeId::struct_type(0))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: Span::new(20, 30),
    });
    let borrow_sym = table.symbols.intern("borrow_guard");
    table.functions.push(FunctionDef {
        name: borrow_sym,
        name_span: Span::new(31, 43),
        params: vec![(p_sym, TypeId::struct_type(0))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: Span::new(31, 45),
    });
    let consume_copy_sym = table.symbols.intern("consume_copy");
    table.functions.push(FunctionDef {
        name: consume_copy_sym,
        name_span: Span::new(46, 58),
        params: vec![(p_sym, TypeId::struct_type(1))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: Span::new(46, 60),
    });

    let a = table.symbols.intern("a");
    let b = table.symbols.intern("b");
    let pt = table.symbols.intern("pt");
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), Span::new(61, 62));
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1]);
    let init_a = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: guard_sym,
            list_start: ls_g,
            list_len: ll_g,
        },
        Span::new(61, 70),
    );
    let init_b = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: guard_sym,
            list_start: ls_g,
            list_len: ll_g,
        },
        Span::new(71, 80),
    );
    let init_pt = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: copy_sym,
            list_start: ls_g,
            list_len: ll_g,
        },
        Span::new(81, 90),
    );

    let borrow_b1 = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: b,
        },
        Span::new(91, 93),
    );
    let (bl1_s, bl1_l) = table.pod.push_expr_list(&[borrow_b1]);
    let call_borrow1 = table.pod.push_expr(
        ExprView::Call {
            callee: borrow_sym,
            list_start: bl1_s,
            arg_count: bl1_l,
        },
        Span::new(91, 105),
    );
    let borrow_b2 = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: b,
        },
        Span::new(106, 108),
    );
    let (bl2_s, bl2_l) = table.pod.push_expr_list(&[borrow_b2]);
    let call_borrow2 = table.pod.push_expr(
        ExprView::Call {
            callee: borrow_sym,
            list_start: bl2_s,
            arg_count: bl2_l,
        },
        Span::new(106, 120),
    );
    let vb = table.pod.push_expr(ExprView::Var(b), Span::new(121, 122));
    let (vb_s, vb_l) = table.pod.push_expr_list(&[vb]);
    let call_consume_b = table.pod.push_expr(
        ExprView::Call {
            callee: consume_sym,
            list_start: vb_s,
            arg_count: vb_l,
        },
        Span::new(121, 130),
    );

    let vpt1 = table.pod.push_expr(ExprView::Var(pt), Span::new(131, 133));
    let (vp1_s, vp1_l) = table.pod.push_expr_list(&[vpt1]);
    let call_pt1 = table.pod.push_expr(
        ExprView::Call {
            callee: consume_copy_sym,
            list_start: vp1_s,
            arg_count: vp1_l,
        },
        Span::new(131, 145),
    );
    let vpt2 = table.pod.push_expr(ExprView::Var(pt), Span::new(146, 148));
    let (vp2_s, vp2_l) = table.pod.push_expr_list(&[vpt2]);
    let call_pt2 = table.pod.push_expr(
        ExprView::Call {
            callee: consume_copy_sym,
            list_start: vp2_s,
            arg_count: vp2_l,
        },
        Span::new(146, 160),
    );

    make_fn(
        &mut table,
        "borrow_and_copy_ok",
        vec![
            (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(0), init: init_b }, Span::new(71, 80)),
            (StmtView::Let { name: pt, mutable: false, ty: TypeId::struct_type(1), init: init_pt }, Span::new(81, 90)),
            (StmtView::Expr(call_borrow1), Span::new(91, 105)),
            (StmtView::Expr(call_borrow2), Span::new(106, 120)),
            (StmtView::Expr(call_consume_b), Span::new(121, 130)),
            (StmtView::Expr(call_pt1), Span::new(131, 145)),
            (StmtView::Expr(call_pt2), Span::new(146, 160)),
        ],
    );
    let ok_report = SemaAnalyzer::analyze(&table);
    assert!(
        ok_report.is_ok(),
        "Expected borrow + final move and Copy calls to succeed, got: {:?}",
        ok_report.diagnostics
    );

    let va1 = table.pod.push_expr(ExprView::Var(a), Span::new(161, 162));
    let (va1_s, va1_l) = table.pod.push_expr_list(&[va1]);
    let call_consume1 = table.pod.push_expr(
        ExprView::Call {
            callee: consume_sym,
            list_start: va1_s,
            arg_count: va1_l,
        },
        Span::new(161, 172),
    );
    let va2 = table.pod.push_expr(ExprView::Var(a), Span::new(173, 174));
    let (va2_s, va2_l) = table.pod.push_expr_list(&[va2]);
    let call_consume2 = table.pod.push_expr(
        ExprView::Call {
            callee: consume_sym,
            list_start: va2_s,
            arg_count: va2_l,
        },
        Span::new(173, 184),
    );
    make_fn(
        &mut table,
        "double_consume_err",
        vec![
            (StmtView::Let { name: a, mutable: false, ty: TypeId::struct_type(0), init: init_a }, Span::new(61, 70)),
            (StmtView::Expr(call_consume1), Span::new(161, 172)),
            (StmtView::Expr(call_consume2), Span::new(173, 184)),
        ],
    );

    let err_report = SemaAnalyzer::analyze(&table);
    let e0382_count = err_report.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert_eq!(
        e0382_count, 1,
        "Expected exactly 1 E0382 for `consume(a); consume(a);`, got: {:?}",
        err_report.diagnostics
    );
}

#[test]
fn test_sema_param_borrow_forwarding_and_owned_vec_move_checks() {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let fd_sym = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: fd_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let sp = Span::new(0, 10);
    let g_sym = table.symbols.intern("g");
    let v_sym = table.symbols.intern("v");
    let vec_ty = TypeId::vec_of(TypeId::I32);

    let use_guard_sym = table.symbols.intern("use_guard");
    let ug_idx = make_fn(&mut table, "use_guard", vec![]);
    table.functions[ug_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(ug_idx, vec![Some(BorrowKind::Shared)]);
    table.set_fn_param_muts(ug_idx, vec![false]);

    let take_vec_sym = table.symbols.intern("take_vec");
    let tv_idx = make_fn(&mut table, "take_vec", vec![]);
    table.functions[tv_idx].params = vec![(v_sym, vec_ty)];
    table.set_fn_param_borrows(tv_idx, vec![None]);
    table.set_fn_param_muts(tv_idx, vec![false]);

    let mut_vec_sym = table.symbols.intern("mut_vec");
    let mv_idx = make_fn(&mut table, "mut_vec", vec![]);
    table.functions[mv_idx].params = vec![(v_sym, vec_ty)];
    table.set_fn_param_borrows(mv_idx, vec![Some(BorrowKind::Mutable)]);
    table.set_fn_param_muts(mv_idx, vec![true]);

    let read_vec_sym = table.symbols.intern("read_vec");
    let rv_idx = make_fn(&mut table, "read_vec", vec![]);
    table.functions[rv_idx].params = vec![(v_sym, vec_ty)];
    table.set_fn_param_borrows(rv_idx, vec![Some(BorrowKind::Shared)]);
    table.set_fn_param_muts(rv_idx, vec![false]);

    let take_guard_sym = table.symbols.intern("take_guard");
    let tg_idx = make_fn(&mut table, "take_guard", vec![]);
    table.functions[tg_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(tg_idx, vec![None]);
    table.set_fn_param_muts(tg_idx, vec![false]);

    let vg1 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (ug1_s, ug1_l) = table.pod.push_expr_list(&[vg1]);
    let c_ug1 = table.pod.push_expr(ExprView::Call { callee: use_guard_sym, list_start: ug1_s, arg_count: ug1_l }, sp);
    let vg2 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (ug2_s, ug2_l) = table.pod.push_expr_list(&[vg2]);
    let c_ug2 = table.pod.push_expr(ExprView::Call { callee: use_guard_sym, list_start: ug2_s, arg_count: ug2_l }, sp);
    let vv1 = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let (mv_s, mv_l) = table.pod.push_expr_list(&[vv1]);
    let c_mv = table.pod.push_expr(ExprView::Call { callee: mut_vec_sym, list_start: mv_s, arg_count: mv_l }, sp);
    let vv2 = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let (rv_s, rv_l) = table.pod.push_expr_list(&[vv2]);
    let c_rv = table.pod.push_expr(ExprView::Call { callee: read_vec_sym, list_start: rv_s, arg_count: rv_l }, sp);

    let fwd_idx = make_fn(
        &mut table,
        "forward_borrows",
        vec![
            (StmtView::Expr(c_ug1), sp),
            (StmtView::Expr(c_ug2), sp),
            (StmtView::Expr(c_mv), sp),
            (StmtView::Expr(c_rv), sp),
        ],
    );
    table.functions[fwd_idx].params = vec![(g_sym, TypeId::struct_type(0)), (v_sym, vec_ty)];
    table.set_fn_param_borrows(fwd_idx, vec![Some(BorrowKind::Shared), Some(BorrowKind::Mutable)]);
    table.set_fn_param_muts(fwd_idx, vec![false, true]);

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Expected borrowed param forwarding to succeed, got: {:?}", ok_rep.diagnostics);

    let bv1 = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let (tv1_s, tv1_l) = table.pod.push_expr_list(&[bv1]);
    let c_tv1 = table.pod.push_expr(ExprView::Call { callee: take_vec_sym, list_start: tv1_s, arg_count: tv1_l }, sp);
    let bv2 = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let (tv2_s, tv2_l) = table.pod.push_expr_list(&[bv2]);
    let c_tv2 = table.pod.push_expr(ExprView::Call { callee: take_vec_sym, list_start: tv2_s, arg_count: tv2_l }, sp);
    let bad_vec_idx = make_fn(&mut table, "bad_vec", vec![(StmtView::Expr(c_tv1), sp), (StmtView::Expr(c_tv2), sp)]);
    table.functions[bad_vec_idx].params = vec![(v_sym, vec_ty)];
    table.set_fn_param_borrows(bad_vec_idx, vec![None]);
    table.set_fn_param_muts(bad_vec_idx, vec![false]);

    let w_sym = table.symbols.intern("w");
    let push_sym = table.symbols.intern("Vec::push");
    let lv = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let pv = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ps_s, ps_l) = table.pod.push_expr_list(&[pv, one]);
    let c_push = table.pod.push_expr(ExprView::Call { callee: push_sym, list_start: ps_s, arg_count: ps_l }, sp);
    let lg = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (tg_s, tg_l) = table.pod.push_expr_list(&[lg]);
    let c_tg = table.pod.push_expr(ExprView::Call { callee: take_guard_sym, list_start: tg_s, arg_count: tg_l }, sp);
    let two = table.pod.push_expr(ExprView::IntLit(2), sp);
    let bad_mut_idx = make_fn(
        &mut table,
        "bad_after_move",
        vec![
            (StmtView::Let { name: w_sym, mutable: false, ty: vec_ty, init: lv }, sp),
            (StmtView::Expr(c_push), sp),
            (StmtView::Expr(c_tg), sp),
            (StmtView::FieldAssign { base: g_sym, field: fd_sym, value: two }, sp),
        ],
    );
    table.functions[bad_mut_idx].params = vec![(v_sym, vec_ty), (g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(bad_mut_idx, vec![None, None]);
    table.set_fn_param_muts(bad_mut_idx, vec![true, true]);

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0382_count = err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert_eq!(
        e0382_count, 3,
        "Expected 3 E0382 errors (double take_vec, v.push after let-move, g.fd=2 after move), got: {:?}",
        err_rep.diagnostics
    );
}

#[test]
fn test_sema_borrowed_guard_passed_by_value_reports_e0507_and_e0308() {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let fd_sym = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: fd_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let sp = Span::new(0, 10);
    let g_sym = table.symbols.intern("g");
    let take_sym = table.symbols.intern("take");
    let t_idx = make_fn(&mut table, "take", vec![]);
    table.functions[t_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(t_idx, vec![None]);
    table.set_fn_param_muts(t_idx, vec![false]);

    let borrow_ref_sym = table.symbols.intern("borrow_ref");
    let b_idx = make_fn(&mut table, "borrow_ref", vec![]);
    table.functions[b_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(b_idx, vec![Some(BorrowKind::Shared)]);
    table.set_fn_param_muts(b_idx, vec![false]);

    let vg_ok = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (ok1_s, ok1_l) = table.pod.push_expr_list(&[vg_ok]);
    let call_ok1 = table.pod.push_expr(
        ExprView::Call { callee: borrow_ref_sym, list_start: ok1_s, arg_count: ok1_l },
        sp,
    );
    let local_g = table.symbols.intern("local_g");
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1]);
    let init_g = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g },
        sp,
    );
    let bref = table.pod.push_expr(
        ExprView::Borrow { kind: BorrowKind::Shared, target: local_g },
        sp,
    );
    let (ok2_s, ok2_l) = table.pod.push_expr_list(&[bref]);
    let call_ok2 = table.pod.push_expr(
        ExprView::Call { callee: borrow_ref_sym, list_start: ok2_s, arg_count: ok2_l },
        sp,
    );
    let ok_idx = make_fn(
        &mut table,
        "ok_fn",
        vec![
            (StmtView::Expr(call_ok1), sp),
            (StmtView::Let { name: local_g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::Expr(call_ok2), sp),
        ],
    );
    table.functions[ok_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(ok_idx, vec![Some(BorrowKind::Shared)]);
    table.set_fn_param_muts(ok_idx, vec![false]);

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "borrow_ref(&g) and forwarding `&Guard` must pass, got: {:?}", ok_rep.diagnostics);

    let vg1 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (sn_s, sn_l) = table.pod.push_expr_list(&[vg1]);
    let call_sneak = table.pod.push_expr(
        ExprView::Call { callee: take_sym, list_start: sn_s, arg_count: sn_l },
        sp,
    );
    let vg2 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let g2_sym = table.symbols.intern("g2");
    let sneak_idx = make_fn(
        &mut table,
        "sneak_move",
        vec![
            (StmtView::Expr(call_sneak), sp),
            (StmtView::Let { name: g2_sym, mutable: false, ty: TypeId::struct_type(0), init: vg2 }, sp),
        ],
    );
    table.functions[sneak_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(sneak_idx, vec![Some(BorrowKind::Shared)]);
    table.set_fn_param_muts(sneak_idx, vec![false]);

    let x_sym = table.symbols.intern("x");
    let bx = table.pod.push_expr(
        ExprView::Borrow { kind: BorrowKind::Shared, target: x_sym },
        sp,
    );
    let (bx_s, bx_l) = table.pod.push_expr_list(&[bx]);
    let call_take_ref = table.pod.push_expr(
        ExprView::Call { callee: take_sym, list_start: bx_s, arg_count: bx_l },
        sp,
    );
    make_fn(
        &mut table,
        "pass_ref_to_owned",
        vec![
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::Expr(call_take_ref), sp),
        ],
    );

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0507_count = err_rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    let e0308_count = err_rep.diagnostics.iter().filter(|d| d.code == "E0308").count();
    assert_eq!(e0507_count, 2, "Expected 2 E0507 diagnostics, got: {:?}", err_rep.diagnostics);
    assert_eq!(e0308_count, 1, "Expected 1 E0308 diagnostic, got: {:?}", err_rep.diagnostics);
}

#[test]
fn test_sema_if_branch_move_isolation_and_post_merge_checks() {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let fd_sym = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: fd_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let sp = Span::new(0, 10);
    let g_sym = table.symbols.intern("g");
    let consume_sym = table.symbols.intern("consume");
    let c_idx = make_fn(&mut table, "consume", vec![]);
    table.functions[c_idx].params = vec![(g_sym, TypeId::struct_type(0))];
    table.set_fn_param_borrows(c_idx, vec![None]);
    table.set_fn_param_muts(c_idx, vec![false]);

    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls, ll) = table.pod.push_expr_list(&[lit1]);
    let init_g = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls, list_len: ll },
        sp,
    );
    let cond = table.pod.push_expr(ExprView::BoolLit(true), sp);

    let vg1 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (c1s, c1l) = table.pod.push_expr_list(&[vg1]);
    let call1 = table.pod.push_expr(ExprView::Call { callee: consume_sym, list_start: c1s, arg_count: c1l }, sp);
    let vg2 = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (c2s, c2l) = table.pod.push_expr_list(&[vg2]);
    let call2 = table.pod.push_expr(ExprView::Call { callee: consume_sym, list_start: c2s, arg_count: c2l }, sp);
    let (both_start, _) = table.pod.push_stmts(&[(StmtView::Expr(call1), sp), (StmtView::Expr(call2), sp)]);
    make_fn(
        &mut table,
        "if_both_move_ok",
        vec![
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::IfStmt { cond, then_start: both_start, then_len: 1, else_len: 1 }, sp),
        ],
    );

    let vg_r = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let read_fd = table.pod.push_expr(ExprView::FieldAccess { base: vg_r, field: fd_sym }, sp);
    let (one_start, _) = table.pod.push_stmts(&[(StmtView::Expr(call1), sp), (StmtView::Expr(read_fd), sp)]);
    make_fn(
        &mut table,
        "if_one_move_one_read_ok",
        vec![
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::IfStmt { cond, then_start: one_start, then_len: 1, else_len: 1 }, sp),
        ],
    );

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Mutual exclusive branch moves must pass, got: {:?}", ok_rep.diagnostics);

    let (single_start, _) = table.pod.push_stmts(&[(StmtView::Expr(call1), sp)]);
    let vg_after = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let read_after = table.pod.push_expr(ExprView::FieldAccess { base: vg_after, field: fd_sym }, sp);
    make_fn(
        &mut table,
        "use_after_branch_move_err",
        vec![
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::IfStmt { cond, then_start: single_start, then_len: 1, else_len: 0 }, sp),
            (StmtView::Expr(read_after), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    assert!(
        err_rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Use after conditional move must report E0382, got: {:?}",
        err_rep.diagnostics
    );
}

#[test]
fn test_sema_rejects_field_access_on_non_struct_types_and_allows_borrowed_elem_alias() {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let fd_sym = table.symbols.intern("fd");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: Span::new(0, 5),
        fields: vec![StructFieldDef {
            name: fd_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::new(6, 8),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: Span::new(0, 10),
    });
    table.set_struct_has_drop(0, true);

    let sp = Span::new(0, 10);
    let v_sym = table.symbols.intern("v");
    let s_sym = table.symbols.intern("s");
    let id_sym = table.symbols.intern("id");
    let vec_new = table.symbols.intern("Vec::new");
    let str_new = table.symbols.intern("String::new");
    let init_v = table.pod.push_expr(ExprView::Call { callee: vec_new, list_start: 0, arg_count: 0 }, sp);
    let init_s = table.pod.push_expr(ExprView::Call { callee: str_new, list_start: 0, arg_count: 0 }, sp);
    let vv = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let vs = table.pod.push_expr(ExprView::Var(s_sym), sp);
    let v_id = table.pod.push_expr(ExprView::FieldAccess { base: vv, field: id_sym }, sp);
    let s_id = table.pod.push_expr(ExprView::FieldAccess { base: vs, field: id_sym }, sp);

    make_fn(
        &mut table,
        "bad_non_struct_fields",
        vec![
            (StmtView::Let { name: v_sym, mutable: false, ty: TypeId::VEC_I32, init: init_v }, sp),
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: init_s }, sp),
            (StmtView::Expr(v_id), sp),
            (StmtView::Expr(s_id), sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&table);
    let e0609_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0609").count();
    assert_eq!(e0609_cnt, 2, "Expected 2 E0609 errors for Vec/String field access, got: {:?}", rep.diagnostics);

    let mut ok_tbl = AstTable::default();
    let g2_s = ok_tbl.symbols.intern("Guard");
    let f2_s = ok_tbl.symbols.intern("fd");
    ok_tbl.structs.push(table.structs[0].clone());
    ok_tbl.structs[0].name = g2_s;
    ok_tbl.structs[0].fields[0].name = f2_s;
    ok_tbl.set_struct_has_drop(0, true);
    let g_p = ok_tbl.symbols.intern("g");
    let alias_p = ok_tbl.symbols.intern("alias");
    let vg = ok_tbl.pod.push_expr(ExprView::Var(g_p), sp);
    let va = ok_tbl.pod.push_expr(ExprView::Var(alias_p), sp);
    let read_a = ok_tbl.pod.push_expr(ExprView::FieldAccess { base: va, field: f2_s }, sp);
    let fidx = make_fn(
        &mut ok_tbl,
        "alias_ok",
        vec![
            (StmtView::Let { name: alias_p, mutable: false, ty: TypeId::UNKNOWN, init: vg }, sp),
            (StmtView::Expr(read_a), sp),
        ],
    );
    ok_tbl.functions[fidx].params = vec![(g_p, TypeId::struct_type(0))];
    ok_tbl.set_fn_param_borrows(fidx, vec![Some(BorrowKind::Shared)]);
    ok_tbl.set_fn_param_muts(fidx, vec![false]);
    let alias_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(alias_rep.is_ok(), "Untyped borrowed alias `let alias = g;` must pass, got: {:?}", alias_rep.diagnostics);
}

fn make_shadow_guard_table() -> (AstTable, SymbolId, SymbolId, SymbolId) {
    let mut table = AstTable::default();
    let guard_sym = table.symbols.intern("Guard");
    let id_sym = table.symbols.intern("id");
    let take_sym = table.symbols.intern("take");
    let p_sym = table.symbols.intern("g");
    let sp = Span::new(0, 10);
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: id_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp,
    });
    table.set_struct_has_drop(0, true);
    table.functions.push(FunctionDef {
        name: take_sym,
        name_span: sp,
        params: vec![(p_sym, TypeId::struct_type(0))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });
    table.set_fn_param_borrows(0, vec![None]);
    table.set_fn_param_muts(0, vec![false]);
    (table, guard_sym, id_sym, take_sym)
}

fn push_shadow_guard_fn(
    table: &mut AstTable,
    fname: &str,
    guard_sym: SymbolId,
    id_sym: SymbolId,
    take_sym: SymbolId,
    mode: u8,
) {
    let sp = Span::new(0, 10);
    let g_sym = table.symbols.intern("g");
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit2 = table.pod.push_expr(ExprView::IntLit(2), sp);
    let (ls1, ll1) = table.pod.push_expr_list(&[lit1]);
    let (ls2, ll2) = table.pod.push_expr_list(&[lit2]);
    let init1 = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls1, list_len: ll1 },
        sp,
    );
    let init2 = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls2, list_len: ll2 },
        sp,
    );
    let vg_take = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let (tls, tll) = table.pod.push_expr_list(&[vg_take]);
    let call_take = table.pod.push_expr(
        ExprView::Call { callee: take_sym, list_start: tls, arg_count: tll },
        sp,
    );
    let cond = table.pod.push_expr(ExprView::BoolLit(true), sp);

    let inner_stmts: Vec<(StmtView, Span)> = match mode {
        0 => vec![
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init2 }, sp),
            (StmtView::Expr(call_take), sp),
        ],
        1 => vec![(StmtView::Expr(call_take), sp)],
        2 => vec![
            (StmtView::Expr(call_take), sp),
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init2 }, sp),
        ],
        _ => vec![
            (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::I32, init: lit2 }, sp),
        ],
    };
    let (then_start, then_len) = table.pod.push_stmts(&inner_stmts);
    let vg_after = table.pod.push_expr(ExprView::Var(g_sym), sp);
    let field_to_read = if mode == 4 {
        table.symbols.intern("missing")
    } else {
        id_sym
    };
    let read_field = table.pod.push_expr(
        ExprView::FieldAccess { base: vg_after, field: field_to_read },
        sp,
    );
    let fn_stmts = vec![
        (StmtView::Let { name: g_sym, mutable: false, ty: TypeId::struct_type(0), init: init1 }, sp),
        (
            StmtView::IfStmt {
                cond,
                then_start,
                then_len: then_len as u16,
                else_len: 0,
            },
            sp,
        ),
        (StmtView::Expr(read_field), sp),
    ];
    let (stmt_start, stmt_len) = table.pod.push_stmts(&fn_stmts);
    let f_sym = table.symbols.intern(fname);
    table.functions.push(FunctionDef {
        name: f_sym,
        name_span: sp,
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp,
    });
}

#[test]
fn test_sema_shadowed_inner_move_restores_outer_state_and_detects_real_moves() {
    let (mut t_ok, gs, ids, ts) = make_shadow_guard_table();
    push_shadow_guard_fn(&mut t_ok, "shadow_move_ok", gs, ids, ts, 0);
    let rep_ok = SemaAnalyzer::analyze(&t_ok);
    assert!(rep_ok.is_ok(), "Shadowed move must not leak to outer var: {:?}", rep_ok.diagnostics);

    let (mut t_un, gs, ids, ts) = make_shadow_guard_table();
    push_shadow_guard_fn(&mut t_un, "unshadowed_move_err", gs, ids, ts, 1);
    let rep_un = SemaAnalyzer::analyze(&t_un);
    assert!(
        rep_un.diagnostics.iter().any(|d| d.code == "E0382"),
        "Unshadowed inner move must report E0382: {:?}",
        rep_un.diagnostics
    );

    let (mut t_mts, gs, ids, ts) = make_shadow_guard_table();
    push_shadow_guard_fn(&mut t_mts, "move_then_shadow_err", gs, ids, ts, 2);
    let rep_mts = SemaAnalyzer::analyze(&t_mts);
    assert!(
        rep_mts.diagnostics.iter().any(|d| d.code == "E0382"),
        "Prior move before inner shadow must still report E0382: {:?}",
        rep_mts.diagnostics
    );

    let (mut t_ct, gs, ids, ts) = make_shadow_guard_table();
    push_shadow_guard_fn(&mut t_ct, "cross_type_ok", gs, ids, ts, 3);
    let rep_ct = SemaAnalyzer::analyze(&t_ct);
    assert!(rep_ct.is_ok(), "Cross-type shadow must restore outer struct: {:?}", rep_ct.diagnostics);

    let (mut t_badf, gs, ids, ts) = make_shadow_guard_table();
    push_shadow_guard_fn(&mut t_badf, "cross_type_bad_field", gs, ids, ts, 4);
    let rep_badf = SemaAnalyzer::analyze(&t_badf);
    assert!(
        rep_badf.diagnostics.iter().any(|d| d.code == "E0609"),
        "Restored outer struct must reject invalid field with E0609: {:?}",
        rep_badf.diagnostics
    );
}
