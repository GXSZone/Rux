use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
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

fn str_lit(table: &mut AstTable, lit: &str) -> ExprId {
    let sym = table.symbols.intern(lit);
    table.pod.push_expr(ExprView::StrLit(sym), sp())
}

fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let s = str_lit(table, lit);
    call(table, "String::from", &[s])
}

fn subslice(table: &mut AstTable, base: ExprId, start: i32, end: i32) -> ExprId {
    let s = table.pod.push_expr(ExprView::IntLit(start), sp());
    let e = table.pod.push_expr(ExprView::IntLit(end), sp());
    table.pod.push_expr(ExprView::SubSlice { base, start: s, end: e }, sp())
}

fn assert_o0_o2_zero_leak(t: &AstTable, expected_ret: i32, expected_out: &str) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("MirVm execution failed");
        assert_eq!(ret, expected_ret, "ret mismatch at {:?}", opt);
        assert_eq!(out, expected_out, "stdout mismatch at {:?}", opt);
        assert_eq!(audit.live_allocs, 0, "live_allocs != 0 at {:?}", opt);
        assert_eq!(audit.live_bytes, 0, "live_bytes != 0 at {:?}", opt);
        assert_eq!(audit.double_frees, 0, "double_frees != 0 at {:?}", opt);
        assert_eq!(audit.use_after_frees, 0, "use_after_frees != 0 at {:?}", opt);
    }
}

#[test]
fn test_r7_c1_borrow_string_field_alias_elem_and_readonly_control_zero_double_free() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Item");
    let f_name = t.symbols.intern("name");
    let item_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_name,
            ty: TypeId::STRING,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(item_sidx as u32);

    let s_sym = t.symbols.intern("s");
    let t_sym = t.symbols.intern("t");
    let it_sym = t.symbols.intern("it");
    let vs_sym = t.symbols.intern("vs");
    let r_sym = t.symbols.intern("r");
    let c1_sym = t.symbols.intern("cur1");
    let c2_sym = t.symbols.intern("cur2");
    let c3_sym = t.symbols.intern("cur3");
    let c4_sym = t.symbols.intern("cur4");

    let s_init = str_from(&mut t, "abcdef");
    let t_init = str_from(&mut t, "0123456");
    let it_name_init = str_from(&mut t, "wxyz12");
    let (sl, sll) = t.pod.push_expr_list(&[it_name_init]);
    let it_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: item_name,
            list_start: sl,
            list_len: sll,
        },
        sp(),
    );
    let vs_init = call(&mut t, "Vec::new", &[]);
    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let vs_elem = str_from(&mut t, "vec012");
    let vs_push = call(&mut t, "Vec::push", &[vs_var, vs_elem]);

    let t_var = t.pod.push_expr(ExprView::Var(t_sym), sp());
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let c1_var = t.pod.push_expr(ExprView::Var(c1_sym), sp());
    let c2_var = t.pod.push_expr(ExprView::Var(c2_sym), sp());
    let c3_var = t.pod.push_expr(ExprView::Var(c3_sym), sp());
    let c4_var = t.pod.push_expr(ExprView::Var(c4_sym), sp());

    let borrow_s = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp(),
    );
    let borrow_it_name = t.pod.push_expr(
        ExprView::BorrowField {
            kind: BorrowKind::Shared,
            base: it_sym,
            field: f_name,
        },
        sp(),
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let vs_idx0 = t.pod.push_expr(
        ExprView::SliceIndex {
            base: vs_var,
            index: c0,
        },
        sp(),
    );
    let borrow_vs = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: vs_sym,
        },
        sp(),
    );
    let eb_vs0 = call(&mut t, "__elem_borrow", &[borrow_vs, vs_idx0]);

    let init_lit1 = str_lit(&mut t, "init");
    let init_lit2 = str_lit(&mut t, "init");
    let init_lit3 = str_lit(&mut t, "init");
    let init_lit4 = str_lit(&mut t, "init");
    let sub_t_15_a = subslice(&mut t, t_var, 1, 5);
    let sub_t_14 = subslice(&mut t, t_var, 1, 4);
    let sub_t_15_b = subslice(&mut t, t_var, 1, 5);
    let sub_t_15_c = subslice(&mut t, t_var, 1, 5);

    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let b_false = t.pod.push_expr(ExprView::BoolLit(false), sp());
    let borrow_t = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: t_sym,
        },
        sp(),
    );
    let ro_if_t = t.pod.push_expr(
        ExprView::If {
            cond: b_true,
            then_expr: borrow_s,
            else_expr: borrow_t,
            has_else: true,
        },
        sp(),
    );
    let ro_if_f = t.pod.push_expr(
        ExprView::If {
            cond: b_false,
            then_expr: borrow_s,
            else_expr: borrow_t,
            has_else: true,
        },
        sp(),
    );
    let sub_t_15_d = subslice(&mut t, t_var, 1, 5);
    let mix_if = t.pod.push_expr(
        ExprView::If {
            cond: b_false,
            then_expr: borrow_s,
            else_expr: sub_t_15_d,
            has_else: true,
        },
        sp(),
    );

    let ret_val = t.pod.push_expr(ExprView::IntLit(0), sp());
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: t_sym, mutable: false, ty: TypeId::STRING, init: t_init }, sp()),
        (StmtView::Let { name: it_sym, mutable: false, ty: item_ty, init: it_init }, sp()),
        (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vs_init }, sp()),
        (StmtView::Expr(vs_push), sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::UNKNOWN, init: borrow_s }, sp()),
        // 1) cur1 = &s -> &t[1..5]
        (StmtView::Let { name: c1_sym, mutable: true, ty: TypeId::STR, init: init_lit1 }, sp()),
        (StmtView::Assign { target: c1_sym, value: borrow_s }, sp()),
        (StmtView::Print { value: c1_var, newline: true }, sp()),
        (StmtView::Assign { target: c1_sym, value: sub_t_15_a }, sp()),
        (StmtView::Print { value: c1_var, newline: true }, sp()),
        // 2) cur2 = &it.name -> &t[1..4]
        (StmtView::Let { name: c2_sym, mutable: true, ty: TypeId::STR, init: init_lit2 }, sp()),
        (StmtView::Assign { target: c2_sym, value: borrow_it_name }, sp()),
        (StmtView::Print { value: c2_var, newline: true }, sp()),
        (StmtView::Assign { target: c2_sym, value: sub_t_14 }, sp()),
        (StmtView::Print { value: c2_var, newline: true }, sp()),
        // 3) cur3 = r -> &t[1..5]
        (StmtView::Let { name: c3_sym, mutable: true, ty: TypeId::STR, init: init_lit3 }, sp()),
        (StmtView::Assign { target: c3_sym, value: r_var }, sp()),
        (StmtView::Print { value: c3_var, newline: true }, sp()),
        (StmtView::Assign { target: c3_sym, value: sub_t_15_b }, sp()),
        (StmtView::Print { value: c3_var, newline: true }, sp()),
        // 4) cur4 = &vs[0] -> &t[1..5]
        (StmtView::Let { name: c4_sym, mutable: true, ty: TypeId::STR, init: init_lit4 }, sp()),
        (StmtView::Assign { target: c4_sym, value: eb_vs0 }, sp()),
        (StmtView::Print { value: c4_var, newline: true }, sp()),
        (StmtView::Assign { target: c4_sym, value: sub_t_15_c }, sp()),
        (StmtView::Print { value: c4_var, newline: true }, sp()),
        // 5) Read-only borrow control + mixed branch
        (StmtView::Print { value: ro_if_t, newline: true }, sp()),
        (StmtView::Print { value: ro_if_f, newline: true }, sp()),
        (StmtView::Print { value: mix_if, newline: true }, sp()),
        (StmtView::Return(ret_val), sp()),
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

    let expected = "abcdef\n1234\nwxyz12\n123\nabcdef\n1234\nvec012\n1234\nabcdef\n0123456\n1234\n";
    assert_o0_o2_zero_leak(&t, 0, expected);
}

#[test]
fn test_r7_c2_promoted_borrow_init_and_str_param_inline_and_noninline_zero_leak() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Item");
    let f_name = t.symbols.intern("name");
    let item_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_name,
            ty: TypeId::STRING,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(item_sidx as u32);

    // Helper: fn helper_rec(n: i32, x: &str, t: &String) -> i32 {
    //   if n <= 0 { let mut cur = x; cur = &t[1..4]; println!("{}", cur); return 1; }
    //   helper_rec(n - 1, x, t)
    // }
    let hn = t.symbols.intern("n");
    let hx = t.symbols.intern("x");
    let ht = t.symbols.intern("t");
    let hcur = t.symbols.intern("cur");
    let hn_var = t.pod.push_expr(ExprView::Var(hn), sp());
    let hx_var = t.pod.push_expr(ExprView::Var(hx), sp());
    let ht_var = t.pod.push_expr(ExprView::Var(ht), sp());
    let hcur_var = t.pod.push_expr(ExprView::Var(hcur), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let hcond = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Le,
            lhs: hn_var,
            rhs: c0,
        },
        sp(),
    );
    let hsub = subslice(&mut t, ht_var, 1, 4);
    let (hts, htl) = t.pod.push_stmts(&[
        (StmtView::Let { name: hcur, mutable: true, ty: TypeId::UNKNOWN, init: hx_var }, sp()),
        (StmtView::Assign { target: hcur, value: hsub }, sp()),
        (StmtView::Print { value: hcur_var, newline: true }, sp()),
        (StmtView::Return(c1), sp()),
    ]);
    let hn_m1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: hn_var,
            rhs: c1,
        },
        sp(),
    );
    let hrec = call(&mut t, "helper_rec", &[hn_m1, hx_var, ht_var]);
    let (hs, hl) = t.pod.push_stmts(&[
        (
            StmtView::IfStmt {
                cond: hcond,
                then_start: hts,
                then_len: htl as u16,
                else_len: 0,
            },
            sp(),
        ),
        (StmtView::Return(hrec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("helper_rec"),
        name_span: sp(),
        params: vec![(hn, TypeId::I32), (hx, TypeId::STR), (ht, TypeId::STRING)],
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
    t.set_fn_param_borrows(0, vec![None, None, Some(BorrowKind::Shared)]);

    let s_sym = t.symbols.intern("s");
    let t_sym = t.symbols.intern("t");
    let it_sym = t.symbols.intern("it");
    let cur1_sym = t.symbols.intern("cur1");
    let cur2_sym = t.symbols.intern("cur2");
    let cur3_sym = t.symbols.intern("cur3");

    let s_init = str_from(&mut t, "init_s");
    let t_init = str_from(&mut t, "012345");
    let it_name_init = str_from(&mut t, "it_name");
    let (sl, sll) = t.pod.push_expr_list(&[it_name_init]);
    let it_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: item_name,
            list_start: sl,
            list_len: sll,
        },
        sp(),
    );
    let t_var = t.pod.push_expr(ExprView::Var(t_sym), sp());
    let cur1_var = t.pod.push_expr(ExprView::Var(cur1_sym), sp());
    let cur2_var = t.pod.push_expr(ExprView::Var(cur2_sym), sp());
    let cur3_var = t.pod.push_expr(ExprView::Var(cur3_sym), sp());

    let borrow_s = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp(),
    );
    let borrow_t = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: t_sym,
        },
        sp(),
    );
    let borrow_it_name = t.pod.push_expr(
        ExprView::BorrowField {
            kind: BorrowKind::Shared,
            base: it_sym,
            field: f_name,
        },
        sp(),
    );
    let sub1 = subslice(&mut t, t_var, 1, 5);
    let sub2 = subslice(&mut t, t_var, 1, 5);
    let sub3 = subslice(&mut t, t_var, 1, 5);
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let lit_arg = str_lit(&mut t, "lit");
    let call_inline = call(&mut t, "helper_rec", &[c0, borrow_s, borrow_t]);
    let call_noninline_lit = call(&mut t, "helper_rec", &[c9, lit_arg, borrow_t]);

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: t_sym, mutable: false, ty: TypeId::STRING, init: t_init }, sp()),
        (StmtView::Let { name: it_sym, mutable: false, ty: item_ty, init: it_init }, sp()),
        // 1) Explicit &str: let mut cur1: &str = &s; cur1 = &t[1..5];
        (StmtView::Let { name: cur1_sym, mutable: true, ty: TypeId::STR, init: borrow_s }, sp()),
        (StmtView::Assign { target: cur1_sym, value: sub1 }, sp()),
        (StmtView::Print { value: cur1_var, newline: true }, sp()),
        // 2) Untyped: let mut cur2 = &s; cur2 = &t[1..5];
        (StmtView::Let { name: cur2_sym, mutable: true, ty: TypeId::UNKNOWN, init: borrow_s }, sp()),
        (StmtView::Assign { target: cur2_sym, value: sub2 }, sp()),
        (StmtView::Print { value: cur2_var, newline: true }, sp()),
        // 3) Untyped field: let mut cur3 = &it.name; cur3 = &t[1..5];
        (StmtView::Let { name: cur3_sym, mutable: true, ty: TypeId::UNKNOWN, init: borrow_it_name }, sp()),
        (StmtView::Assign { target: cur3_sym, value: sub3 }, sp()),
        (StmtView::Print { value: cur3_var, newline: true }, sp()),
        // 4) Inline &str param (&s) + Non-inline &str param (literal)
        (StmtView::Expr(call_inline), sp()),
        (StmtView::Return(call_noninline_lit), sp()),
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

    assert_o0_o2_zero_leak(&t, 1, "1234\n1234\n1234\n123\n123\n");
}

#[test]
fn test_r7_1_noninline_sret_subslice_trim_10args_mix_tail_and_discard() {
    let mut t = AstTable::default();
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());

    // 1) rec_str(n: i32, s: &String) -> &str (tail expr recursion)
    let fn_rec_str = t.functions.len();
    let rn = t.symbols.intern("n");
    let rs = t.symbols.intern("s");
    let rn_var = t.pod.push_expr(ExprView::Var(rn), sp());
    let rs_var = t.pod.push_expr(ExprView::Var(rs), sp());
    let rcond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: rn_var, rhs: c0 }, sp());
    let rsub = subslice(&mut t, rs_var, 1, 5);
    let (rts, rtl) = t.pod.push_stmts(&[(StmtView::Return(rsub), sp())]);
    let rn_m1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: rn_var, rhs: c1 }, sp());
    let rrec = call(&mut t, "rec_str", &[rn_m1, rs_var]);
    let (rms, rml) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: rcond, then_start: rts, then_len: rtl as u16, else_len: 0 }, sp()),
        (StmtView::Expr(rrec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_str"),
        name_span: sp(),
        params: vec![(rn, TypeId::I32), (rs, TypeId::STRING)],
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rms,
        stmt_len: rml,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_rec_str, vec![None, Some(BorrowKind::Shared)]);

    // 2) noninline_trim(n: i32, s: &String) -> &str
    let fn_trim = t.functions.len();
    let tn = t.symbols.intern("n");
    let ts_sym = t.symbols.intern("s");
    let tn_var = t.pod.push_expr(ExprView::Var(tn), sp());
    let ts_var = t.pod.push_expr(ExprView::Var(ts_sym), sp());
    let tcond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: tn_var, rhs: c0 }, sp());
    let trimmed = call(&mut t, "__rux_str_trim", &[ts_var]);
    let (tts, ttl) = t.pod.push_stmts(&[(StmtView::Return(trimmed), sp())]);
    let tn_m1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: tn_var, rhs: c1 }, sp());
    let trec = call(&mut t, "noninline_trim", &[tn_m1, ts_var]);
    let (tms, tml) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: tcond, then_start: tts, then_len: ttl as u16, else_len: 0 }, sp()),
        (StmtView::Return(trec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("noninline_trim"),
        name_span: sp(),
        params: vec![(tn, TypeId::I32), (ts_sym, TypeId::STRING)],
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: tms,
        stmt_len: tml,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_trim, vec![None, Some(BorrowKind::Shared)]);

    // 3) get_sub_10(a0..a7, n, s: &String) -> &str (10 params + 1 implicit sret = 11 args)
    let fn_10 = t.functions.len();
    let p_names: Vec<_> = (0..8).map(|i| t.symbols.intern(&format!("p{}", i))).collect();
    let pn = t.symbols.intern("n");
    let ps = t.symbols.intern("s");
    let pn_var = t.pod.push_expr(ExprView::Var(pn), sp());
    let ps_var = t.pod.push_expr(ExprView::Var(ps), sp());
    let cond10 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: pn_var, rhs: c0 }, sp());
    let sub10 = subslice(&mut t, ps_var, 1, 5);
    let (ts10, tl10) = t.pod.push_stmts(&[(StmtView::Return(sub10), sp())]);
    let pn_m1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: pn_var, rhs: c1 }, sp());
    let mut rec10_args: Vec<ExprId> = p_names.iter().map(|&sym| t.pod.push_expr(ExprView::Var(sym), sp())).collect();
    rec10_args.push(pn_m1);
    rec10_args.push(ps_var);
    let rec10 = call(&mut t, "get_sub_10", &rec10_args);
    let (ms10, ml10) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: cond10, then_start: ts10, then_len: tl10 as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec10), sp()),
    ]);
    let mut params10: Vec<_> = p_names.iter().map(|&sym| (sym, TypeId::I32)).collect();
    params10.push((pn, TypeId::I32));
    params10.push((ps, TypeId::STRING));
    t.functions.push(FunctionDef {
        name: t.symbols.intern("get_sub_10"),
        name_span: sp(),
        params: params10,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms10,
        stmt_len: ml10,
        span: sp(),
    });
    let mut borrows10 = vec![None; 9];
    borrows10.push(Some(BorrowKind::Shared));
    t.set_fn_param_borrows(fn_10, borrows10);

    // 4) rec_mix(n: i32, s: &String) -> &str { if n <= 0 { return "fallback"; } if n == 1 { return &s[1..5]; } rec_mix(n - 1, s) }
    let fn_mix = t.functions.len();
    let mn = t.symbols.intern("n");
    let ms_sym = t.symbols.intern("s");
    let mn_var = t.pod.push_expr(ExprView::Var(mn), sp());
    let ms_var = t.pod.push_expr(ExprView::Var(ms_sym), sp());
    let mcond0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: mn_var, rhs: c0 }, sp());
    let mcond1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: mn_var, rhs: c1 }, sp());
    let fb_lit = str_lit(&mut t, "fallback");
    let (mts0, mtl0) = t.pod.push_stmts(&[(StmtView::Return(fb_lit), sp())]);
    let msub = subslice(&mut t, ms_var, 1, 5);
    let (mts1, mtl1) = t.pod.push_stmts(&[(StmtView::Return(msub), sp())]);
    let mn_m1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: mn_var, rhs: c1 }, sp());
    let mrec = call(&mut t, "rec_mix", &[mn_m1, ms_var]);
    let (mms, mml) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: mcond0, then_start: mts0, then_len: mtl0 as u16, else_len: 0 }, sp()),
        (StmtView::IfStmt { cond: mcond1, then_start: mts1, then_len: mtl1 as u16, else_len: 0 }, sp()),
        (StmtView::Expr(mrec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_mix"),
        name_span: sp(),
        params: vec![(mn, TypeId::I32), (ms_sym, TypeId::STRING)],
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: mms,
        stmt_len: mml,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_mix, vec![None, Some(BorrowKind::Shared)]);

    // main
    let s_sym = t.symbols.intern("s");
    let ws_sym = t.symbols.intern("ws");
    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let r3_sym = t.symbols.intern("r3");
    let cur_sym = t.symbols.intern("cur");
    let m0_sym = t.symbols.intern("m0");
    let m9_sym = t.symbols.intern("m9");

    let s_init = str_from(&mut t, "0123456789");
    let ws_init = str_from(&mut t, "  hello_rux  ");
    let bs = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s_sym }, sp());
    let bws = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: ws_sym }, sp());

    let call_p3 = call(&mut t, "rec_str", &[c9, bs]);
    let call_p5 = call(&mut t, "noninline_trim", &[c9, bws]);
    let mut args10 = vec![c1; 8];
    args10.push(c9);
    args10.push(bs);
    let call_p2 = call(&mut t, "get_sub_10", &args10);

    let init_cur = str_lit(&mut t, "init");
    let call_p5_02 = call(&mut t, "rec_str", &[c9, bs]);
    let call_mix_0 = call(&mut t, "rec_mix", &[c0, bs]);
    let call_mix_9 = call(&mut t, "rec_mix", &[c9, bs]);
    let call_discard = call(&mut t, "rec_mix", &[c9, bs]);

    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let r3_var = t.pod.push_expr(ExprView::Var(r3_sym), sp());
    let cur_var = t.pod.push_expr(ExprView::Var(cur_sym), sp());
    let m0_var = t.pod.push_expr(ExprView::Var(m0_sym), sp());
    let m9_var = t.pod.push_expr(ExprView::Var(m9_sym), sp());
    let r1_len = t.pod.push_expr(ExprView::SliceLen(r1_var), sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: ws_sym, mutable: false, ty: TypeId::STRING, init: ws_init }, sp()),
        (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::STR, init: call_p3 }, sp()),
        (StmtView::Print { value: r1_var, newline: true }, sp()),
        (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::STR, init: call_p5 }, sp()),
        (StmtView::Print { value: r2_var, newline: true }, sp()),
        (StmtView::Let { name: r3_sym, mutable: false, ty: TypeId::STR, init: call_p2 }, sp()),
        (StmtView::Print { value: r3_var, newline: true }, sp()),
        (StmtView::Let { name: cur_sym, mutable: true, ty: TypeId::STR, init: init_cur }, sp()),
        (StmtView::Assign { target: cur_sym, value: call_p5_02 }, sp()),
        (StmtView::Print { value: cur_var, newline: true }, sp()),
        (StmtView::Let { name: m0_sym, mutable: false, ty: TypeId::STR, init: call_mix_0 }, sp()),
        (StmtView::Print { value: m0_var, newline: true }, sp()),
        (StmtView::Let { name: m9_sym, mutable: false, ty: TypeId::STR, init: call_mix_9 }, sp()),
        (StmtView::Print { value: m9_var, newline: true }, sp()),
        (StmtView::Expr(call_discard), sp()),
        (StmtView::Return(r1_len), sp()),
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

    assert_o0_o2_zero_leak(&t, 4, "1234\nhello_rux\n1234\n1234\nfallback\n1234\n");
}
