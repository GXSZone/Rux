use super::*;

#[test]
fn test_r5_6_dyn_subslice_copy_semantics_and_trim_slice_zero_leak() {
    let mut t = AstTable::default();
    let s_sym = t.symbols.intern("s");
    let t_sym = t.symbols.intern("t");
    let sub_sym = t.symbols.intern("sub");
    let s2_sym = t.symbols.intern("s2");
    let sl_sym = t.symbols.intern("sl");
    let sl2_sym = t.symbols.intern("sl2");
    let lit_sym = t.symbols.intern("lit_sub");

    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let t_var = t.pod.push_expr(ExprView::Var(t_sym), sp());
    let sub_var = t.pod.push_expr(ExprView::Var(sub_sym), sp());
    let s2_var = t.pod.push_expr(ExprView::Var(s2_sym), sp());
    let sl_var = t.pod.push_expr(ExprView::Var(sl_sym), sp());
    let sl2_var = t.pod.push_expr(ExprView::Var(sl2_sym), sp());
    let lit_var = t.pod.push_expr(ExprView::Var(lit_sym), sp());

    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let neg5 = t.pod.push_expr(ExprView::IntLit(-5), sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());

    let s_init = str_from(&mut t, "  hello_rux  ");
    let trim_s = call(&mut t, "__rux_str_trim", &[s_var]);
    let sub_init = t.pod.push_expr(ExprView::SubSlice { base: t_var, start: c1, end: c5 }, sp());
    let direct_trim_sub = t.pod.push_expr(ExprView::SubSlice { base: trim_s, start: c1, end: c5 }, sp());

    let s2_init = str_from(&mut t, "abc");
    let sl_init = t.pod.push_expr(ExprView::SubSlice { base: s2_var, start: c1, end: c3 }, sp());
    let clamped_sub = t.pod.push_expr(ExprView::SubSlice { base: s2_var, start: neg5, end: c99 }, sp());
    let clamped_len = t.pod.push_expr(ExprView::SliceLen(clamped_sub), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let tmp_slice_idx = t.pod.push_expr(ExprView::SliceIndex { base: clamped_sub, index: c0 }, sp());

    let hello_lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello")), sp());
    let lit_sub_init = t.pod.push_expr(ExprView::SubSlice { base: hello_lit, start: c1, end: c3 }, sp());

    let pipe = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("|")), sp());
    let l1 = t.pod.push_expr(ExprView::SliceLen(sub_var), sp());
    let l2 = t.pod.push_expr(ExprView::SliceLen(sl_var), sp());
    let l3 = t.pod.push_expr(ExprView::SliceLen(sl2_var), sp());
    let l4 = t.pod.push_expr(ExprView::SliceLen(lit_var), sp());
    let a1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: l1, rhs: l2 }, sp());
    let a2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a1, rhs: l3 }, sp());
    let a3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a2, rhs: l4 }, sp());
    let a4 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a3, rhs: clamped_len }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a4, rhs: tmp_slice_idx }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: t_sym, mutable: false, ty: TypeId::BYTES, init: trim_s }, sp()),
        (StmtView::Let { name: sub_sym, mutable: false, ty: TypeId::BYTES, init: sub_init }, sp()),
        (StmtView::Print { value: sub_var, newline: false }, sp()),
        (StmtView::Print { value: pipe, newline: false }, sp()),
        (StmtView::Print { value: direct_trim_sub, newline: false }, sp()),
        (StmtView::Print { value: pipe, newline: false }, sp()),
        (StmtView::Let { name: s2_sym, mutable: false, ty: TypeId::STRING, init: s2_init }, sp()),
        (StmtView::Let { name: sl_sym, mutable: false, ty: TypeId::BYTES, init: sl_init }, sp()),
        (StmtView::Let { name: sl2_sym, mutable: false, ty: TypeId::BYTES, init: sl_var }, sp()),
        (StmtView::Print { value: sl_var, newline: false }, sp()),
        (StmtView::Print { value: pipe, newline: false }, sp()),
        (StmtView::Print { value: sl2_var, newline: false }, sp()),
        (StmtView::Print { value: pipe, newline: false }, sp()),
        (StmtView::Let { name: lit_sym, mutable: false, ty: TypeId::BYTES, init: lit_sub_init }, sp()),
        (StmtView::Print { value: lit_var, newline: true }, sp()),
        (StmtView::Return(total), sp()),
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

    // 4 ("ello") + 2 ("bc") + 2 ("bc") + 2 ("el") + 3 ("abc") + 97 ('a') = 110
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("dyn subslice failed");
        assert_eq!(ret, 110);
        assert_eq!(out, "ello|ello|bc|bc|el\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r5_2_noninline_by_value_and_temp_borrow_agg_zero_leak() {
    let mut t = AstTable::default();
    // fn rec_consume_and_borrow(owned: String, borrowed: &String, n: i32) -> i32
    let po = t.symbols.intern("owned");
    let pb = t.symbols.intern("borrowed");
    let pn = t.symbols.intern("n");
    let po_var = t.pod.push_expr(ExprView::Var(po), sp());
    let pb_var = t.pod.push_expr(ExprView::Var(pb), sp());
    let pn_var = t.pod.push_expr(ExprView::Var(pn), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());

    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: pn_var, rhs: c0 }, sp());
    let lo = call(&mut t, "String::len", &[po_var]);
    let lb = call(&mut t, "String::len", &[pb_var]);
    let sum_len = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: lo, rhs: lb }, sp());
    let (ts, tl) = t.pod.push_stmts(&[(StmtView::Return(sum_len), sp())]);
    let n1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: pn_var, rhs: c1 }, sp());
    let temp_s = str_from(&mut t, "temp");
    let rec = call(&mut t, "rec_cb", &[po_var, temp_s, n1]);
    let (rs, rl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_cb"),
        name_span: sp(),
        params: vec![(po, TypeId::STRING), (pb, TypeId::STRING), (pn, TypeId::I32)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rs,
        stmt_len: rl,
        span: sp(),
    });
    t.set_fn_param_borrows(0, vec![None, Some(BorrowKind::Shared), None]);

    let s_sym = t.symbols.intern("s");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_init = str_from(&mut t, "hello_world");
    let temp_top = str_from(&mut t, "top");
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let res = call(&mut t, "rec_cb", &[s_var, temp_top, c10]);
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Return(res), sp()),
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

    // 11 ("hello_world") + 4 ("temp") = 15
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("by-value & temp borrow failed");
        assert_eq!(ret, 15);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r6_2_10_and_16_arg_noninline_recursive_mixed_ptr_and_scalar_zero_leak() {
    // Part A: 10-arg recursive function where arg 8 is `&mut Vec<i32>` and arg 9 is `&mut String`.
    let mut t = AstTable::default();
    let p_syms: Vec<SymbolId> = (0..8)
        .map(|i| t.symbols.intern(&format!("a{}", i)))
        .collect();
    let pv8 = t.symbols.intern("v8");
    let ps9 = t.symbols.intern("s9");
    let a0_var = t.pod.push_expr(ExprView::Var(p_syms[0]), sp());
    let a7_var = t.pod.push_expr(ExprView::Var(p_syms[7]), sp());
    let v8_var = t.pod.push_expr(ExprView::Var(pv8), sp());
    let s9_var = t.pod.push_expr(ExprView::Var(ps9), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: a7_var, rhs: c0 }, sp());
    let push77 = call(&mut t, "Vec::push", &[v8_var, c77]);
    let s_ok = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("_ok")), sp());
    let push_s = call(&mut t, "String::push_str", &[s9_var, s_ok]);
    let v8_len = call(&mut t, "Vec::len", &[v8_var]);
    let s9_len = call(&mut t, "String::len", &[s9_var]);
    let base_sum1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a0_var, rhs: v8_len }, sp());
    let base_sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: base_sum1, rhs: s9_len }, sp());
    let (ts, tl) = t.pod.push_stmts(&[
        (StmtView::Expr(push77), sp()),
        (StmtView::Expr(push_s), sp()),
        (StmtView::Return(base_sum), sp()),
    ]);
    let a7_sub = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: a7_var, rhs: c1 }, sp());
    let mut rec_args: Vec<ExprId> = p_syms[..7]
        .iter()
        .map(|&s| t.pod.push_expr(ExprView::Var(s), sp()))
        .collect();
    rec_args.push(a7_sub);
    rec_args.push(v8_var);
    rec_args.push(s9_var);
    let rec_call = call(&mut t, "rec10", &rec_args);
    let (rs, rl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec_call), sp()),
    ]);
    let mut params10: Vec<(SymbolId, TypeId)> = p_syms.iter().map(|&s| (s, TypeId::I32)).collect();
    params10.push((pv8, TypeId::VEC_I32));
    params10.push((ps9, TypeId::STRING));
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec10"),
        name_span: sp(),
        params: params10,
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rs,
        stmt_len: rl,
        span: sp(),
    });
    t.set_fn_param_borrows(
        0,
        vec![
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(BorrowKind::Mutable),
            Some(BorrowKind::Mutable),
        ],
    );

    // Part B: 16-arg recursive function where arg 14 is `&mut Vec<i32>` and arg 15 is `n: i32`.
    let q_syms: Vec<SymbolId> = (0..14)
        .map(|i| t.symbols.intern(&format!("q{}", i)))
        .collect();
    let qv14 = t.symbols.intern("v14");
    let qn15 = t.symbols.intern("n15");
    let qv14_var = t.pod.push_expr(ExprView::Var(qv14), sp());
    let qn15_var = t.pod.push_expr(ExprView::Var(qn15), sp());
    let cond16 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: qn15_var, rhs: c0 }, sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let push99 = call(&mut t, "Vec::push", &[qv14_var, c99]);
    let qv14_len = call(&mut t, "Vec::len", &[qv14_var]);
    let mut acc_expr = qv14_len;
    for &qs in &q_syms {
        let qv = t.pod.push_expr(ExprView::Var(qs), sp());
        acc_expr = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_expr, rhs: qv }, sp());
    }
    let (ts16, tl16) = t.pod.push_stmts(&[
        (StmtView::Expr(push99), sp()),
        (StmtView::Return(acc_expr), sp()),
    ]);
    let n15_sub = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: qn15_var, rhs: c1 }, sp());
    let mut rec16_args: Vec<ExprId> = q_syms
        .iter()
        .map(|&s| t.pod.push_expr(ExprView::Var(s), sp()))
        .collect();
    rec16_args.push(qv14_var);
    rec16_args.push(n15_sub);
    let rec16_call = call(&mut t, "rec16", &rec16_args);
    let (rs16, rl16) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond: cond16, then_start: ts16, then_len: tl16 as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec16_call), sp()),
    ]);
    let mut params16: Vec<(SymbolId, TypeId)> = q_syms.iter().map(|&s| (s, TypeId::I32)).collect();
    params16.push((qv14, TypeId::VEC_I32));
    params16.push((qn15, TypeId::I32));
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec16"),
        name_span: sp(),
        params: params16,
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rs16,
        stmt_len: rl16,
        span: sp(),
    });
    let mut b16 = vec![None; 16];
    b16[14] = Some(BorrowKind::Mutable);
    t.set_fn_param_borrows(1, b16);

    let mv1_sym = t.symbols.intern("mv1");
    let ms1_sym = t.symbols.intern("ms1");
    let mv2_sym = t.symbols.intern("mv2");
    let mv1_var = t.pod.push_expr(ExprView::Var(mv1_sym), sp());
    let ms1_var = t.pod.push_expr(ExprView::Var(ms1_sym), sp());
    let mv1_init = call(&mut t, "Vec::new", &[]);
    let ms1_init = str_from(&mut t, "p9");
    let mv2_init = call(&mut t, "Vec::new", &[]);

    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let b_mv1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: mv1_sym }, sp());
    let b_ms1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: ms1_sym }, sp());
    let b_mv2 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: mv2_sym }, sp());
    let call10 = call(&mut t, "rec10", &[c10, c1, c1, c1, c1, c1, c1, c9, b_mv1, b_ms1]);
    let mut c16_args: Vec<ExprId> = (1..=14)
        .map(|k| t.pod.push_expr(ExprView::IntLit(k), sp()))
        .collect();
    c16_args.push(b_mv2);
    c16_args.push(c9);
    let call16 = call(&mut t, "rec16", &c16_args);

    let mv1_len = call(&mut t, "Vec::len", &[mv1_var]);
    let ms1_len = call(&mut t, "String::len", &[ms1_var]);
    let mv2_at_0 = t.pod.push_expr(ExprView::ArrayIndex { base: mv2_sym, index: c0 }, sp());
    let r10_sym = t.symbols.intern("r10");
    let r16_sym = t.symbols.intern("r16");
    let r10_var = t.pod.push_expr(ExprView::Var(r10_sym), sp());
    let r16_var = t.pod.push_expr(ExprView::Var(r16_sym), sp());
    let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: r10_var, rhs: r16_var }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: mv1_len }, sp());
    let s3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s2, rhs: ms1_len }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s3, rhs: mv2_at_0 }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: mv1_sym, mutable: true, ty: TypeId::VEC_I32, init: mv1_init }, sp()),
        (StmtView::Let { name: ms1_sym, mutable: true, ty: TypeId::STRING, init: ms1_init }, sp()),
        (StmtView::Let { name: mv2_sym, mutable: true, ty: TypeId::VEC_I32, init: mv2_init }, sp()),
        (StmtView::Let { name: r10_sym, mutable: false, ty: TypeId::I32, init: call10 }, sp()),
        (StmtView::Let { name: r16_sym, mutable: false, ty: TypeId::I32, init: call16 }, sp()),
        (StmtView::Print { value: ms1_var, newline: true }, sp()),
        (StmtView::Return(total), sp()),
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

    // r10 = 10 + 1 + 5 = 16; r16 = (1+..+14)=105 + 1 = 106; mv1_len=1; ms1_len=5; mv2[0]=99 -> 227
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let rec10_fn = m.functions.iter().find(|f| f.symbol_name == "rec10").unwrap();
        assert!(rec10_fn.insts.iter().any(|i| matches!(
            i,
            MirInst::Call { arg_start, arg_count: 10, .. }
                if rec10_fn.call_args(*arg_start, 10).iter().enumerate().all(|(idx, e)| e.is_ptr() == (idx == 8 || idx == 9))
        )));
        let rec16_fn = m.functions.iter().find(|f| f.symbol_name == "rec16").unwrap();
        assert!(rec16_fn.insts.iter().any(|i| matches!(
            i,
            MirInst::Call { arg_start, arg_count: 16, .. }
                if rec16_fn.call_args(*arg_start, 16).iter().enumerate().all(|(idx, e)| e.is_ptr() == (idx == 14))
        )));
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("10/16-arg recursion failed");
        assert_eq!(ret, 227);
        assert_eq!(out, "p9_ok\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r6_3_promoted_dyn_str_loop_branch_self_subslice_and_pure_lit_zero_bloat() {
    let mut t = AstTable::default();
    let s_sym = t.symbols.intern("s");
    let t_sym = t.symbols.intern("t");
    let cur_sym = t.symbols.intern("cur");
    let i_sym = t.symbols.intern("i");
    let cur2_sym = t.symbols.intern("cur2");

    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let t_var = t.pod.push_expr(ExprView::Var(t_sym), sp());
    let cur_var = t.pod.push_expr(ExprView::Var(cur_sym), sp());
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let cur2_var = t.pod.push_expr(ExprView::Var(cur2_sym), sp());

    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
    let c6 = t.pod.push_expr(ExprView::IntLit(6), sp());

    let s_init = str_from(&mut t, "  abcdefgh  ");
    let trim_s = call(&mut t, "__rux_str_trim", &[s_var]);
    let lit_init = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("init")), sp());

    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: i_var, rhs: c4 }, sp());
    let i_plus_3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_var, rhs: c3 }, sp());
    let sub_t = t.pod.push_expr(ExprView::SubSlice { base: t_var, start: i_var, end: i_plus_3 }, sp());
    let i_plus_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_var, rhs: c1 }, sp());
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::Assign { target: cur_sym, value: sub_t }, sp()),
        (StmtView::Assign { target: i_sym, value: i_plus_1 }, sp()),
    ]);

    // Branch reassign + self-subslice: cur2 = "init"; if true { cur2 = &t[2..6]; } cur2 = &cur2[1..3];
    let sub_2_6 = t.pod.push_expr(ExprView::SubSlice { base: t_var, start: c2, end: c6 }, sp());
    let (ifs, ifl) = t.pod.push_stmts(&[(StmtView::Assign { target: cur2_sym, value: sub_2_6 }, sp())]);
    let self_sub = t.pod.push_expr(ExprView::SubSlice { base: cur2_var, start: c1, end: c3 }, sp());

    let pipe = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("|")), sp());
    let len1 = t.pod.push_expr(ExprView::SliceLen(cur_var), sp());
    let len2 = t.pod.push_expr(ExprView::SliceLen(cur2_var), sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: len1, rhs: len2 }, sp());
    let cond_true = t.pod.push_expr(ExprView::BoolLit(true), sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: t_sym, mutable: false, ty: TypeId::STR, init: trim_s }, sp()),
        (StmtView::Let { name: cur_sym, mutable: true, ty: TypeId::STR, init: lit_init }, sp()),
        (StmtView::Let { name: i_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::While { cond, body_start: ws, body_len: wl }, sp()),
        (StmtView::Let { name: cur2_sym, mutable: true, ty: TypeId::STR, init: lit_init }, sp()),
        (StmtView::IfStmt { cond: cond_true, then_start: ifs, then_len: ifl as u16, else_len: 0 }, sp()),
        (StmtView::Assign { target: cur2_sym, value: self_sub }, sp()),
        (StmtView::Print { value: cur_var, newline: false }, sp()),
        (StmtView::Print { value: pipe, newline: false }, sp()),
        (StmtView::Print { value: cur2_var, newline: true }, sp()),
        (StmtView::Return(total), sp()),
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

    // Pure-literal function must NOT promote `&str` to DynString (0 heap ops).
    let plit_sym = t.symbols.intern("p");
    let plit_var = t.pod.push_expr(ExprView::Var(plit_sym), sp());
    let la = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
    let lb = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("beta")), sp());
    let plen = t.pod.push_expr(ExprView::SliceLen(plit_var), sp());
    let (ps, pl) = t.pod.push_stmts(&[
        (StmtView::Let { name: plit_sym, mutable: true, ty: TypeId::STR, init: la }, sp()),
        (StmtView::Assign { target: plit_sym, value: lb }, sp()),
        (StmtView::Return(plen), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("pure_lit"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ps,
        stmt_len: pl,
        span: sp(),
    });

    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let pure_fn = m.functions.iter().find(|f| f.symbol_name == "pure_lit").unwrap();
        assert!(!pure_fn.insts.iter().any(|inst| matches!(inst, MirInst::VecOp(_))));
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("promoted dyn str failed");
        assert_eq!(ret, 5);
        assert_eq!(out, "def|de\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r6_4_user_drop_at_inline_depth_8_noninline_fallback() {
    let mut t = AstTable::default();
    let probe_ty = register_drop_probe(&mut t);

    // fn deep_ref(v: &Vec<i32>, n: i32) -> i32
    let pv = t.symbols.intern("v");
    let pn = t.symbols.intern("n");
    let pp = t.symbols.intern("p");
    let pv_var = t.pod.push_expr(ExprView::Var(pv), sp());
    let pn_var = t.pod.push_expr(ExprView::Var(pn), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let probe_name = t.symbols.intern("DropProbe");
    let bv = call(&mut t, "Vec::new", &[]);
    let (pl, pll) = t.pod.push_expr_list(&[pn_var, bv]);
    let p_init_n = t.pod.push_expr(
        ExprView::StructInit { struct_name: probe_name, list_start: pl, list_len: pll },
        sp(),
    );

    let cond0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: pn_var, rhs: c0 }, sp());
    let vlen = call(&mut t, "Vec::len", &[pv_var]);
    let (t0s, t0l) = t.pod.push_stmts(&[(StmtView::Return(vlen), sp())]);

    let n_sub = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: pn_var, rhs: c1 }, sp());
    let rec_call = call(&mut t, "deep_ref", &[pv_var, n_sub]);
    let cond3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: pn_var, rhs: c3 }, sp());
    let n_plus_rec = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: pn_var, rhs: rec_call }, sp());
    let (t3s, t3l) = t.pod.push_stmts(&[(StmtView::Return(n_plus_rec), sp())]);
    let (fs, fl) = t.pod.push_stmts(&[
        (StmtView::Let { name: pp, mutable: false, ty: probe_ty, init: p_init_n }, sp()),
        (StmtView::IfStmt { cond: cond0, then_start: t0s, then_len: t0l as u16, else_len: 0 }, sp()),
        (StmtView::IfStmt { cond: cond3, then_start: t3s, then_len: t3l as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec_call), sp()),
    ]);
    let df_idx = t.functions.len();
    t.functions.push(FunctionDef {
        name: t.symbols.intern("deep_ref"),
        name_span: sp(),
        params: vec![(pv, TypeId::VEC_I32), (pn, TypeId::I32)],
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
    t.set_fn_param_borrows(df_idx, vec![Some(BorrowKind::Shared), None]);

    let mv = t.symbols.intern("mv");
    let mv_var = t.pod.push_expr(ExprView::Var(mv), sp());
    let mv_init = call(&mut t, "Vec::new", &[]);
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let push42 = call(&mut t, "Vec::push", &[mv_var, c42]);
    let b_mv = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: mv }, sp());
    let call_deep = call(&mut t, "deep_ref", &[b_mv, c10]);
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: mv, mutable: true, ty: TypeId::VEC_I32, init: mv_init }, sp()),
        (StmtView::Expr(push42), sp()),
        (StmtView::Return(call_deep), sp()),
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
        let main_fn = m.functions.iter().find(|f| f.symbol_name == "main").unwrap();
        assert!(main_fn.callees.iter().any(|c| c == "DropProbe::drop"));
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("depth-8 UserDrop fallback failed");
        assert_eq!(ret, 4);
        assert_eq!(out, "D:0\nD:1\nD:2\nD:3\nD:4\nD:5\nD:6\nD:7\nD:8\nD:9\nD:10\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r6_6_nested_multi_hop_elem_borrow_writeback_noninline() {
    let mut t = AstTable::default();
    let sub_name = t.symbols.intern("Sub");
    let item_name = t.symbols.intern("Item");
    let store_name = t.symbols.intern("Store");
    let f_vals = t.symbols.intern("vals");
    let f_sub = t.symbols.intern("sub");
    let f_items = t.symbols.intern("items");

    t.structs.push(StructDef {
        name: sub_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_vals,
            ty: TypeId::VEC_I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let sub_ty = TypeId::struct_type(0);
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_sub,
            ty: TypeId::vec_of(sub_ty),
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(1);
    t.structs.push(StructDef {
        name: store_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_items,
            ty: TypeId::vec_of(item_ty),
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let store_ty = TypeId::struct_type(2);

    // Non-inline recursive helper `rec_push(v: &mut Vec<i32>, n: i32) -> i32`
    let pv = t.symbols.intern("v");
    let pn = t.symbols.intern("n");
    let pv_var = t.pod.push_expr(ExprView::Var(pv), sp());
    let pn_var = t.pod.push_expr(ExprView::Var(pn), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: pn_var, rhs: c0 }, sp());
    let push42 = call(&mut t, "Vec::push", &[pv_var, c42]);
    let vlen = call(&mut t, "Vec::len", &[pv_var]);
    let (ts, tl) = t.pod.push_stmts(&[(StmtView::Expr(push42), sp()), (StmtView::Return(vlen), sp())]);
    let n1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: pn_var, rhs: c1 }, sp());
    let rec = call(&mut t, "rec_push", &[pv_var, n1]);
    let (rs, rl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_push"),
        name_span: sp(),
        params: vec![(pv, TypeId::VEC_I32), (pn, TypeId::I32)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rs,
        stmt_len: rl,
        span: sp(),
    });
    t.set_fn_param_borrows(0, vec![Some(BorrowKind::Mutable), None]);

    let vs_sym = t.symbols.intern("vs");
    let sub_sym = t.symbols.intern("sb");
    let svec_sym = t.symbols.intern("sv");
    let item_sym = t.symbols.intern("it");
    let ivec_sym = t.symbols.intern("iv");
    let st_sym = t.symbols.intern("st");
    let i_sym = t.symbols.intern("i");
    let j_sym = t.symbols.intern("j");
    let r_sym = t.symbols.intern("r");

    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let sub_var = t.pod.push_expr(ExprView::Var(sub_sym), sp());
    let svec_var = t.pod.push_expr(ExprView::Var(svec_sym), sp());
    let item_var = t.pod.push_expr(ExprView::Var(item_sym), sp());
    let ivec_var = t.pod.push_expr(ExprView::Var(ivec_sym), sp());
    let st_var = t.pod.push_expr(ExprView::Var(st_sym), sp());
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let j_var = t.pod.push_expr(ExprView::Var(j_sym), sp());
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());

    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let new_vs = call(&mut t, "Vec::new", &[]);
    let push_vs = call(&mut t, "Vec::push", &[vs_var, c7]);
    let (sl1, sll1) = t.pod.push_expr_list(&[vs_var]);
    let sub_init = t.pod.push_expr(ExprView::StructInit { struct_name: sub_name, list_start: sl1, list_len: sll1 }, sp());
    let new_svec = call(&mut t, "Vec::new", &[]);
    let push_svec = call(&mut t, "Vec::push", &[svec_var, sub_var]);
    let (sl2, sll2) = t.pod.push_expr_list(&[svec_var]);
    let item_init = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: sl2, list_len: sll2 }, sp());
    let new_ivec = call(&mut t, "Vec::new", &[]);
    let push_ivec = call(&mut t, "Vec::push", &[ivec_var, item_var]);
    let (sl3, sll3) = t.pod.push_expr_list(&[ivec_var]);
    let st_init = t.pod.push_expr(ExprView::StructInit { struct_name: store_name, list_start: sl3, list_len: sll3 }, sp());

    let bf_items = t.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Mutable, base: st_sym, field: f_items }, sp());
    let st_items = t.pod.push_expr(ExprView::FieldAccess { base: st_var, field: f_items }, sp());
    let idx_i = t.pod.push_expr(ExprView::SliceIndex { base: st_items, index: i_var }, sp());
    let item_sub = t.pod.push_expr(ExprView::FieldAccess { base: idx_i, field: f_sub }, sp());
    let idx_j = t.pod.push_expr(ExprView::SliceIndex { base: item_sub, index: j_var }, sp());
    let sub_vals = t.pod.push_expr(ExprView::FieldAccess { base: idx_j, field: f_vals }, sp());
    let eb = call(&mut t, "__elem_borrow", &[bf_items, sub_vals]);
    let call_rec = call(&mut t, "rec_push", &[r_var, c9]);

    let st_items0 = t.pod.push_expr(ExprView::SliceIndex { base: st_items, index: c0 }, sp());
    let st_sub0 = t.pod.push_expr(ExprView::FieldAccess { base: st_items0, field: f_sub }, sp());
    let st_sub00 = t.pod.push_expr(ExprView::SliceIndex { base: st_sub0, index: c0 }, sp());
    let st_vals00 = t.pod.push_expr(ExprView::FieldAccess { base: st_sub00, field: f_vals }, sp());
    let elem1 = t.pod.push_expr(ExprView::SliceIndex { base: st_vals00, index: c1 }, sp());
    let ret_sym = t.symbols.intern("ret_len");
    let ret_var = t.pod.push_expr(ExprView::Var(ret_sym), sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: ret_var, rhs: elem1 }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::VEC_I32, init: new_vs }, sp()),
        (StmtView::Expr(push_vs), sp()),
        (StmtView::Let { name: sub_sym, mutable: false, ty: sub_ty, init: sub_init }, sp()),
        (StmtView::Let { name: svec_sym, mutable: true, ty: TypeId::vec_of(sub_ty), init: new_svec }, sp()),
        (StmtView::Expr(push_svec), sp()),
        (StmtView::Let { name: item_sym, mutable: false, ty: item_ty, init: item_init }, sp()),
        (StmtView::Let { name: ivec_sym, mutable: true, ty: TypeId::vec_of(item_ty), init: new_ivec }, sp()),
        (StmtView::Expr(push_ivec), sp()),
        (StmtView::Let { name: st_sym, mutable: true, ty: store_ty, init: st_init }, sp()),
        (StmtView::Let { name: i_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::Let { name: j_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::VEC_I32, init: eb }, sp()),
        (StmtView::Assign { target: i_sym, value: c1 }, sp()),
        (StmtView::Assign { target: j_sym, value: c1 }, sp()),
        (StmtView::Let { name: ret_sym, mutable: false, ty: TypeId::I32, init: call_rec }, sp()),
        (StmtView::Return(total), sp()),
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

    // ret_len(2) + st.items[0].sub[0].vals[1](42) = 44
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("nested elem borrow failed");
        assert_eq!(ret, 44);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}
