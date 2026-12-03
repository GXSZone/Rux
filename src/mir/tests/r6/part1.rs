use super::*;

#[test]
fn test_r5_1_elem_borrow_index_var_snapshot_prevents_double_free() {
    let mut t = AstTable::default();
    let grid_sym = t.symbols.intern("grid");
    let g0_sym = t.symbols.intern("g0");
    let g1_sym = t.symbols.intern("g1");
    let idx_sym = t.symbols.intern("idx");
    let row_sym = t.symbols.intern("row");

    let g0_var = t.pod.push_expr(ExprView::Var(g0_sym), sp());
    let g1_var = t.pod.push_expr(ExprView::Var(g1_sym), sp());
    let grid_var = t.pod.push_expr(ExprView::Var(grid_sym), sp());
    let idx_var = t.pod.push_expr(ExprView::Var(idx_sym), sp());
    let row_var = t.pod.push_expr(ExprView::Var(row_sym), sp());

    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let c55 = t.pod.push_expr(ExprView::IntLit(55), sp());
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());

    let vnew1 = call(&mut t, "Vec::new", &[]);
    let vnew2 = call(&mut t, "Vec::new", &[]);
    let vnew3 = call(&mut t, "Vec::new", &[]);
    let push_g0 = call(&mut t, "Vec::push", &[g0_var, c10]);
    let push_g1 = call(&mut t, "Vec::push", &[g1_var, c20]);
    let push_grid0 = call(&mut t, "Vec::push", &[grid_var, g0_var]);
    let push_grid1 = call(&mut t, "Vec::push", &[grid_var, g1_var]);

    let elem_ref = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: grid_sym,
            index: idx_var,
        },
        sp(),
    );
    let borrow_arg = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target: grid_sym,
        },
        sp(),
    );
    let elem_borrow = call(&mut t, "__elem_borrow", &[borrow_arg, elem_ref]);
    let push_row = call(&mut t, "Vec::push", &[row_var, c55]);

    let g0_elem = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: grid_sym,
            index: c0,
        },
        sp(),
    );
    let g1_elem = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: grid_sym,
            index: c1,
        },
        sp(),
    );
    let g0_len = call(&mut t, "Vec::len", &[g0_elem]);
    let g1_len = call(&mut t, "Vec::len", &[g1_elem]);
    let g0_v1 = t.pod.push_expr(
        ExprView::SliceIndex {
            base: g0_elem,
            index: c1,
        },
        sp(),
    );
    let g1_v0 = t.pod.push_expr(
        ExprView::SliceIndex {
            base: g1_elem,
            index: c0,
        },
        sp(),
    );
    let p1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Mul,
            lhs: g0_len,
            rhs: c100,
        },
        sp(),
    );
    let p2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Mul,
            lhs: g1_len,
            rhs: c10,
        },
        sp(),
    );
    let s1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: p1,
            rhs: p2,
        },
        sp(),
    );
    let s2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s1,
            rhs: g0_v1,
        },
        sp(),
    );
    let total = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s2,
            rhs: g1_v0,
        },
        sp(),
    );

    let vec_vec_ty = TypeId::vec_of(TypeId::VEC_I32);
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: grid_sym, mutable: true, ty: vec_vec_ty, init: vnew1 }, sp()),
        (StmtView::Let { name: g0_sym, mutable: true, ty: TypeId::VEC_I32, init: vnew2 }, sp()),
        (StmtView::Expr(push_g0), sp()),
        (StmtView::Let { name: g1_sym, mutable: true, ty: TypeId::VEC_I32, init: vnew3 }, sp()),
        (StmtView::Expr(push_g1), sp()),
        (StmtView::Expr(push_grid0), sp()),
        (StmtView::Expr(push_grid1), sp()),
        (StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::Let { name: row_sym, mutable: false, ty: TypeId::VEC_I32, init: elem_borrow }, sp()),
        (StmtView::Assign { target: idx_sym, value: c1 }, sp()),
        (StmtView::Expr(push_row), sp()),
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

    // g0_len(2)*100 + g1_len(1)*10 + g0[1](55) + g1[0](20) = 285
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("elem borrow snapshot failed");
        assert_eq!(ret, 285);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r5_2_noninline_recursive_mut_vec_and_elem_borrow_ptr_abi() {
    let mut t = AstTable::default();
    let holder_name = t.symbols.intern("Holder");
    let f_vals = t.symbols.intern("vals");
    t.structs.push(StructDef {
        name: holder_name,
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
    let holder_ty = TypeId::struct_type(0);

    // fn rec_bump(v: &mut Vec<i32>, n: i32) -> i32
    let pv = t.symbols.intern("v");
    let pn = t.symbols.intern("n");
    let pv_var = t.pod.push_expr(ExprView::Var(pv), sp());
    let pn_var = t.pod.push_expr(ExprView::Var(pn), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: pn_var, rhs: c0 }, sp());
    let push99 = call(&mut t, "Vec::push", &[pv_var, c99]);
    let vlen = call(&mut t, "Vec::len", &[pv_var]);
    let (ts, tl) = t.pod.push_stmts(&[
        (StmtView::Expr(push99), sp()),
        (StmtView::Return(vlen), sp()),
    ]);
    let n_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: pn_var, rhs: c1 }, sp());
    let rec_call = call(&mut t, "rec_bump", &[pv_var, n_sub_1]);
    let (rs, rl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec_call), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_bump"),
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

    // fn rec_inc(x: &mut i32, n: i32) -> i32
    let px = t.symbols.intern("x");
    let px_var = t.pod.push_expr(ExprView::Var(px), sp());
    let px_deref = t.pod.push_expr(ExprView::Deref(px_var), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let x_plus_7 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: px_deref, rhs: c7 }, sp());
    let (its, itl) = t.pod.push_stmts(&[
        (StmtView::DerefAssign { target: px, value: x_plus_7 }, sp()),
        (StmtView::Return(px_deref), sp()),
    ]);
    let rec_inc_call = call(&mut t, "rec_inc", &[px_var, n_sub_1]);
    let (irs, irl) = t.pod.push_stmts(&[
        (StmtView::IfStmt { cond, then_start: its, then_len: itl as u16, else_len: 0 }, sp()),
        (StmtView::Return(rec_inc_call), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("rec_inc"),
        name_span: sp(),
        params: vec![(px, TypeId::MUT_REF_I32), (pn, TypeId::I32)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: irs,
        stmt_len: irl,
        span: sp(),
    });
    t.set_fn_param_borrows(1, vec![Some(BorrowKind::Mutable), None]);

    // main():
    // items[0].vals = [10]; let r = &mut items[0].vals; let l1 = rec_bump(r, 10);
    // let mut v = [1]; let l2 = rec_bump(&mut v, 10);
    // let mut cnt = 5; let _ = rec_inc(&mut cnt, 10);
    // return l1 * 100 + items[0].vals[1] + l2 * 10 + v[1] + cnt
    let items_sym = t.symbols.intern("items");
    let iv_sym = t.symbols.intern("iv");
    let h_sym = t.symbols.intern("h");
    let r_sym = t.symbols.intern("r");
    let v_sym = t.symbols.intern("v");
    let cnt_sym = t.symbols.intern("cnt");
    let l1_sym = t.symbols.intern("l1");
    let l2_sym = t.symbols.intern("l2");

    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let iv_var = t.pod.push_expr(ExprView::Var(iv_sym), sp());
    let h_var = t.pod.push_expr(ExprView::Var(h_sym), sp());
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let cnt_var = t.pod.push_expr(ExprView::Var(cnt_sym), sp());
    let l1_var = t.pod.push_expr(ExprView::Var(l1_sym), sp());
    let l2_var = t.pod.push_expr(ExprView::Var(l2_sym), sp());

    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());

    let new_items = call(&mut t, "Vec::new", &[]);
    let new_iv = call(&mut t, "Vec::new", &[]);
    let push_iv = call(&mut t, "Vec::push", &[iv_var, c10]);
    let (hl, hll) = t.pod.push_expr_list(&[iv_var]);
    let h_init = t.pod.push_expr(ExprView::StructInit { struct_name: holder_name, list_start: hl, list_len: hll }, sp());
    let push_h = call(&mut t, "Vec::push", &[items_var, h_var]);

    let b_items = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: items_sym }, sp());
    let idx0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
    let idx0_vals = t.pod.push_expr(ExprView::FieldAccess { base: idx0, field: f_vals }, sp());
    let eb_vals = call(&mut t, "__elem_borrow", &[b_items, idx0_vals]);
    let call_l1 = call(&mut t, "rec_bump", &[r_var, c10]);

    let new_v = call(&mut t, "Vec::new", &[]);
    let push_v1 = call(&mut t, "Vec::push", &[v_var, c1]);
    let bv = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v_sym }, sp());
    let call_l2 = call(&mut t, "rec_bump", &[bv, c10]);

    let bcnt = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: cnt_sym }, sp());
    let call_inc = call(&mut t, "rec_inc", &[bcnt, c10]);

    let elem0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
    let elem0_vals = t.pod.push_expr(ExprView::FieldAccess { base: elem0, field: f_vals }, sp());
    let elem0_v1 = t.pod.push_expr(ExprView::SliceIndex { base: elem0_vals, index: c1 }, sp());
    let v_1 = t.pod.push_expr(ExprView::ArrayIndex { base: v_sym, index: c1 }, sp());

    let term1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: l1_var, rhs: c100 }, sp());
    let term2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: l2_var, rhs: c10 }, sp());
    let sum1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: term1, rhs: elem0_v1 }, sp());
    let sum2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum1, rhs: term2 }, sp());
    let sum3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum2, rhs: v_1 }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum3, rhs: cnt_var }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: items_sym, mutable: true, ty: TypeId::vec_of(holder_ty), init: new_items }, sp()),
        (StmtView::Let { name: iv_sym, mutable: true, ty: TypeId::VEC_I32, init: new_iv }, sp()),
        (StmtView::Expr(push_iv), sp()),
        (StmtView::Let { name: h_sym, mutable: false, ty: holder_ty, init: h_init }, sp()),
        (StmtView::Expr(push_h), sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::VEC_I32, init: eb_vals }, sp()),
        (StmtView::Let { name: l1_sym, mutable: false, ty: TypeId::I32, init: call_l1 }, sp()),
        (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: new_v }, sp()),
        (StmtView::Expr(push_v1), sp()),
        (StmtView::Let { name: l2_sym, mutable: false, ty: TypeId::I32, init: call_l2 }, sp()),
        (StmtView::Let { name: cnt_sym, mutable: true, ty: TypeId::I32, init: c5 }, sp()),
        (StmtView::Expr(call_inc), sp()),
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

    // l1(2)*100 + 99 + l2(2)*10 + 99 + 12 = 200 + 99 + 20 + 99 + 12 = 430
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let rec_bump_fn = m.functions.iter().find(|f| f.symbol_name == "rec_bump").unwrap();
        assert!(rec_bump_fn.insts.iter().any(|i| matches!(
            i,
            MirInst::Call { arg_start, arg_count, .. }
                if rec_bump_fn.call_args(*arg_start, *arg_count).iter().any(|e| e.is_ptr())
        )));
        assert!(rec_bump_fn.insts.iter().any(|i| matches!(i, MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. }))));
        assert!(rec_bump_fn.insts.iter().any(|i| matches!(i, MirInst::PtrOp(MirPtrOp::CopyFromPtr { .. }))));
        assert!(rec_bump_fn.insts.iter().any(|i| matches!(i, MirInst::PtrOp(MirPtrOp::CopyToPtr { .. }))));
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("non-inline recursive ptr abi failed");
        assert_eq!(ret, 430);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r5_3_match_3fields_wildcard_and_expr_block_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = register_drop_probe(&mut t);

    let multi_name = t.symbols.intern("Multi");
    let v_empty = t.symbols.intern("Empty");
    let v_triple = t.symbols.intern("Triple");
    let multi_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: multi_name,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: v_empty,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: v_triple,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![probe_ty, TypeId::STRING, TypeId::VEC_I32],
                span: sp(),
            },
        ],
        max_payload_slots: 13,
        total_slots: 14,
        span: sp(),
    });
    let multi_ty = TypeId::enum_type(multi_idx as u32);

    // m1 = Multi::Triple(DropProbe(1), String::from("abc"), [10, 20])
    let p1 = make_probe(&mut t, 1);
    let s1 = str_from(&mut t, "abc");
    let v1_sym = t.symbols.intern("v1");
    let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let v1_new = call(&mut t, "Vec::new", &[]);
    let v1_p1 = call(&mut t, "Vec::push", &[v1_var, c10]);
    let v1_p2 = call(&mut t, "Vec::push", &[v1_var, c20]);
    let (pl1, pl1_len) = t.pod.push_expr_list(&[p1, s1, v1_var]);
    let m1_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: multi_name,
            variant: v_triple,
            list_start: pl1,
            payload_len: pl1_len as u8,
        },
        sp(),
    );

    let m1_sym = t.symbols.intern("m1");
    let m1_var = t.pod.push_expr(ExprView::Var(m1_sym), sp());
    let bp_sym = t.symbols.intern("p");
    let bs_sym = t.symbols.intern("s");
    let bv_sym = t.symbols.intern("v");
    let bp_var = t.pod.push_expr(ExprView::Var(bp_sym), sp());
    let bs_var = t.pod.push_expr(ExprView::Var(bs_sym), sp());
    let bv_var = t.pod.push_expr(ExprView::Var(bv_sym), sp());
    let f_id = t.symbols.intern("id");
    let pid = t.pod.push_expr(ExprView::FieldAccess { base: bp_var, field: f_id }, sp());
    let slen = call(&mut t, "String::len", &[bs_var]);
    let vlen = call(&mut t, "Vec::len", &[bv_var]);
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let v_at_1 = t.pod.push_expr(ExprView::ArrayIndex { base: bv_sym, index: c1 }, sp());

    let tmp_sym = t.symbols.intern("tmp");
    let tmp_var = t.pod.push_expr(ExprView::Var(tmp_sym), sp());
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp());
    let tmp_init = str_from(&mut t, "x");
    let push_bang = call(&mut t, "String::push_str", &[tmp_var, bang]);
    let tmp_len = call(&mut t, "String::len", &[tmp_var]);
    let (blk_s, blk_l) = t.pod.push_stmts(&[
        (StmtView::Let { name: tmp_sym, mutable: true, ty: TypeId::STRING, init: tmp_init }, sp()),
        (StmtView::Expr(push_bang), sp()),
    ]);
    let a1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: pid, rhs: slen }, sp());
    let a2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a1, rhs: vlen }, sp());
    let a3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a2, rhs: v_at_1 }, sp());
    let tail1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a3, rhs: tmp_len }, sp());
    let blk1 = t.pod.push_expr(ExprView::Block { stmt_start: blk_s, stmt_len: blk_l as u16, tail: tail1 }, sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let (b1, b1c) = bind_list(&[bp_sym, bs_sym, bv_sym]);
    let (arms1_s, arms1_c) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: multi_name,
            variant_name: v_triple,
            is_wildcard: false,
            bindings: b1,
            binding_count: b1c,
            body: blk1,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
    ]);
    let match1 = t.pod.push_expr(ExprView::Match { scrutinee: m1_var, arm_start: arms1_s, arm_count: arms1_c }, sp());

    // m2 = Multi::Triple(DropProbe(2), String::from("xy"), [7])
    // match m2 { Multi::Triple(_, s2, v2) => { s2.len() + v2[0] }, _ => 0 }
    let p2 = make_probe(&mut t, 2);
    let s2 = str_from(&mut t, "xy");
    let v2_sym = t.symbols.intern("v2_src");
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let v2_new = call(&mut t, "Vec::new", &[]);
    let v2_p1 = call(&mut t, "Vec::push", &[v2_var, c7]);
    let (pl2, pl2_len) = t.pod.push_expr_list(&[p2, s2, v2_var]);
    let m2_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: multi_name,
            variant: v_triple,
            list_start: pl2,
            payload_len: pl2_len as u8,
        },
        sp(),
    );
    let m2_sym = t.symbols.intern("m2");
    let m2_var = t.pod.push_expr(ExprView::Var(m2_sym), sp());
    let bs2_sym = t.symbols.intern("s2");
    let bv2_sym = t.symbols.intern("v2");
    let bs2_var = t.pod.push_expr(ExprView::Var(bs2_sym), sp());
    let s2_len = call(&mut t, "String::len", &[bs2_var]);
    let v2_at_0 = t.pod.push_expr(ExprView::ArrayIndex { base: bv2_sym, index: c0 }, sp());
    let tail2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s2_len, rhs: v2_at_0 }, sp());
    let blk2 = t.pod.push_expr(ExprView::Block { stmt_start: 0, stmt_len: 0, tail: tail2 }, sp());
    let (b2, b2c) = bind_list(&[SymbolId::NONE, bs2_sym, bv2_sym]);
    let (arms2_s, arms2_c) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: multi_name,
            variant_name: v_triple,
            is_wildcard: false,
            bindings: b2,
            binding_count: b2c,
            body: blk2,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
    ]);
    let match2 = t.pod.push_expr(ExprView::Match { scrutinee: m2_var, arm_start: arms2_s, arm_count: arms2_c }, sp());

    // m3 = Multi::Triple(DropProbe(3), String::from("ok_"), [1])
    // let out_str: String = match m3 { Multi::Triple(p3, s3, _) => { let keep = s3; keep }, _ => String::from("no") };
    let p3 = make_probe(&mut t, 3);
    let s3 = str_from(&mut t, "ok_");
    let v3_new = call(&mut t, "Vec::new", &[]);
    let (pl3, pl3_len) = t.pod.push_expr_list(&[p3, s3, v3_new]);
    let m3_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: multi_name,
            variant: v_triple,
            list_start: pl3,
            payload_len: pl3_len as u8,
        },
        sp(),
    );
    let m3_sym = t.symbols.intern("m3");
    let m3_var = t.pod.push_expr(ExprView::Var(m3_sym), sp());
    let bp3_sym = t.symbols.intern("p3");
    let bs3_sym = t.symbols.intern("s3");
    let bs3_var = t.pod.push_expr(ExprView::Var(bs3_sym), sp());
    let keep_sym = t.symbols.intern("keep");
    let keep_var = t.pod.push_expr(ExprView::Var(keep_sym), sp());
    let (blk3_s, blk3_l) = t.pod.push_stmts(&[
        (StmtView::Let { name: keep_sym, mutable: false, ty: TypeId::STRING, init: bs3_var }, sp()),
    ]);
    let blk3 = t.pod.push_expr(ExprView::Block { stmt_start: blk3_s, stmt_len: blk3_l as u16, tail: keep_var }, sp());
    let fallback_s = str_from(&mut t, "no");
    let (b3, b3c) = bind_list(&[bp3_sym, bs3_sym, SymbolId::NONE]);
    let (arms3_s, arms3_c) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: multi_name,
            variant_name: v_triple,
            is_wildcard: false,
            bindings: b3,
            binding_count: b3c,
            body: blk3,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: fallback_s,
            span: sp(),
        },
    ]);
    let match3 = t.pod.push_expr(ExprView::Match { scrutinee: m3_var, arm_start: arms3_s, arm_count: arms3_c }, sp());

    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let out_sym = t.symbols.intern("out_str");
    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let out_var = t.pod.push_expr(ExprView::Var(out_sym), sp());
    let out_len = call(&mut t, "String::len", &[out_var]);
    let sum_12 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: r1_var, rhs: r2_var }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum_12, rhs: out_len }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: v1_sym, mutable: true, ty: TypeId::VEC_I32, init: v1_new }, sp()),
        (StmtView::Expr(v1_p1), sp()),
        (StmtView::Expr(v1_p2), sp()),
        (StmtView::Let { name: m1_sym, mutable: false, ty: multi_ty, init: m1_init }, sp()),
        (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::I32, init: match1 }, sp()),
        (StmtView::Let { name: v2_sym, mutable: true, ty: TypeId::VEC_I32, init: v2_new }, sp()),
        (StmtView::Expr(v2_p1), sp()),
        (StmtView::Let { name: m2_sym, mutable: false, ty: multi_ty, init: m2_init }, sp()),
        (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::I32, init: match2 }, sp()),
        (StmtView::Let { name: m3_sym, mutable: false, ty: multi_ty, init: m3_init }, sp()),
        (StmtView::Let { name: out_sym, mutable: false, ty: TypeId::STRING, init: match3 }, sp()),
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

    // r1 = 1 + 3 + 2 + 20 + 2 = 28; r2 = 2 + 7 = 9; out_len = 3; total = 40
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("3-field match + block failed");
        assert_eq!(ret, 40);
        assert_eq!(out, "D:1\nD:2\nD:3\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_r5_4_path_field_assign_with_indexed_prefix_scalar_and_string() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Item");
    let store_name = t.symbols.intern("Store");
    let f_id = t.symbols.intern("id");
    let f_name = t.symbols.intern("name");
    let f_items = t.symbols.intern("items");

    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_name, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(0);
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
    let store_ty = TypeId::struct_type(1);

    let items_sym = t.symbols.intern("items");
    let store_sym = t.symbols.intern("store");
    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let store_var = t.pod.push_expr(ExprView::Var(store_sym), sp());

    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());

    let s_a = str_from(&mut t, "a");
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let (il1, ill1) = t.pod.push_expr_list(&[c1, s_a]);
    let item1 = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: il1, list_len: ill1 }, sp());
    let new_items = call(&mut t, "Vec::new", &[]);
    let push_item1 = call(&mut t, "Vec::push", &[items_var, item1]);

    // items[0].id = 42; items[0].name = String::from("updated");
    let idx0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
    let items0_id = t.pod.push_expr(ExprView::FieldAccess { base: idx0, field: f_id }, sp());
    let items0_name = t.pod.push_expr(ExprView::FieldAccess { base: idx0, field: f_name }, sp());
    let s_upd = str_from(&mut t, "updated");

    // store.items[0].id = 100; store.items[0].name = String::from("store_ok");
    let s_b = str_from(&mut t, "b");
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let (il2, ill2) = t.pod.push_expr_list(&[c2, s_b]);
    let item2 = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: il2, list_len: ill2 }, sp());
    let sv_sym = t.symbols.intern("sv");
    let sv_var = t.pod.push_expr(ExprView::Var(sv_sym), sp());
    let new_sv = call(&mut t, "Vec::new", &[]);
    let push_item2 = call(&mut t, "Vec::push", &[sv_var, item2]);
    let (sl, sll) = t.pod.push_expr_list(&[sv_var]);
    let store_init = t.pod.push_expr(ExprView::StructInit { struct_name: store_name, list_start: sl, list_len: sll }, sp());
    let store_items = t.pod.push_expr(ExprView::FieldAccess { base: store_var, field: f_items }, sp());
    let store_idx0 = t.pod.push_expr(ExprView::SliceIndex { base: store_items, index: c0 }, sp());
    let store_id = t.pod.push_expr(ExprView::FieldAccess { base: store_idx0, field: f_id }, sp());
    let store_item_name = t.pod.push_expr(ExprView::FieldAccess { base: store_idx0, field: f_name }, sp());
    let s_store_ok = str_from(&mut t, "store_ok");

    let n1_len = call(&mut t, "String::len", &[items0_name]);
    let n2_len = call(&mut t, "String::len", &[store_item_name]);
    let sum1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: items0_id, rhs: store_id }, sp());
    let sum2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum1, rhs: n1_len }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum2, rhs: n2_len }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: items_sym, mutable: true, ty: TypeId::vec_of(item_ty), init: new_items }, sp()),
        (StmtView::Expr(push_item1), sp()),
        (StmtView::PathFieldAssign { target_expr: items0_id, value: c42 }, sp()),
        (StmtView::PathFieldAssign { target_expr: items0_name, value: s_upd }, sp()),
        (StmtView::Let { name: sv_sym, mutable: true, ty: TypeId::vec_of(item_ty), init: new_sv }, sp()),
        (StmtView::Expr(push_item2), sp()),
        (StmtView::Let { name: store_sym, mutable: true, ty: store_ty, init: store_init }, sp()),
        (StmtView::PathFieldAssign { target_expr: store_id, value: c100 }, sp()),
        (StmtView::PathFieldAssign { target_expr: store_item_name, value: s_store_ok }, sp()),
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

    // 42 + 100 + 7 ("updated") + 8 ("store_ok") = 157
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("indexed path assign failed");
        assert_eq!(ret, 157);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

