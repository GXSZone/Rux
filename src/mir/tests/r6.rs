use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef, TraitImplDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirInst, MirLowerer, MirPtrOp, MirVm};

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
    let s = table.pod.push_expr(ExprView::StrLit(table.symbols.intern(lit)), sp());
    call(table, "String::from", &[s])
}

fn bind_list(syms: &[SymbolId]) -> ([SymbolId; 8], u8) {
    let mut out = [SymbolId::NONE; 8];
    let cnt = syms.len().min(8);
    out[..cnt].copy_from_slice(&syms[..cnt]);
    (out, cnt as u8)
}

fn register_drop_probe(t: &mut AstTable) -> TypeId {
    let struct_name = t.symbols.intern("DropProbe");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: struct_name,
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
                ty: TypeId::VEC_I32,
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
    let sty = TypeId::struct_type(sidx as u32);
    t.set_struct_has_drop(sidx, true);

    let self_sym = t.symbols.intern("self");
    let self_var = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let id_expr = t.pod.push_expr(
        ExprView::FieldAccess {
            base: self_var,
            field: f_id,
        },
        sp(),
    );
    let pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("D:")), sp());
    let (ds, dl) = t.pod.push_stmts(&[
        (
            StmtView::Print {
                value: pfx,
                newline: false,
            },
            sp(),
        ),
        (
            StmtView::Print {
                value: id_expr,
                newline: true,
            },
            sp(),
        ),
    ]);
    let drop_sym = t.symbols.intern("DropProbe::drop");
    t.functions.push(FunctionDef {
        name: drop_sym,
        name_span: sp(),
        params: vec![(self_sym, sty)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(sidx),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ds,
        stmt_len: dl,
        span: sp(),
    });
    let trait_drop = t.symbols.intern("Drop");
    t.trait_impls.push(TraitImplDef {
        trait_name: trait_drop,
        struct_name,
        implemented_methods: vec![drop_sym],
        span: sp(),
    });
    sty
}

fn make_probe(t: &mut AstTable, id_val: i32) -> ExprId {
    let sname = t.symbols.intern("DropProbe");
    let iv = t.pod.push_expr(ExprView::IntLit(id_val), sp());
    let bv = call(t, "Vec::new", &[]);
    let (ls, ll) = t.pod.push_expr_list(&[iv, bv]);
    t.pod.push_expr(
        ExprView::StructInit {
            struct_name: sname,
            list_start: ls,
            list_len: ll,
        },
        sp(),
    )
}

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
        assert!(rec_bump_fn.insts.iter().any(|i| matches!(i, MirInst::Call { ptr_arg_mask, .. } if *ptr_arg_mask != 0)));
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
            MirInst::Call { arg_count: 10, ptr_arg_mask, .. } if *ptr_arg_mask == ((1 << 8) | (1 << 9))
        )));
        let rec16_fn = m.functions.iter().find(|f| f.symbol_name == "rec16").unwrap();
        assert!(rec16_fn.insts.iter().any(|i| matches!(
            i,
            MirInst::Call { arg_count: 16, ptr_arg_mask, .. } if *ptr_arg_mask == (1 << 14)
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
