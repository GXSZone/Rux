use super::*;
use crate::core::pod_ast::{
    EnumDef, EnumVariantDef, FunctionDef, MatchArm, StructDef, StructFieldDef,
};
use crate::core::BinaryOp;

fn bind2(a: SymbolId, b: SymbolId) -> [SymbolId; 8] {
    [
        a,
        b,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn push_call(table: &mut AstTable, name: &str, args: &[ExprId], sp: Span) -> ExprId {
    let callee = table.symbols.intern(name);
    let (ls, ac) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee,
            list_start: ls,
            arg_count: ac,
        },
        sp,
    )
}

fn add_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    borrows: Vec<Option<BorrowKind>>,
    muts: Vec<bool>,
    stmts: Vec<(StmtView, Span)>,
) {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: sym,
        name_span: Span::new(0, 4),
        params,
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
    if !borrows.is_empty() {
        table.set_fn_param_borrows(idx, borrows);
    }
    if !muts.is_empty() {
        table.set_fn_param_muts(idx, muts);
    }
}

#[test]
fn test_r6_5_let_mut_move_init_and_block_match_arm_borrow() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);

    let box_sym = table.symbols.intern("BoxData");
    let id_sym = table.symbols.intern("id");
    let buf_sym = table.symbols.intern("buf");
    table.structs.push(StructDef {
        name: box_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: id_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: buf_sym,
                ty: TypeId::VEC_I32,
                offset_bytes: 8,
                slot_index: 1,
                span: sp,
            },
        ],
        size_bytes: 40,
        align_bytes: 8,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let box_ty = TypeId::struct_type(0);

    let holder_sym = table.symbols.intern("Holder");
    let pair_sym = table.symbols.intern("Pair");
    let empty_sym = table.symbols.intern("Empty");
    table.enums.push(EnumDef {
        name: holder_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef {
                name: empty_sym,
                name_span: sp,
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp,
            },
            EnumVariantDef {
                name: pair_sym,
                name_span: sp,
                discriminant: 1,
                payload_types: vec![TypeId::STRING, TypeId::VEC_I32],
                span: sp,
            },
        ],
        max_payload_slots: 8,
        total_slots: 9,
        span: sp,
    });
    let holder_ty = TypeId::enum_type(0);

    let v_arg = table.symbols.intern("v");
    add_fn(
        &mut table,
        "push_val",
        vec![(v_arg, TypeId::MUT_REF_I32)],
        vec![Some(BorrowKind::Mutable)],
        vec![false],
        vec![],
    );

    let vals_sym = table.symbols.intern("vals");
    let mv_sym = table.symbols.intern("mv");
    let s_sym = table.symbols.intern("s");
    let h_sym = table.symbols.intern("h");
    let b_sym = table.symbols.intern("b");
    let imm_sym = table.symbols.intern("imm");
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let str_new = push_call(&mut table, "String::new", &[], sp);
    let (bls, bll) = table.pod.push_expr_list(&[lit1, vec_new]);
    let box_init = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: box_sym,
            list_start: bls,
            list_len: bll,
        },
        sp,
    );
    let (els, ell) = table.pod.push_expr_list(&[str_new, vec_new]);
    let pair_init = table.pod.push_expr(
        ExprView::EnumInit {
            enum_name: holder_sym,
            variant: pair_sym,
            list_start: els,
            payload_len: ell as u8,
        },
        sp,
    );

    let e_vals = table.pod.push_expr(ExprView::Var(vals_sym), sp);
    let bor_mv = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target: mv_sym,
        },
        sp,
    );
    let call_push_mv = push_call(&mut table, "push_val", &[bor_mv], sp);
    let e_b = table.pod.push_expr(ExprView::Var(b_sym), sp);
    let e_h = table.pod.push_expr(ExprView::Var(h_sym), sp);

    // Block match arm with untyped `let mut mv = vals; push_val(&mut mv);`
    let (arm_s1, arm_l1) = table.pod.push_stmts(&[
        (
            StmtView::Let {
                name: mv_sym,
                mutable: true,
                ty: TypeId::UNKNOWN,
                init: e_vals,
            },
            sp,
        ),
        (StmtView::Expr(call_push_mv), sp),
    ]);
    let blk_arm1 = table.pod.push_expr(
        ExprView::Block {
            stmt_start: arm_s1,
            stmt_len: arm_l1 as u16,
            tail: lit1,
        },
        sp,
    );
    let (ma1_s, ma1_c) = table.pod.push_match_arms(&[
        MatchArm {
            enum_name: holder_sym,
            variant_name: pair_sym,
            is_wildcard: false,
            bindings: bind2(s_sym, vals_sym),
            binding_count: 2,
            body: blk_arm1,
            span: sp,
        },
        MatchArm {
            enum_name: holder_sym,
            variant_name: empty_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: lit0,
            span: sp,
        },
    ]);
    let m1 = table.pod.push_expr(
        ExprView::Match {
            scrutinee: e_h,
            arm_start: ma1_s,
            arm_count: ma1_c,
        },
        sp,
    );

    // Block match arm with explicit `let mut mv: Vec<i32> = vals; push_val(&mut mv);`
    let (arm_s2, arm_l2) = table.pod.push_stmts(&[
        (
            StmtView::Let {
                name: mv_sym,
                mutable: true,
                ty: TypeId::VEC_I32,
                init: e_vals,
            },
            sp,
        ),
        (StmtView::Expr(call_push_mv), sp),
    ]);
    let blk_arm2 = table.pod.push_expr(
        ExprView::Block {
            stmt_start: arm_s2,
            stmt_len: arm_l2 as u16,
            tail: lit1,
        },
        sp,
    );
    let (ma2_s, ma2_c) = table.pod.push_match_arms(&[
        MatchArm {
            enum_name: holder_sym,
            variant_name: pair_sym,
            is_wildcard: false,
            bindings: bind2(s_sym, vals_sym),
            binding_count: 2,
            body: blk_arm2,
            span: sp,
        },
        MatchArm {
            enum_name: holder_sym,
            variant_name: empty_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: lit0,
            span: sp,
        },
    ]);
    let m2 = table.pod.push_expr(
        ExprView::Match {
            scrutinee: e_h,
            arm_start: ma2_s,
            arm_count: ma2_c,
        },
        sp,
    );

    let e_mv = table.pod.push_expr(ExprView::Var(mv_sym), sp);
    let re_assign_mv = push_call(&mut table, "Vec::new", &[], sp);
    let mut_mv_id = table.pod.push_expr(
        ExprView::FieldAccess {
            base: e_mv,
            field: id_sym,
        },
        sp,
    );

    // Valid: `let mut mv = non_copy_struct; &mut mv`, block match arms, and `StmtView::Move` inner shadowing.
    let cond_true = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let shadowed_dst = table.symbols.intern("mv");
    let (if_s, if_l) = table.pod.push_stmts(&[
        (StmtView::Move { source: b_sym, dest: shadowed_dst }, sp),
    ]);

    add_fn(
        &mut table,
        "valid_let_mut_moves",
        vec![],
        vec![],
        vec![],
        vec![
            (
                StmtView::Let {
                    name: h_sym,
                    mutable: false,
                    ty: holder_ty,
                    init: pair_init,
                },
                sp,
            ),
            (StmtView::Expr(m1), sp),
            (
                StmtView::Let {
                    name: h_sym,
                    mutable: false,
                    ty: holder_ty,
                    init: pair_init,
                },
                sp,
            ),
            (StmtView::Expr(m2), sp),
            (
                StmtView::Let {
                    name: vals_sym,
                    mutable: false,
                    ty: TypeId::VEC_I32,
                    init: vec_new,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: mv_sym,
                    mutable: true,
                    ty: TypeId::VEC_I32,
                    init: e_vals,
                },
                sp,
            ),
            (StmtView::Expr(call_push_mv), sp),
            (
                StmtView::Assign {
                    target: mv_sym,
                    value: re_assign_mv,
                },
                sp,
            ),
            (StmtView::Expr(call_push_mv), sp),
            (
                StmtView::Let {
                    name: b_sym,
                    mutable: false,
                    ty: box_ty,
                    init: box_init,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: mv_sym,
                    mutable: true,
                    ty: box_ty,
                    init: e_b,
                },
                sp,
            ),
            (
                StmtView::Expr(bor_mv),
                sp,
            ),
            (StmtView::Expr(mut_mv_id), sp),
            (
                StmtView::Let {
                    name: b_sym,
                    mutable: false,
                    ty: box_ty,
                    init: box_init,
                },
                sp,
            ),
            (
                StmtView::IfStmt {
                    cond: cond_true,
                    then_start: if_s,
                    then_len: if_l as u16,
                    else_len: 0,
                },
                sp,
            ),
        ],
    );

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(
        ok_rep.is_ok(),
        "Expected valid let mut moves and block match arms to pass, got: {:?}",
        ok_rep.diagnostics
    );

    // Negative: `let imm = vals; &mut imm` -> E0596, and `StmtView::Move` reuse -> E0382.
    let mut bad_table = AstTable::default();
    bad_table.structs = table.structs.clone();
    let v_imm = bad_table.symbols.intern("imm");
    let v_vals = bad_table.symbols.intern("vals");
    let v_src = bad_table.symbols.intern("src");
    let v_dst = bad_table.symbols.intern("dst");
    let e_v_vals = bad_table.pod.push_expr(ExprView::Var(v_vals), sp);
    let e_bor_imm = bad_table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target: v_imm,
        },
        sp,
    );
    let e_v_src = bad_table.pod.push_expr(ExprView::Var(v_src), sp);
    let bad_vec_new = push_call(&mut bad_table, "Vec::new", &[], sp);
    let bad_box_init = {
        let l1 = bad_table.pod.push_expr(ExprView::IntLit(1), sp);
        let vn = push_call(&mut bad_table, "Vec::new", &[], sp);
        let (ls, ll) = bad_table.pod.push_expr_list(&[l1, vn]);
        bad_table.pod.push_expr(
            ExprView::StructInit {
                struct_name: bad_table.symbols.intern("BoxData"),
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    add_fn(
        &mut bad_table,
        "bad_let_imm_and_move_reuse",
        vec![],
        vec![],
        vec![],
        vec![
            (
                StmtView::Let {
                    name: v_vals,
                    mutable: false,
                    ty: TypeId::VEC_I32,
                    init: bad_vec_new,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: v_imm,
                    mutable: false,
                    ty: TypeId::VEC_I32,
                    init: e_v_vals,
                },
                sp,
            ),
            (StmtView::Expr(e_bor_imm), sp),
            (
                StmtView::Let {
                    name: v_src,
                    mutable: false,
                    ty: box_ty,
                    init: bad_box_init,
                },
                sp,
            ),
            (
                StmtView::Move {
                    source: v_src,
                    dest: v_dst,
                },
                sp,
            ),
            (StmtView::Expr(e_v_src), sp),
        ],
    );
    let bad_rep = SemaAnalyzer::analyze(&bad_table);
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0596"),
        "Expected E0596 for immutable `let imm = vals; &mut imm`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Expected E0382 for using source after StmtView::Move: {:?}",
        bad_rep.diagnostics
    );
    let _ = imm_sym;
}

#[test]
fn test_r6_6_loop_elem_borrow_mut_and_multi_hop_nested_elem_borrow() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);

    let leaf_sym = table.symbols.intern("Leaf");
    let vals_sym = table.symbols.intern("vals");
    let mid_sym = table.symbols.intern("Mid");
    let sub_sym = table.symbols.intern("sub");
    let root_sym = table.symbols.intern("Root");
    let items_sym = table.symbols.intern("items");

    table.structs.push(StructDef {
        name: leaf_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: vals_sym,
            ty: TypeId::VEC_I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 32,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    let leaf_ty = TypeId::struct_type(0);
    table.structs.push(StructDef {
        name: mid_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: sub_sym,
            ty: TypeId::vec_of(leaf_ty),
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 32,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    let mid_ty = TypeId::struct_type(1);
    table.structs.push(StructDef {
        name: root_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: items_sym,
            ty: TypeId::vec_of(mid_ty),
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 32,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    let root_ty = TypeId::struct_type(2);

    let grid_sym = table.symbols.intern("grid");
    let i_sym = table.symbols.intern("i");
    let j_sym = table.symbols.intern("j");
    let r_sym = table.symbols.intern("r");
    let st_sym = table.symbols.intern("st");

    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit3 = table.pod.push_expr(ExprView::IntLit(3), sp);
    let lit42 = table.pod.push_expr(ExprView::IntLit(42), sp);
    let e_i = table.pod.push_expr(ExprView::Var(i_sym), sp);
    let e_j = table.pod.push_expr(ExprView::Var(j_sym), sp);
    let e_r = table.pod.push_expr(ExprView::Var(r_sym), sp);

    let cond_lt3 = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: e_i,
            rhs: lit3,
        },
        sp,
    );
    let i_plus1 = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_i,
            rhs: lit1,
        },
        sp,
    );
    let b_grid = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target: grid_sym,
        },
        sp,
    );
    let grid_i = table.pod.push_expr(
        ExprView::ArrayIndex {
            base: grid_sym,
            index: e_i,
        },
        sp,
    );
    let eb_grid_i = push_call(&mut table, "__elem_borrow", &[b_grid, grid_i], sp);
    let push_r_42 = push_call(&mut table, "Vec::push", &[e_r, lit42], sp);
    let (w_start, w_len) = table.pod.push_stmts(&[
        (
            StmtView::Let {
                name: r_sym,
                mutable: false,
                ty: TypeId::UNKNOWN,
                init: eb_grid_i,
            },
            sp,
        ),
        (
            StmtView::Assign {
                target: i_sym,
                value: i_plus1,
            },
            sp,
        ),
        (StmtView::Expr(push_r_42), sp),
    ]);

    // Multi-hop: `let r = &mut st.items[i].sub[j].vals; i = i + 1; r.push(42);`
    let bf_st_items = table.pod.push_expr(
        ExprView::BorrowField {
            kind: BorrowKind::Mutable,
            base: st_sym,
            field: items_sym,
        },
        sp,
    );
    let e_st = table.pod.push_expr(ExprView::Var(st_sym), sp);
    let st_items = table.pod.push_expr(
        ExprView::FieldAccess {
            base: e_st,
            field: items_sym,
        },
        sp,
    );
    let st_items_i = table.pod.push_expr(
        ExprView::SliceIndex {
            base: st_items,
            index: e_i,
        },
        sp,
    );
    let st_items_i_sub = table.pod.push_expr(
        ExprView::FieldAccess {
            base: st_items_i,
            field: sub_sym,
        },
        sp,
    );
    let st_items_i_sub_j = table.pod.push_expr(
        ExprView::SliceIndex {
            base: st_items_i_sub,
            index: e_j,
        },
        sp,
    );
    let st_items_i_sub_j_vals = table.pod.push_expr(
        ExprView::FieldAccess {
            base: st_items_i_sub_j,
            field: vals_sym,
        },
        sp,
    );
    let eb_nested = push_call(&mut table, "__elem_borrow", &[bf_st_items, st_items_i_sub_j_vals], sp);

    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let (r_ls, r_ll) = table.pod.push_expr_list(&[vec_new]);
    let root_init = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: root_sym,
            list_start: r_ls,
            list_len: r_ll,
        },
        sp,
    );

    add_fn(
        &mut table,
        "valid_r6_6_loop_and_nested_elem_borrow",
        vec![],
        vec![],
        vec![],
        vec![
            (
                StmtView::Let {
                    name: grid_sym,
                    mutable: true,
                    ty: TypeId::vec_of(TypeId::VEC_I32),
                    init: vec_new,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: i_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: lit0,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: j_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: lit0,
                },
                sp,
            ),
            (
                StmtView::While {
                    cond: cond_lt3,
                    body_start: w_start,
                    body_len: w_len,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: st_sym,
                    mutable: true,
                    ty: root_ty,
                    init: root_init,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: r_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: eb_nested,
                },
                sp,
            ),
            (
                StmtView::Assign {
                    target: i_sym,
                    value: i_plus1,
                },
                sp,
            ),
            (StmtView::Expr(push_r_42), sp),
        ],
    );

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(
        ok_rep.is_ok(),
        "Expected loop &mut grid[i] + i+=1 and nested &mut st.items[i].sub[j].vals to pass: {:?}",
        ok_rep.diagnostics
    );

    // Negative checks:
    // 1) `for x in &v { v.push(1); }` still rejects with E0502
    // 2) `let x = st.items[i].sub[j].vals;` without `&mut` still rejects with E0507
    // 3) `&mut st.items[i].sub[j].missing` still rejects with E0609
    let v_sym = table.symbols.intern("v");
    let x_sym = table.symbols.intern("x");
    let for_idx_sym = table.symbols.intern("__for_idx_0");
    let e_for_idx = table.pod.push_expr(ExprView::Var(for_idx_sym), sp);
    let b_v_shr = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: v_sym,
        },
        sp,
    );
    let v_at_idx = table.pod.push_expr(
        ExprView::ArrayIndex {
            base: v_sym,
            index: e_for_idx,
        },
        sp,
    );
    let eb_for_v = push_call(&mut table, "__elem_borrow", &[b_v_shr, v_at_idx], sp);
    let e_v = table.pod.push_expr(ExprView::Var(v_sym), sp);
    let push_v_1 = push_call(&mut table, "Vec::push", &[e_v, lit1], sp);
    let (for_w_s, for_w_l) = table.pod.push_stmts(&[
        (
            StmtView::Let {
                name: x_sym,
                mutable: false,
                ty: TypeId::VEC_I32,
                init: eb_for_v,
            },
            sp,
        ),
        (StmtView::Expr(push_v_1), sp),
    ]);

    let missing_sym = table.symbols.intern("missing");
    let st_items_i_sub_j_missing = table.pod.push_expr(
        ExprView::FieldAccess {
            base: st_items_i_sub_j,
            field: missing_sym,
        },
        sp,
    );
    let eb_nested_missing = push_call(
        &mut table,
        "__elem_borrow",
        &[bf_st_items, st_items_i_sub_j_missing],
        sp,
    );

    add_fn(
        &mut table,
        "bad_r6_6_negative_cases",
        vec![],
        vec![],
        vec![],
        vec![
            (
                StmtView::Let {
                    name: v_sym,
                    mutable: true,
                    ty: TypeId::vec_of(TypeId::VEC_I32),
                    init: vec_new,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: for_idx_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: lit0,
                },
                sp,
            ),
            (
                StmtView::While {
                    cond: cond_lt3,
                    body_start: for_w_s,
                    body_len: for_w_l,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: st_sym,
                    mutable: true,
                    ty: root_ty,
                    init: root_init,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: i_sym,
                    mutable: false,
                    ty: TypeId::I32,
                    init: lit0,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: j_sym,
                    mutable: false,
                    ty: TypeId::I32,
                    init: lit0,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: x_sym,
                    mutable: false,
                    ty: TypeId::VEC_I32,
                    init: st_items_i_sub_j_vals,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: r_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: eb_nested_missing,
                },
                sp,
            ),
        ],
    );

    let bad_rep = SemaAnalyzer::analyze(&table);
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0502"),
        "Expected E0502 for mutating collection inside `for x in &v`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0507"),
        "Expected E0507 for moving out of nested indexed container `st.items[i].sub[j].vals`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "Expected E0609 for missing nested field in `__elem_borrow`: {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn test_r6_2_sema_16_param_limit_enforces_e0401() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);

    let mut params16 = Vec::with_capacity(16);
    let mut args16 = Vec::with_capacity(16);
    for idx in 0..16 {
        params16.push((table.symbols.intern(&format!("p{}", idx)), TypeId::I32));
        args16.push(table.pod.push_expr(ExprView::IntLit(idx as i32), sp));
    }
    add_fn(&mut table, "fn_16", params16, vec![None; 16], vec![false; 16], vec![]);
    let call16 = push_call(&mut table, "fn_16", &args16, sp);
    add_fn(&mut table, "caller_16", vec![], vec![], vec![], vec![(StmtView::Expr(call16), sp)]);

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(
        ok_rep.is_ok(),
        "16-param fn and 16-arg call must succeed in Sema: {:?}",
        ok_rep.diagnostics
    );

    let mut params17 = Vec::with_capacity(17);
    let mut args17 = Vec::with_capacity(17);
    for idx in 0..17 {
        params17.push((table.symbols.intern(&format!("q{}", idx)), TypeId::I32));
        args17.push(table.pod.push_expr(ExprView::IntLit(idx as i32), sp));
    }
    add_fn(&mut table, "fn_17", params17, vec![None; 17], vec![false; 17], vec![]);
    let call17 = push_call(&mut table, "fn_17", &args17, sp);
    add_fn(&mut table, "caller_17", vec![], vec![], vec![], vec![(StmtView::Expr(call17), sp)]);

    let bad_rep = SemaAnalyzer::analyze(&table);
    let e0401_msgs: Vec<&str> = bad_rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0401")
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        e0401_msgs.iter().any(|m| m.contains("fn_17") && m.contains("17 parameters")),
        "Expected E0401 on 17-param fn def, got {:?}",
        bad_rep.diagnostics
    );
    assert!(
        e0401_msgs.iter().any(|m| m.contains("fn_17") && m.contains("17 arguments")),
        "Expected E0401 on 17-arg call, got {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn test_r7_2_pattern_mut_binding_allows_mutation_and_rejects_immutable() {
    let sp = Span::new(10, 20);
    let build_and_check = |mut_mask_single: u8, mut_mask_pair: u8| -> SemaReport {
        let mut table = AstTable::default();
        let vec_i32 = TypeId::vec_of(TypeId::I32);
        let opt_sym = table.symbols.intern("Option");
        let some_sym = table.symbols.intern("Some");
        let none_sym = table.symbols.intern("None");
        let opt_idx = table.enums.len();
        table.enums.push(EnumDef {
            name: opt_sym,
            name_span: sp,
            variants: vec![
                EnumVariantDef {
                    name: none_sym,
                    name_span: sp,
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: sp,
                },
                EnumVariantDef {
                    name: some_sym,
                    name_span: sp,
                    discriminant: 1,
                    payload_types: vec![vec_i32],
                    span: sp,
                },
            ],
            max_payload_slots: 3,
            total_slots: 4,
            span: sp,
        });
        let opt_ty = TypeId::enum_type(opt_idx as u32);

        let pair_sym = table.symbols.intern("PairOpt");
        let pair_var_sym = table.symbols.intern("Pair");
        let empty_sym = table.symbols.intern("Empty");
        let pair_idx = table.enums.len();
        table.enums.push(EnumDef {
            name: pair_sym,
            name_span: sp,
            variants: vec![
                EnumVariantDef {
                    name: empty_sym,
                    name_span: sp,
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: sp,
                },
                EnumVariantDef {
                    name: pair_var_sym,
                    name_span: sp,
                    discriminant: 1,
                    payload_types: vec![vec_i32, vec_i32],
                    span: sp,
                },
            ],
            max_payload_slots: 6,
            total_slots: 7,
            span: sp,
        });
        let pair_ty = TypeId::enum_type(pair_idx as u32);

        let opt_param = table.symbols.intern("opt");
        let pair_param = table.symbols.intern("pair");
        let v_sym = table.symbols.intern("v");
        let b_sym = table.symbols.intern("b");
        let one_lit = table.pod.push_expr(ExprView::IntLit(1), sp);
        let v_expr = table.pod.push_expr(ExprView::Var(v_sym), sp);
        let push_v = push_call(&mut table, "Vec::push", &[v_expr, one_lit], sp);
        let (v_st, v_len) = table.pod.push_stmts(&[(StmtView::Expr(push_v), sp)]);
        let v_blk = table.pod.push_expr(
            ExprView::Block {
                stmt_start: v_st,
                stmt_len: v_len as u16,
                tail: ExprId::NONE,
            },
            sp,
        );
        let none_e = table.pod.push_expr(ExprView::IntLit(0), sp);
        let opt_arms = [
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind2(v_sym, SymbolId::NONE),
                binding_count: 1,
                body: v_blk,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: none_e,
                span: sp,
            },
        ];
        let (oa_s, oa_c) = table
            .pod
            .push_match_arms_with_muts(&opt_arms, &[mut_mask_single, 0]);
        let opt_scrut = table.pod.push_expr(ExprView::Var(opt_param), sp);
        let opt_match = table.pod.push_expr(
            ExprView::Match {
                scrutinee: opt_scrut,
                arm_start: oa_s,
                arm_count: oa_c,
            },
            sp,
        );

        let b_expr = table.pod.push_expr(ExprView::Var(b_sym), sp);
        let push_b = push_call(&mut table, "Vec::push", &[b_expr, one_lit], sp);
        let (b_st, b_len) = table.pod.push_stmts(&[(StmtView::Expr(push_b), sp)]);
        let b_blk = table.pod.push_expr(
            ExprView::Block {
                stmt_start: b_st,
                stmt_len: b_len as u16,
                tail: ExprId::NONE,
            },
            sp,
        );
        let pair_arms = [
            MatchArm {
                enum_name: pair_sym,
                variant_name: pair_var_sym,
                is_wildcard: false,
                bindings: bind2(SymbolId::NONE, b_sym),
                binding_count: 2,
                body: b_blk,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: none_e,
                span: sp,
            },
        ];
        let (pa_s, pa_c) = table
            .pod
            .push_match_arms_with_muts(&pair_arms, &[mut_mask_pair, 0]);
        let pair_scrut = table.pod.push_expr(ExprView::Var(pair_param), sp);
        let pair_match = table.pod.push_expr(
            ExprView::Match {
                scrutinee: pair_scrut,
                arm_start: pa_s,
                arm_count: pa_c,
            },
            sp,
        );

        add_fn(
            &mut table,
            "use_patterns",
            vec![(opt_param, opt_ty), (pair_param, pair_ty)],
            vec![None, None],
            vec![false, false],
            vec![(StmtView::Expr(opt_match), sp), (StmtView::Expr(pair_match), sp)],
        );
        SemaAnalyzer::analyze(&table)
    };

    let ok_rep = build_and_check(1, 2);
    assert!(
        ok_rep.is_ok(),
        "Expected mut pattern bindings to allow Vec::push: {:?}",
        ok_rep.diagnostics
    );

    let bad_rep = build_and_check(0, 0);
    let e0596_msgs: Vec<&str> = bad_rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0596")
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        e0596_msgs.iter().any(|m| m.contains("v")),
        "Expected E0596 when `mut` is omitted on `Some(v)`, got {:?}",
        bad_rep.diagnostics
    );
    assert!(
        e0596_msgs.iter().any(|m| m.contains("b")),
        "Expected E0596 when `mut` is omitted on `Pair(_, b)`, got {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn test_r7_1_sema_16_param_sret_guard_enforces_e0401() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);

    let mut params16_sret = Vec::with_capacity(16);
    let mut args16_sret = Vec::with_capacity(16);
    for idx in 0..16 {
        let pty = if idx == 15 { TypeId::STRING } else { TypeId::I32 };
        params16_sret.push((table.symbols.intern(&format!("s{}", idx)), pty));
        let arg = if idx == 15 {
            let ss = table.symbols.intern("x");
            table.pod.push_expr(ExprView::StrLit(ss), sp)
        } else {
            table.pod.push_expr(ExprView::IntLit(idx as i32), sp)
        };
        args16_sret.push(arg);
    }
    let fn16_sret_sym = table.symbols.intern("fn_16_sret");
    table.functions.push(FunctionDef {
        name: fn16_sret_sym,
        name_span: sp,
        params: params16_sret,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });
    let call16_sret = push_call(&mut table, "fn_16_sret", &args16_sret, sp);
    add_fn(
        &mut table,
        "caller_16_sret",
        vec![],
        vec![],
        vec![],
        vec![(StmtView::Expr(call16_sret), sp)],
    );

    let mut params15_sret = Vec::with_capacity(15);
    for idx in 0..15 {
        let pty = if idx == 14 { TypeId::STRING } else { TypeId::I32 };
        params15_sret.push((table.symbols.intern(&format!("ok{}", idx)), pty));
    }
    let fn15_sret_sym = table.symbols.intern("fn_15_sret");
    table.functions.push(FunctionDef {
        name: fn15_sret_sym,
        name_span: sp,
        params: params15_sret,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });

    let mut params16_scalar_str = Vec::with_capacity(16);
    for idx in 0..16 {
        params16_scalar_str.push((table.symbols.intern(&format!("k{}", idx)), TypeId::I32));
    }
    let fn16_scalar_sym = table.symbols.intern("fn_16_scalar_str");
    table.functions.push(FunctionDef {
        name: fn16_scalar_sym,
        name_span: sp,
        params: params16_scalar_str,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });

    let rep = SemaAnalyzer::analyze(&table);
    let e0401_msgs: Vec<&str> = rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0401")
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(
        e0401_msgs.len(),
        2,
        "Expected exactly 2 E0401 diagnostics (def + call on fn_16_sret), got {:?}",
        rep.diagnostics
    );
    assert!(
        e0401_msgs.iter().any(|m| m.contains("fn_16_sret") && m.contains("maximum supported is 15")),
        "Expected E0401 mentioning fn_16_sret and limit 15, got {:?}",
        e0401_msgs
    );
}

#[test]
fn test_r9_sema_as_str_16_str_param_sret_and_println_hoist_no_false_moves() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);

    // 1. 16-param fn with `&str` param returning `&str` triggers E0401; 16 i32 params does not.
    let mut params16_str = Vec::with_capacity(16);
    for idx in 0..16 {
        let pty = if idx == 15 { TypeId::STR } else { TypeId::I32 };
        params16_str.push((table.symbols.intern(&format!("sp{}", idx)), pty));
    }
    let fn16_str_sym = table.symbols.intern("fn_16_str_sret");
    table.functions.push(FunctionDef {
        name: fn16_str_sym,
        name_span: sp,
        params: params16_str,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });
    let mut params16_scalar_str = Vec::with_capacity(16);
    for idx in 0..16 {
        params16_scalar_str.push((table.symbols.intern(&format!("k{}", idx)), TypeId::I32));
    }
    let fn16_scalar_sym = table.symbols.intern("fn_16_scalar_str");
    table.functions.push(FunctionDef {
        name: fn16_scalar_sym,
        name_span: sp,
        params: params16_scalar_str,
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });

    // 2. s.as_str() preserves ownership of s (no E0382 on later use).
    // 3. println!("{} {}", s_owned, side_fx()) hoisted as `let __fmt_arg_0 = &s_owned;` has no E0382.
    // 4. println!("{} {}", vs[0], side_fx()) keeping vs[0] inside StmtView::Print has no E0507.
    add_fn(&mut table, "side_fx", vec![], vec![], vec![], vec![]);
    let s_sym = table.symbols.intern("s_owned");
    let vs_sym = table.symbols.intern("vs");
    let r_sym = table.symbols.intern("r");
    let fmt0_sym = table.symbols.intern("__fmt_arg_0");
    let fmt1_sym = table.symbols.intern("__fmt_arg_1");
    let fmt2_sym = table.symbols.intern("__fmt_arg_2");

    let lit_hi = table.symbols.intern("hi");
    let lit_hi_e = table.pod.push_expr(ExprView::StrLit(lit_hi), sp);
    let str_from = push_call(&mut table, "String::from", &[lit_hi_e], sp);
    let s_var1 = table.pod.push_expr(ExprView::Var(s_sym), sp);
    let as_str_call = push_call(&mut table, "String::as_str", &[s_var1], sp);
    let borrow_s = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp,
    );
    let fx_call1 = push_call(&mut table, "side_fx", &[], sp);
    let fmt0_var = table.pod.push_expr(ExprView::Var(fmt0_sym), sp);
    let fmt1_var = table.pod.push_expr(ExprView::Var(fmt1_sym), sp);

    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let idx0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let vs_idx0 = table.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: idx0 }, sp);
    let fx_call2 = push_call(&mut table, "side_fx", &[], sp);
    let fmt2_var = table.pod.push_expr(ExprView::Var(fmt2_sym), sp);
    let s_var2 = table.pod.push_expr(ExprView::Var(s_sym), sp);
    let s_len = push_call(&mut table, "String::len", &[s_var2], sp);
    let r_var = table.pod.push_expr(ExprView::Var(r_sym), sp);
    let r_len = table.pod.push_expr(ExprView::SliceLen(r_var), sp);

    add_fn(
        &mut table,
        "use_r9_sema_valid",
        vec![],
        vec![],
        vec![],
        vec![
            (
                StmtView::Let {
                    name: s_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: str_from,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: r_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: as_str_call,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: fmt0_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: borrow_s,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: fmt1_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: fx_call1,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: fmt0_var,
                    newline: false,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: fmt1_var,
                    newline: true,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: vs_sym,
                    mutable: false,
                    ty: TypeId::vec_of(TypeId::STRING),
                    init: vec_new,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: fmt2_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: fx_call2,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: vs_idx0,
                    newline: false,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: fmt2_var,
                    newline: true,
                },
                sp,
            ),
            (StmtView::Expr(s_len), sp),
            (StmtView::Expr(r_len), sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&table);
    let e0401: Vec<&str> = rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0401")
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(e0401.len(), 1, "Expected exactly 1 E0401 on fn_16_str_sret, got {:?}", rep.diagnostics);
    assert!(e0401[0].contains("fn_16_str_sret"));
    assert!(
        !rep.diagnostics.iter().any(|d| d.code != "E0401"),
        "Unexpected Sema error (e.g. E0382 or E0507) on as_str / println hoist: {:?}",
        rep.diagnostics
    );
}

