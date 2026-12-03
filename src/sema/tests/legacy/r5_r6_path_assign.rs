use super::super::{
    add_fn_borrows as add_fn, bind1, bind2, push_call, setup_guard_pair_table, AstTable, BinaryOp,
    BorrowKind, EnumDef, EnumVariantDef, ExprView, MatchArm, SemaAnalyzer, Span, StmtView,
    StructDef, StructFieldDef, SymbolId, TraitImplDef, TypeId,
};

#[test]
fn test_r5_path_field_assign_elem_borrow_mutability_and_concrete_enum_sema() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef};
    use crate::sema::view_mask::populate_ast_view_masks;

    let (mut table, guard_sym, _, id_sym, _buf_sym, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);

    // Build Inner { id: i32, name: String }, Outer { inner: Inner, other: i32 },
    // Item { id: i32, vals: Vec<i32> }, Store { items: Vec<Vec<i32>> },
    // __Result_i32_String, Holder { One(Guard), Pair(Guard, String), Empty }, Mixed { Num(i32), Text(String) }.
    let name_sym = table.symbols.intern("name");
    let inner_sym = table.symbols.intern("Inner");
    let outer_sym = table.symbols.intern("Outer");
    let item_sym = table.symbols.intern("Item");
    let store_sym = table.symbols.intern("Store");
    let f_inner = table.symbols.intern("inner");
    let f_other = table.symbols.intern("other");
    let f_vals = table.symbols.intern("vals");
    let f_items = table.symbols.intern("items");
    let f_missing = table.symbols.intern("missing");

    let inner_idx = table.structs.len();
    table.structs.push(StructDef {
        name: inner_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: name_sym, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let outer_idx = table.structs.len();
    table.structs.push(StructDef {
        name: outer_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f_inner, ty: TypeId::struct_type(inner_idx as u32), offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_other, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let item_idx = table.structs.len();
    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_vals, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let store_idx = table.structs.len();
    let vec_vec_i32 = TypeId::vec_of(TypeId::VEC_I32);
    table.structs.push(StructDef {
        name: store_sym,
        name_span: sp,
        fields: vec![StructFieldDef { name: f_items, ty: vec_vec_i32, offset_bytes: 0, slot_index: 0, span: sp }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });

    let res_sym = table.symbols.intern("__Result_i32_String");
    let err_sym = table.symbols.intern("Err");
    let ok_sym = table.symbols.intern("Ok");
    let res_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: res_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STRING], span: sp },
            EnumVariantDef { name: ok_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });

    let holder_sym = table.symbols.intern("Holder");
    let one_sym = table.symbols.intern("One");
    let pair_sym = table.symbols.intern("Pair");
    let empty_sym = table.symbols.intern("Empty");
    let holder_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: holder_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: one_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::struct_type(0)], span: sp },
            EnumVariantDef { name: pair_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::struct_type(0), TypeId::STRING], span: sp },
            EnumVariantDef { name: empty_sym, name_span: sp, discriminant: 2, payload_types: vec![], span: sp },
        ],
        max_payload_slots: 9,
        total_slots: 10,
        span: sp,
    });

    let mixed_sym = table.symbols.intern("Mixed");
    let num_sym = table.symbols.intern("Num");
    let text_sym = table.symbols.intern("Text");
    let mixed_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: mixed_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: num_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::I32], span: sp },
            EnumVariantDef { name: text_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });

    let s_p = table.symbols.intern("s_p");
    let in_p = table.symbols.intern("in_p");
    add_fn(&mut table, "take_str", vec![(s_p, TypeId::STRING)], vec![None], vec![false], vec![]);
    add_fn(&mut table, "take_inner", vec![(in_p, TypeId::struct_type(inner_idx as u32))], vec![None], vec![false], vec![]);

    // Method `Outer::set_inner_id(&mut self, v: i32) { self.inner.id = v; }`
    let self_sym = table.symbols.intern("self");
    let val_p = table.symbols.intern("v_in");
    let v_self = table.pod.push_expr(ExprView::Var(self_sym), sp);
    let self_inner = table.pod.push_expr(ExprView::FieldAccess { base: v_self, field: f_inner }, sp);
    let self_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: self_inner, field: id_sym }, sp);
    let v_val_p = table.pod.push_expr(ExprView::Var(val_p), sp);
    let (set_s, set_l) = table.pod.push_stmts(&[(
        StmtView::PathFieldAssign { target_expr: self_inner_id, value: v_val_p },
        sp,
    )]);
    let set_fn_idx = table.functions.len();
    table.functions.push(crate::core::pod_ast::FunctionDef {
        name: table.symbols.intern("Outer::set_inner_id"),
        name_span: sp,
        params: vec![(self_sym, TypeId::struct_type(outer_idx as u32)), (val_p, TypeId::I32)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(outer_idx),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: set_s,
        stmt_len: set_l,
        span: sp,
    });
    table.set_fn_param_borrows(set_fn_idx, vec![Some(BorrowKind::Mutable), None]);
    table.set_fn_param_muts(set_fn_idx, vec![true, false]);

    // Valid test function covering R4-1, R4-2, R4-3.
    let o = table.symbols.intern("o");
    let ro_other = table.symbols.intern("ro_other");
    let items = table.symbols.intern("items");
    let r = table.symbols.intern("r");
    let store = table.symbols.intern("store");
    let r2 = table.symbols.intern("r2");
    let nums = table.symbols.intern("nums");
    let r_num = table.symbols.intern("r_num");
    let res_v = table.symbols.intern("res_v");
    let h_v = table.symbols.intern("h_v");
    let e_bind = table.symbols.intern("e_bind");
    let v_bind = table.symbols.intern("v_bind");
    let p_bind = table.symbols.intern("p_bind");
    let s_bind = table.symbols.intern("s_bind");

    let str_lit = table.pod.push_expr(ExprView::StrLit(table.symbols.intern("hello")), sp);
    let str_new = push_call(&mut table, "String::from", &[str_lit], sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let lit42 = table.pod.push_expr(ExprView::IntLit(42), sp);
    let (ls_in, ll_in) = table.pod.push_expr_list(&[lit1, str_new]);
    let init_in = table.pod.push_expr(ExprView::StructInit { struct_name: inner_sym, list_start: ls_in, list_len: ll_in }, sp);
    let (ls_o, ll_o) = table.pod.push_expr_list(&[init_in, lit1]);
    let init_o = table.pod.push_expr(ExprView::StructInit { struct_name: outer_sym, list_start: ls_o, list_len: ll_o }, sp);

    let vo = table.pod.push_expr(ExprView::Var(o), sp);
    let o_inner = table.pod.push_expr(ExprView::FieldAccess { base: vo, field: f_inner }, sp);
    let o_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: id_sym }, sp);
    let o_inner_name = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: name_sym }, sp);
    let borrow_other = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o, field: f_other }, sp);
    let set_call = push_call(&mut table, "Outer::set_inner_id", &[vo, lit42], sp);
    let v_ro_other = table.pod.push_expr(ExprView::Var(ro_other), sp);
    let take_o_name = push_call(&mut table, "take_str", &[o_inner_name], sp);
    let str_len_o_name = push_call(&mut table, "String::len", &[o_inner_name], sp);

    let bor_items = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: items }, sp);
    let arr_idx_items = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: lit0 }, sp);
    let eb_items = push_call(&mut table, "__elem_borrow", &[bor_items, arr_idx_items], sp);
    let eb_items_vals = table.pod.push_expr(ExprView::FieldAccess { base: eb_items, field: f_vals }, sp);
    let vr = table.pod.push_expr(ExprView::Var(r), sp);
    let r_push = push_call(&mut table, "Vec::push", &[vr, lit42], sp);
    let vitems = table.pod.push_expr(ExprView::Var(items), sp);
    let items_len = push_call(&mut table, "Vec::len", &[vitems], sp);

    let (ls_st, ll_st) = table.pod.push_expr_list(&[vec_new]);
    let init_store = table.pod.push_expr(ExprView::StructInit { struct_name: store_sym, list_start: ls_st, list_len: ll_st }, sp);
    let bor_store_items = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Mutable, base: store, field: f_items }, sp);
    let vstore = table.pod.push_expr(ExprView::Var(store), sp);
    let store_items = table.pod.push_expr(ExprView::FieldAccess { base: vstore, field: f_items }, sp);
    let slice_store_0 = table.pod.push_expr(ExprView::SliceIndex { base: store_items, index: lit0 }, sp);
    let eb_store = push_call(&mut table, "__elem_borrow", &[bor_store_items, slice_store_0], sp);
    let vr2 = table.pod.push_expr(ExprView::Var(r2), sp);
    let r2_push = push_call(&mut table, "Vec::push", &[vr2, lit42], sp);

    let bor_nums = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: nums }, sp);
    let arr_idx_nums = table.pod.push_expr(ExprView::ArrayIndex { base: nums, index: lit0 }, sp);
    let eb_nums = push_call(&mut table, "__elem_borrow", &[bor_nums, arr_idx_nums], sp);
    let v_rnum = table.pod.push_expr(ExprView::Var(r_num), sp);

    let (ls_err, ll_err) = table.pod.push_expr_list(&[str_new]);
    let init_res = table.pod.push_expr(
        ExprView::EnumInit { enum_name: res_sym, variant: err_sym, list_start: ls_err, payload_len: ll_err as u8 },
        sp,
    );
    let v_res = table.pod.push_expr(ExprView::Var(res_v), sp);
    let v_ebind = table.pod.push_expr(ExprView::Var(e_bind), sp);
    let v_vbind = table.pod.push_expr(ExprView::Var(v_bind), sp);
    let e_len_call = push_call(&mut table, "String::len", &[v_ebind], sp);
    let (res_as, res_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: res_sym, variant_name: ok_sym, is_wildcard: false, bindings: bind1(v_bind), binding_count: 1, body: v_vbind, span: sp },
        MatchArm { enum_name: res_sym, variant_name: err_sym, is_wildcard: false, bindings: bind1(e_bind), binding_count: 1, body: e_len_call, span: sp },
    ]);
    let match_res = table.pod.push_expr(ExprView::Match { scrutinee: v_res, arm_start: res_as, arm_count: res_ac }, sp);

    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g }, sp);
    let (ls_pair, ll_pair) = table.pod.push_expr_list(&[init_g, str_new]);
    let init_h = table.pod.push_expr(
        ExprView::EnumInit { enum_name: holder_sym, variant: pair_sym, list_start: ls_pair, payload_len: ll_pair as u8 },
        sp,
    );
    let vh = table.pod.push_expr(ExprView::Var(h_v), sp);
    let vp_bind = table.pod.push_expr(ExprView::Var(p_bind), sp);
    let vp_id = table.pod.push_expr(ExprView::FieldAccess { base: vp_bind, field: id_sym }, sp);
    let vs_bind = table.pod.push_expr(ExprView::Var(s_bind), sp);
    let s_len_call = push_call(&mut table, "String::len", &[vs_bind], sp);
    let pair_sum = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vp_id, rhs: s_len_call }, sp);
    let (h_as, h_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: holder_sym, variant_name: one_sym, is_wildcard: false, bindings: bind1(p_bind), binding_count: 1, body: vp_id, span: sp },
        MatchArm { enum_name: holder_sym, variant_name: pair_sym, is_wildcard: false, bindings: bind2(p_bind, s_bind), binding_count: 2, body: pair_sum, span: sp },
        MatchArm { enum_name: holder_sym, variant_name: empty_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let match_h = table.pod.push_expr(ExprView::Match { scrutinee: vh, arm_start: h_as, arm_count: h_ac }, sp);

    // Diverging if arm moves o.inner.name then returns; subsequent read of o.inner.name is valid.
    let cond_b = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let (div_s, div_l) = table.pod.push_stmts(&[
        (StmtView::Expr(take_o_name), sp),
        (StmtView::Return(lit1), sp),
    ]);

    add_fn(
        &mut table,
        "valid_r5_all",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: o, mutable: true, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Let { name: ro_other, mutable: false, ty: TypeId::UNKNOWN, init: borrow_other }, sp),
            (StmtView::Expr(set_call), sp),
            (StmtView::Expr(v_ro_other), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Expr(take_o_name), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_name, value: str_new }, sp),
            (StmtView::Expr(str_len_o_name), sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_vals }, sp),
            (StmtView::Expr(r_push), sp),
            (StmtView::Expr(items_len), sp),
            (StmtView::Let { name: store, mutable: true, ty: TypeId::struct_type(store_idx as u32), init: init_store }, sp),
            (StmtView::Let { name: r2, mutable: false, ty: TypeId::UNKNOWN, init: eb_store }, sp),
            (StmtView::Expr(r2_push), sp),
            (StmtView::Let { name: nums, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r_num, mutable: false, ty: TypeId::UNKNOWN, init: eb_nums }, sp),
            (StmtView::Expr(v_rnum), sp),
            (StmtView::Let { name: res_v, mutable: false, ty: TypeId::enum_type(res_eidx as u32), init: init_res }, sp),
            (StmtView::Expr(match_res), sp),
            (StmtView::Let { name: h_v, mutable: false, ty: TypeId::enum_type(holder_eidx as u32), init: init_h }, sp),
            (StmtView::Expr(match_h), sp),
            (StmtView::IfStmt { cond: cond_b, then_start: div_s, then_len: div_l as u16, else_len: 0 }, sp),
            (StmtView::Expr(str_len_o_name), sp),
        ],
    );

    populate_ast_view_masks(&mut table);
    assert_eq!(
        table.functions[set_fn_idx].self_write_mask, 1,
        "PathFieldAssign `self.inner.id = v` must record top-level field 0 write bit"
    );
    let valid_rep = SemaAnalyzer::analyze(&table);
    assert!(
        valid_rep.is_ok(),
        "Valid R5 scenarios must pass Sema with zero errors, got: {:?}",
        valid_rep.diagnostics
    );

    // Negative cases:
    // 1. E0499: mutate items while r = &mut items[0].vals live (`a08a`) + Copy elem `&mut nums[0]` conflict
    // 2. E0506: write o.inner.id while r_in = &o.inner borrowed
    // 3. E0382: write o.inner.id after take_inner(o.inner) moved parent field
    // 4. E0596: mutate through shared ref `sr = &items[0].vals`
    // 5. E0384: rebind immutable `let r = &mut v; r = &mut v2;`
    // 6. E0609: missing nested field `o.inner.missing = 1`
    // 7. E0594: mutating nested field behind `&o`
    // 8. E0382: second match on `Mixed` after moving `Text(s)` variant payload
    let sr = table.symbols.intern("sr");
    let v1 = table.symbols.intern("v1");
    let v2 = table.symbols.intern("v2");
    let r_in = table.symbols.intern("r_in");
    let r_sh = table.symbols.intern("r_sh");
    let m_var = table.symbols.intern("m_var");
    let n_b = table.symbols.intern("n_b");
    let s_b = table.symbols.intern("s_b");

    let items_push = push_call(&mut table, "Vec::push", &[vitems, lit1], sp);
    let vnums = table.pod.push_expr(ExprView::Var(nums), sp);
    let nums_push = push_call(&mut table, "Vec::push", &[vnums, lit1], sp);
    let bor_in = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o, field: f_inner }, sp);
    let vr_in = table.pod.push_expr(ExprView::Var(r_in), sp);
    let vr_in_id = table.pod.push_expr(ExprView::FieldAccess { base: vr_in, field: id_sym }, sp);
    let take_in = push_call(&mut table, "take_inner", &[o_inner], sp);
    let bor_items_sh = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: items }, sp);
    let eb_items_sh = push_call(&mut table, "__elem_borrow", &[bor_items_sh, arr_idx_items], sp);
    let eb_items_sh_vals = table.pod.push_expr(ExprView::FieldAccess { base: eb_items_sh, field: f_vals }, sp);
    let vsr = table.pod.push_expr(ExprView::Var(sr), sp);
    let sr_push = push_call(&mut table, "Vec::push", &[vsr, lit1], sp);
    let bor_v1 = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v1 }, sp);
    let bor_v2 = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v2 }, sp);
    let o_inner_missing = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_missing }, sp);
    let bor_o_sh = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: o }, sp);
    let vr_sh = table.pod.push_expr(ExprView::Var(r_sh), sp);
    let rsh_inner = table.pod.push_expr(ExprView::FieldAccess { base: vr_sh, field: f_inner }, sp);
    let rsh_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: rsh_inner, field: id_sym }, sp);

    let (ls_mx, ll_mx) = table.pod.push_expr_list(&[str_new]);
    let init_mx = table.pod.push_expr(
        ExprView::EnumInit { enum_name: mixed_sym, variant: text_sym, list_start: ls_mx, payload_len: ll_mx as u8 },
        sp,
    );
    let vm = table.pod.push_expr(ExprView::Var(m_var), sp);
    let vnb = table.pod.push_expr(ExprView::Var(n_b), sp);
    let vsb = table.pod.push_expr(ExprView::Var(s_b), sp);
    let take_sb = push_call(&mut table, "take_str", &[vsb], sp);
    let len_sb = push_call(&mut table, "String::len", &[vsb], sp);
    let (mx_as1, mx_ac1) = table.pod.push_match_arms(&[
        MatchArm { enum_name: mixed_sym, variant_name: num_sym, is_wildcard: false, bindings: bind1(n_b), binding_count: 1, body: vnb, span: sp },
        MatchArm { enum_name: mixed_sym, variant_name: text_sym, is_wildcard: false, bindings: bind1(s_b), binding_count: 1, body: take_sb, span: sp },
    ]);
    let (mx_as2, mx_ac2) = table.pod.push_match_arms(&[
        MatchArm { enum_name: mixed_sym, variant_name: num_sym, is_wildcard: false, bindings: bind1(n_b), binding_count: 1, body: vnb, span: sp },
        MatchArm { enum_name: mixed_sym, variant_name: text_sym, is_wildcard: false, bindings: bind1(s_b), binding_count: 1, body: len_sb, span: sp },
    ]);
    let match_mx1 = table.pod.push_expr(ExprView::Match { scrutinee: vm, arm_start: mx_as1, arm_count: mx_ac1 }, sp);
    let match_mx2 = table.pod.push_expr(ExprView::Match { scrutinee: vm, arm_start: mx_as2, arm_count: mx_ac2 }, sp);

    add_fn(
        &mut table,
        "bad_r5_conflicts",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_vals }, sp),
            (StmtView::Expr(items_push), sp),
            (StmtView::Expr(r_push), sp),
            (StmtView::Let { name: nums, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r_num, mutable: false, ty: TypeId::UNKNOWN, init: eb_nums }, sp),
            (StmtView::Expr(nums_push), sp),
            (StmtView::Expr(v_rnum), sp),
            (StmtView::Let { name: sr, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_sh_vals }, sp),
            (StmtView::Expr(sr_push), sp),
            (StmtView::Let { name: v1, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: v2, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: bor_v1 }, sp),
            (StmtView::Assign { target: r, value: bor_v2 }, sp),
            (StmtView::Let { name: o, mutable: true, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Let { name: r_in, mutable: false, ty: TypeId::UNKNOWN, init: bor_in }, sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Expr(vr_in_id), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_missing, value: lit1 }, sp),
            (StmtView::Let { name: r_sh, mutable: false, ty: TypeId::UNKNOWN, init: bor_o_sh }, sp),
            (StmtView::PathFieldAssign { target_expr: rsh_inner_id, value: lit1 }, sp),
            (StmtView::Expr(take_in), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Let { name: m_var, mutable: false, ty: TypeId::enum_type(mixed_eidx as u32), init: init_mx }, sp),
            (StmtView::Expr(match_mx1), sp),
            (StmtView::Expr(match_mx2), sp),
        ],
    );

    let bad_rep = SemaAnalyzer::analyze(&table);
    assert!(
        bad_rep.diagnostics.iter().filter(|d| d.code == "E0499").count() >= 2,
        "Expected >= 2 E0499 (non-Copy & Copy __elem_borrow conflicts): {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0506"),
        "Expected E0506 for o.inner.id = 42 while borrowed: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0596"),
        "Expected E0596 for sr.push on shared ref: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0384"),
        "Expected E0384 for rebinding immutable `let r`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "Expected E0609 for missing nested field o.inner.missing: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0594"),
        "Expected E0594 for mutating nested field behind `&o`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().filter(|d| d.code == "E0382").count() >= 2,
        "Expected at least 2 E0382 (parent move + multi-variant enum second match), got: {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn test_sema_r6_block_arms_8bindings_indexed_field_assign_and_noncopy_read_field_move() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);

    let id_sym = table.symbols.intern("id");
    let vals_sym = table.symbols.intern("vals");
    let items_sym = table.symbols.intern("items");
    let missing_sym = table.symbols.intern("missing");
    let drop_trait = table.symbols.intern("Drop");

    let probe_sym = table.symbols.intern("DropProbe");
    let probe_idx = table.structs.len();
    table.structs.push(StructDef {
        name: probe_sym,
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
    table.trait_impls.push(TraitImplDef {
        trait_name: drop_trait,
        struct_name: probe_sym,
        implemented_methods: vec![table.symbols.intern("drop")],
        span: sp,
    });
    table.set_struct_has_drop(probe_idx, true);

    let item_sym = table.symbols.intern("Item");
    let item_idx = table.structs.len();
    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: vals_sym, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });

    let store_sym = table.symbols.intern("Store");
    let store_idx = table.structs.len();
    table.structs.push(StructDef {
        name: store_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: items_sym,
            ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)),
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });

    let multi_sym = table.symbols.intern("Multi");
    let triple_sym = table.symbols.intern("Triple");
    let oct_sym = table.symbols.intern("Oct");
    let empty_sym = table.symbols.intern("Empty");
    let multi_eidx = table.enums.len();
    let probe_ty = TypeId::struct_type(probe_idx as u32);
    table.enums.push(EnumDef {
        name: multi_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef {
                name: triple_sym,
                name_span: sp,
                discriminant: 0,
                payload_types: vec![probe_ty, TypeId::STRING, TypeId::VEC_I32],
                span: sp,
            },
            EnumVariantDef {
                name: oct_sym,
                name_span: sp,
                discriminant: 1,
                payload_types: vec![
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::STRING,
                    TypeId::VEC_I32,
                    probe_ty,
                ],
                span: sp,
            },
            EnumVariantDef { name: empty_sym, name_span: sp, discriminant: 2, payload_types: vec![], span: sp },
        ],
        max_payload_slots: 12,
        total_slots: 13,
        span: sp,
    });

    let opt_sym = table.symbols.intern("__Option_DropProbe");
    let none_sym = table.symbols.intern("None");
    let some_sym = table.symbols.intern("Some");
    let opt_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: none_sym, name_span: sp, discriminant: 0, payload_types: vec![], span: sp },
            EnumVariantDef { name: some_sym, name_span: sp, discriminant: 1, payload_types: vec![probe_ty], span: sp },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp,
    });

    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit42 = table.pod.push_expr(ExprView::IntLit(42), sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let str_lit = table.pod.push_expr(ExprView::StrLit(table.symbols.intern("hi")), sp);
    let str_new = push_call(&mut table, "String::from", &[str_lit], sp);
    let (ls_p, ll_p) = table.pod.push_expr_list(&[lit1]);
    let init_probe = table.pod.push_expr(ExprView::StructInit { struct_name: probe_sym, list_start: ls_p, list_len: ll_p }, sp);
    let (ls_tri, ll_tri) = table.pod.push_expr_list(&[init_probe, str_new, vec_new]);
    let init_multi = table.pod.push_expr(ExprView::EnumInit { enum_name: multi_sym, variant: triple_sym, list_start: ls_tri, payload_len: ll_tri as u8 }, sp);

    // Valid function: wildcard slot0 (_, s, v), 8-binding arm, Block arm body, items[0].id = 42, store.items[0].id = 42.
    let m_var = table.symbols.intern("m_var");
    let m8_var = table.symbols.intern("m8_var");
    let b_s = table.symbols.intern("b_s");
    let b_v = table.symbols.intern("b_v");
    let tmp = table.symbols.intern("tmp");
    let items = table.symbols.intern("items");
    let store = table.symbols.intern("store");
    let k0 = table.symbols.intern("k0");
    let k1 = table.symbols.intern("k1");
    let k2 = table.symbols.intern("k2");
    let k3 = table.symbols.intern("k3");
    let k4 = table.symbols.intern("k4");
    let k5 = table.symbols.intern("k5");
    let k6 = table.symbols.intern("k6");
    let k7 = table.symbols.intern("k7");

    let e_b_s = table.pod.push_expr(ExprView::Var(b_s), sp);
    let vs_len = push_call(&mut table, "String::len", &[e_b_s], sp);
    let e_b_v = table.pod.push_expr(ExprView::Var(b_v), sp);
    let vv_len = push_call(&mut table, "Vec::len", &[e_b_v], sp);
    let sum_sv = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vs_len, rhs: vv_len }, sp);
    let (blk_s, blk_l) = table.pod.push_stmts(&[(StmtView::Let { name: tmp, mutable: false, ty: TypeId::I32, init: sum_sv }, sp)]);
    let e_tmp = table.pod.push_expr(ExprView::Var(tmp), sp);
    let blk_body = table.pod.push_expr(ExprView::Block { stmt_start: blk_s, stmt_len: blk_l as u16, tail: e_tmp }, sp);
    let e_k0 = table.pod.push_expr(ExprView::Var(k0), sp);
    let e_k5 = table.pod.push_expr(ExprView::Var(k5), sp);
    let e_k6 = table.pod.push_expr(ExprView::Var(k6), sp);
    let e_k7 = table.pod.push_expr(ExprView::Var(k7), sp);
    let oct_tail = table.pod.push_expr(ExprView::FieldAccess { base: e_k7, field: id_sym }, sp);
    let oct_s_len = push_call(&mut table, "String::len", &[e_k5], sp);
    let oct_v_len = push_call(&mut table, "Vec::len", &[e_k6], sp);
    let oct_sum1 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_k0, rhs: oct_s_len }, sp);
    let oct_sum2 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: oct_sum1, rhs: oct_v_len }, sp);
    let oct_sum3 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: oct_sum2, rhs: oct_tail }, sp);

    let (m_as, m_ac) = table.pod.push_match_arms(&[
        MatchArm {
            enum_name: multi_sym,
            variant_name: triple_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE, b_s, b_v, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE],
            binding_count: 3,
            body: blk_body,
            span: sp,
        },
        MatchArm {
            enum_name: multi_sym,
            variant_name: oct_sym,
            is_wildcard: false,
            bindings: [k0, k1, k2, k3, k4, k5, k6, k7],
            binding_count: 8,
            body: oct_sum3,
            span: sp,
        },
        MatchArm { enum_name: multi_sym, variant_name: empty_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let e_m_var = table.pod.push_expr(ExprView::Var(m_var), sp);
    let match_m = table.pod.push_expr(ExprView::Match { scrutinee: e_m_var, arm_start: m_as, arm_count: m_ac }, sp);
    let e_m8_var = table.pod.push_expr(ExprView::Var(m8_var), sp);
    let match_m8 = table.pod.push_expr(ExprView::Match { scrutinee: e_m8_var, arm_start: m_as, arm_count: m_ac }, sp);

    let items_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: lit0 }, sp);
    let items_0_id = table.pod.push_expr(ExprView::FieldAccess { base: items_0, field: id_sym }, sp);
    let (ls_st, ll_st) = table.pod.push_expr_list(&[vec_new]);
    let init_store = table.pod.push_expr(ExprView::StructInit { struct_name: store_sym, list_start: ls_st, list_len: ll_st }, sp);
    let e_store = table.pod.push_expr(ExprView::Var(store), sp);
    let st_items = table.pod.push_expr(ExprView::FieldAccess { base: e_store, field: items_sym }, sp);
    let st_items_0 = table.pod.push_expr(ExprView::SliceIndex { base: st_items, index: lit0 }, sp);
    let st_items_0_id = table.pod.push_expr(ExprView::FieldAccess { base: st_items_0, field: id_sym }, sp);

    // Valid borrowed match on Option<DropProbe> followed by second borrowed match.
    let opt_ro = table.symbols.intern("opt_ro");
    let p_ro = table.symbols.intern("p_ro");
    let (ls_opt, ll_opt) = table.pod.push_expr_list(&[init_probe]);
    let init_opt = table.pod.push_expr(ExprView::EnumInit { enum_name: opt_sym, variant: some_sym, list_start: ls_opt, payload_len: ll_opt as u8 }, sp);
    let bor_opt = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: opt_ro }, sp);
    let e_p_ro = table.pod.push_expr(ExprView::Var(p_ro), sp);
    let p_ro_id = table.pod.push_expr(ExprView::FieldAccess { base: e_p_ro, field: id_sym }, sp);
    let (ro_as, ro_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(p_ro), binding_count: 1, body: p_ro_id, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let match_ro1 = table.pod.push_expr(ExprView::Match { scrutinee: bor_opt, arm_start: ro_as, arm_count: ro_ac }, sp);
    let e_opt_ro = table.pod.push_expr(ExprView::Var(opt_ro), sp);
    let match_ro2 = table.pod.push_expr(ExprView::Match { scrutinee: e_opt_ro, arm_start: ro_as, arm_count: ro_ac }, sp);

    add_fn(
        &mut table,
        "valid_r6_all",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m_var, mutable: false, ty: TypeId::enum_type(multi_eidx as u32), init: init_multi }, sp),
            (StmtView::Expr(match_m), sp),
            (StmtView::Let { name: m8_var, mutable: false, ty: TypeId::enum_type(multi_eidx as u32), init: init_multi }, sp),
            (StmtView::Expr(match_m8), sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_id, value: lit42 }, sp),
            (StmtView::Let { name: store, mutable: true, ty: TypeId::struct_type(store_idx as u32), init: init_store }, sp),
            (StmtView::PathFieldAssign { target_expr: st_items_0_id, value: lit42 }, sp),
            (StmtView::Let { name: opt_ro, mutable: false, ty: TypeId::enum_type(opt_eidx as u32), init: init_opt }, sp),
            (StmtView::Expr(match_ro1), sp),
            (StmtView::Expr(match_ro2), sp),
        ],
    );

    let valid_rep = SemaAnalyzer::analyze(&table);
    assert!(
        valid_rep.is_ok(),
        "Valid R6 scenarios must pass Sema with zero errors, got: {:?}",
        valid_rep.diagnostics
    );

    // Negative function:
    // 1. E0382 (R5-5): match opt { Some(p) => p.id, None => 0 } followed by second match opt
    // 2. E0384 (R5-4): immutable items_imm[0].id = 42
    // 3. E0609 (R5-4): items[0].missing = 42
    // 4. E0506 (R5-4): items[0].id = 42 while r_imm = &items is live
    // 5. E0425 (R5-4): items[unknown_idx].id = 42
    let opt_mv = table.symbols.intern("opt_mv");
    let p_mv = table.symbols.intern("p_mv");
    let e_p_mv = table.pod.push_expr(ExprView::Var(p_mv), sp);
    let p_mv_id = table.pod.push_expr(ExprView::FieldAccess { base: e_p_mv, field: id_sym }, sp);
    let (mv_as, mv_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(p_mv), binding_count: 1, body: p_mv_id, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let v_opt_mv = table.pod.push_expr(ExprView::Var(opt_mv), sp);
    let match_mv1 = table.pod.push_expr(ExprView::Match { scrutinee: v_opt_mv, arm_start: mv_as, arm_count: mv_ac }, sp);
    let match_mv2 = table.pod.push_expr(ExprView::Match { scrutinee: v_opt_mv, arm_start: mv_as, arm_count: mv_ac }, sp);

    let items_imm = table.symbols.intern("items_imm");
    let items_imm_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items_imm, index: lit0 }, sp);
    let items_imm_0_id = table.pod.push_expr(ExprView::FieldAccess { base: items_imm_0, field: id_sym }, sp);
    let items_0_missing = table.pod.push_expr(ExprView::FieldAccess { base: items_0, field: missing_sym }, sp);
    let r_imm = table.symbols.intern("r_imm");
    let bor_items = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: items }, sp);
    let e_r_imm = table.pod.push_expr(ExprView::Var(r_imm), sp);
    let r_imm_len = push_call(&mut table, "Vec::len", &[e_r_imm], sp);
    let unk_idx = table.symbols.intern("unknown_idx");
    let e_unk_idx = table.pod.push_expr(ExprView::Var(unk_idx), sp);
    let items_unk_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: e_unk_idx }, sp);
    let items_unk_id = table.pod.push_expr(ExprView::FieldAccess { base: items_unk_0, field: id_sym }, sp);

    add_fn(
        &mut table,
        "bad_r6_checks",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: opt_mv, mutable: false, ty: TypeId::enum_type(opt_eidx as u32), init: init_opt }, sp),
            (StmtView::Expr(match_mv1), sp),
            (StmtView::Expr(match_mv2), sp),
            (StmtView::Let { name: items_imm, mutable: false, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_imm_0_id, value: lit42 }, sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_missing, value: lit42 }, sp),
            (StmtView::Let { name: r_imm, mutable: false, ty: TypeId::UNKNOWN, init: bor_items }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_id, value: lit42 }, sp),
            (StmtView::Expr(r_imm_len), sp),
            (StmtView::PathFieldAssign { target_expr: items_unk_id, value: lit42 }, sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&table);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Expected E0382 for second match after non-Copy payload field read (c09/c09b): {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0384"),
        "Expected E0384 for immutable items_imm[0].id = 42: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "Expected E0609 for missing field items[0].missing = 42: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0506"),
        "Expected E0506 for items[0].id = 42 while borrowed: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0425"),
        "Expected E0425 for undefined index in items[unknown_idx].id = 42: {:?}",
        rep.diagnostics
    );
}
