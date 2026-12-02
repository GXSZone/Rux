use super::*;

#[test]
fn test_r12_r11_1_noninline_by_value_borrowed_agg_and_deref_zero_double_free() {
    let mut t = AstTable::default();
    let (ph_opt_ty, _) = register_placeholder_option_and_result(&mut t);
    let opt_str_ty =
        register_concrete_enum_two(&mut t, "__Option___str", "None", None, "Some", Some(TypeId::STR));

    let d_sym = t.symbols.intern("d");
    let o_sym = t.symbols.intern("o");
    let fb_sym = t.symbols.intern("fb");
    let v_sym = t.symbols.intern("v");
    let some_sym = t.symbols.intern("Some");
    let none_sym = t.symbols.intern("None");

    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let fb_var = t.pod.push_expr(ExprView::Var(fb_sym), sp());
    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let arms = [
        MatchArm {
            enum_name: t.symbols.intern("__Option___str"),
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: v_var,
            span: sp(),
        },
        MatchArm {
            enum_name: t.symbols.intern("__Option___str"),
            variant_name: none_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: fb_var,
            span: sp(),
        },
    ];
    let (as1, al1) = t.pod.push_match_arms(&arms);
    let match_o = t.pod.push_expr(
        ExprView::Match { scrutinee: o_var, arm_start: as1, arm_count: al1 },
        sp(),
    );
    push_fn(
        &mut t,
        "take_opt_str",
        vec![(o_sym, opt_str_ty), (fb_sym, TypeId::STR)],
        vec![None, Some(BorrowKind::Shared)],
        TypeId::STR,
        false,
        None,
        None,
        &[(StmtView::Return(match_o), sp())],
    );

    let d_var = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let d_le_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: d_var, rhs: c0 }, sp());
    let d_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_var, rhs: c1 }, sp());
    let base_c = call(&mut t, "take_opt_str", &[o_var, fb_var]);
    let rec_c = call(&mut t, "deep_str", &[d_sub_1, o_var, fb_var]);
    let (bs, _) = t.pod.push_stmts(&[
        (StmtView::Return(base_c), sp()),
        (StmtView::Return(rec_c), sp()),
    ]);
    push_fn(
        &mut t,
        "deep_str",
        vec![(d_sym, TypeId::I32), (o_sym, opt_str_ty), (fb_sym, TypeId::STR)],
        vec![None, None, Some(BorrowKind::Shared)],
        TypeId::STR,
        false,
        None,
        None,
        &[(
            StmtView::IfStmt { cond: d_le_0, then_start: bs, then_len: 1, else_len: 1 },
            sp(),
        )],
    );

    let s_sym = t.symbols.intern("s");
    let hm_sym = t.symbols.intern("hm");
    let g_sym = t.symbols.intern("g");
    let rg_sym = t.symbols.intern("rg");
    let o2_sym = t.symbols.intern("o2");
    let ro_sym = t.symbols.intern("ro");
    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let r3_sym = t.symbols.intern("r3");
    let r4_sym = t.symbols.intern("r4");

    let s_init = str_from(&mut t, "0123456789");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let hm_new = call(&mut t, "HashMap::new", &[]);
    let hm_var = t.pod.push_expr(ExprView::Var(hm_sym), sp());
    let k_lit = str_lit(&mut t, "k");
    let sub15 = subslice(&mut t, s_var, 1, 5);
    let sub26 = subslice(&mut t, s_var, 2, 6);
    let hm_ins = call(&mut t, "HashMap::insert", &[hm_var, k_lit, sub15]);
    let hm_get = call(&mut t, "HashMap::get", &[hm_var, k_lit]);
    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let rg_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: g_sym }, sp());
    let rg_var = t.pod.push_expr(ExprView::Var(rg_sym), sp());
    let rg_deref = t.pod.push_expr(ExprView::Deref(rg_var), sp());
    let (pl2, pc2) = t.pod.push_expr_list(&[sub26]);
    let o2_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Option___str"),
            variant: some_sym,
            list_start: pl2,
            payload_len: pc2 as u8,
        },
        sp(),
    );
    let ro_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: o2_sym }, sp());
    let ro_var = t.pod.push_expr(ExprView::Var(ro_sym), sp());
    let ro_deref = t.pod.push_expr(ExprView::Deref(ro_var), sp());
    let cond_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let hm_get2 = call(&mut t, "HashMap::get", &[hm_var, k_lit]);
    let (pl3, pc3) = t.pod.push_expr_list(&[sub26]);
    let some_sub26 = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Option___str"),
            variant: some_sym,
            list_start: pl3,
            payload_len: pc3 as u8,
        },
        sp(),
    );
    let mixed_if = t.pod.push_expr(
        ExprView::If {
            cond: cond_true,
            then_expr: hm_get2,
            else_expr: some_sub26,
            has_else: true,
        },
        sp(),
    );

    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let miss_lit = str_lit(&mut t, "miss");
    let call1 = call(&mut t, "deep_str", &[c9, g_var, miss_lit]);
    let call2 = call(&mut t, "deep_str", &[c9, rg_deref, miss_lit]);
    let call3 = call(&mut t, "deep_str", &[c9, ro_deref, miss_lit]);
    let call4 = call(&mut t, "deep_str", &[c9, mixed_if, miss_lit]);

    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let r3_var = t.pod.push_expr(ExprView::Var(r3_sym), sp());
    let r4_var = t.pod.push_expr(ExprView::Var(r4_sym), sp());
    let spc = str_lit(&mut t, " ");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: hm_sym, mutable: true, ty: TypeId::map_of(TypeId::STR, TypeId::STR), init: hm_new }, sp()),
            (StmtView::Expr(hm_ins), sp()),
            (StmtView::Let { name: g_sym, mutable: false, ty: ph_opt_ty, init: hm_get }, sp()),
            (StmtView::Let { name: rg_sym, mutable: false, ty: ph_opt_ty, init: rg_init }, sp()),
            (StmtView::Let { name: o2_sym, mutable: false, ty: opt_str_ty, init: o2_init }, sp()),
            (StmtView::Let { name: ro_sym, mutable: false, ty: opt_str_ty, init: ro_init }, sp()),
            (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::STR, init: call1 }, sp()),
            (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::STR, init: call2 }, sp()),
            (StmtView::Let { name: r3_sym, mutable: false, ty: TypeId::STR, init: call3 }, sp()),
            (StmtView::Let { name: r4_sym, mutable: false, ty: TypeId::STR, init: call4 }, sp()),
            (StmtView::Print { value: r1_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r2_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r3_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r4_var, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "1234 1234 2345 1234\n");
}

#[test]
fn test_r12_r11_1_sret_noninline_string_tuple_struct_vec_opt_arr_zero_leak() {
    let mut t = AstTable::default();
    let opt_string_ty =
        register_concrete_enum_two(&mut t, "__Option_String", "None", None, "Some", Some(TypeId::STRING));
    let pair_sym = t.symbols.intern("PairBox");
    let fa_sym = t.symbols.intern("a");
    let fb_sym = t.symbols.intern("b");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: pair_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: fa_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: fb_sym, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        is_copy: false,
        total_slots: 5,
        span: sp(),
    });
    let pair_ty = TypeId::struct_type(sidx as u32);
    let arr_str2_ty = TypeId::array_of(TypeId::STR, 2);

    let d_sym = t.symbols.intern("d");
    let s_sym = t.symbols.intern("s");
    let d_var = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let d_le_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: d_var, rhs: c0 }, sp());
    let d_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_var, rhs: c1 }, sp());

    // 1. Recursive non-inline fn returning String (tail & explicit return).
    let rec_s_call = call(&mut t, "rec_string", &[d_sub_1, s_var]);
    let (bs1, _) = t.pod.push_stmts(&[
        (StmtView::Return(s_var), sp()),
        (StmtView::Return(rec_s_call), sp()),
    ]);
    push_fn(
        &mut t,
        "rec_string",
        vec![(d_sym, TypeId::I32), (s_sym, TypeId::STRING)],
        vec![None, None],
        TypeId::STRING,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bs1, then_len: 1, else_len: 1 }, sp())],
    );

    // 2. Recursive non-inline fn returning PairBox (Struct with String field).
    let own_box = str_from(&mut t, "box_ok");
    let (pl_st, pc_st) = t.pod.push_expr_list(&[c7, own_box]);
    let pair_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: pair_sym, list_start: pl_st, list_len: pc_st },
        sp(),
    );
    let rec_pair_call = call(&mut t, "rec_pair", &[d_sub_1]);
    let (bs2, _) = t.pod.push_stmts(&[
        (StmtView::Return(pair_init), sp()),
        (StmtView::Return(rec_pair_call), sp()),
    ]);
    push_fn(
        &mut t,
        "rec_pair",
        vec![(d_sym, TypeId::I32)],
        vec![None],
        pair_ty,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bs2, then_len: 1, else_len: 1 }, sp())],
    );

    // 3. Recursive non-inline fn returning Option<String>.
    let some_sym = t.symbols.intern("Some");
    let opt_str_lit = str_from(&mut t, "opt_ok");
    let (pl_opt, pc_opt) = t.pod.push_expr_list(&[opt_str_lit]);
    let opt_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Option_String"),
            variant: some_sym,
            list_start: pl_opt,
            payload_len: pc_opt as u8,
        },
        sp(),
    );
    let rec_opt_call = call(&mut t, "rec_opt", &[d_sub_1]);
    let (bs3, _) = t.pod.push_stmts(&[
        (StmtView::Return(opt_init), sp()),
        (StmtView::Return(rec_opt_call), sp()),
    ]);
    push_fn(
        &mut t,
        "rec_opt",
        vec![(d_sym, TypeId::I32)],
        vec![None],
        opt_string_ty,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bs3, then_len: 1, else_len: 1 }, sp())],
    );

    // 4. Recursive non-inline fn returning [&str; 2] with dynamic subslice element.
    let base_sym = t.symbols.intern("base");
    let base_var = t.pod.push_expr(ExprView::Var(base_sym), sp());
    let lit_head = str_lit(&mut t, "hd");
    let dyn_tail = subslice(&mut t, base_var, 1, 4);
    let (pl_arr, pc_arr) = t.pod.push_expr_list(&[lit_head, dyn_tail]);
    let arr_init = t.pod.push_expr(
        ExprView::ArrayLit { list_start: pl_arr, list_len: pc_arr },
        sp(),
    );
    let rec_arr_call = call(&mut t, "rec_arr", &[d_sub_1, base_var]);
    let (bs4, _) = t.pod.push_stmts(&[
        (StmtView::Return(arr_init), sp()),
        (StmtView::Return(rec_arr_call), sp()),
    ]);
    push_fn(
        &mut t,
        "rec_arr",
        vec![(d_sym, TypeId::I32), (base_sym, TypeId::STR)],
        vec![None, Some(BorrowKind::Shared)],
        arr_str2_ty,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bs4, then_len: 1, else_len: 1 }, sp())],
    );

    // 5. Recursive non-inline fn returning Vec<i32> (for dropped return value test).
    let v_sym = t.symbols.intern("v");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, c7]);
    let rec_vec_call = call(&mut t, "rec_vec", &[d_sub_1]);
    let (bs5, _) = t.pod.push_stmts(&[
        (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
        (StmtView::Expr(v_push), sp()),
        (StmtView::Return(v_var), sp()),
        (StmtView::Return(rec_vec_call), sp()),
    ]);
    push_fn(
        &mut t,
        "rec_vec",
        vec![(d_sym, TypeId::I32)],
        vec![None],
        TypeId::VEC_I32,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bs5, then_len: 3, else_len: 1 }, sp())],
    );

    // Main exercises: alias s = rec_string(9, s), dropped rec_string & rec_vec, PairBox, Option<String>, [&str; 2].
    let src_s_sym = t.symbols.intern("src_s");
    let p_sym = t.symbols.intern("p");
    let opt_sym = t.symbols.intern("opt");
    let arr_sym = t.symbols.intern("arr");
    let un_sym = t.symbols.intern("un");

    let src_init = str_from(&mut t, "alias_ok");
    let src_var = t.pod.push_expr(ExprView::Var(src_s_sym), sp());
    let alias_call = call(&mut t, "rec_string", &[c9, src_var]);
    let disc_s = str_from(&mut t, "discarded");
    let drop_s_call = call(&mut t, "rec_string", &[c9, disc_s]);
    let drop_v_call = call(&mut t, "rec_vec", &[c9]);
    let p_call = call(&mut t, "rec_pair", &[c9]);
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let p_b = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: fb_sym }, sp());
    let opt_call = call(&mut t, "rec_opt", &[c9]);
    let opt_var = t.pod.push_expr(ExprView::Var(opt_sym), sp());
    let un_var = t.pod.push_expr(ExprView::Var(un_sym), sp());
    let miss_s = str_from(&mut t, "miss");
    let opt_arms = [
        MatchArm {
            enum_name: t.symbols.intern("__Option_String"),
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(un_sym),
            binding_count: 1,
            body: un_var,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: miss_s,
            span: sp(),
        },
    ];
    let (oas, oal) = t.pod.push_match_arms(&opt_arms);
    let opt_match = t.pod.push_expr(
        ExprView::Match { scrutinee: opt_var, arm_start: oas, arm_count: oal },
        sp(),
    );
    let arr_call = call(&mut t, "rec_arr", &[c9, src_var]);
    let arr_0 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: c0 }, sp());
    let arr_1 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: c1 }, sp());
    let spc = str_lit(&mut t, " ");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: src_s_sym, mutable: true, ty: TypeId::STRING, init: src_init }, sp()),
            (StmtView::Assign { target: src_s_sym, value: alias_call }, sp()),
            (StmtView::Expr(drop_s_call), sp()),
            (StmtView::Expr(drop_v_call), sp()),
            (StmtView::Let { name: p_sym, mutable: false, ty: pair_ty, init: p_call }, sp()),
            (StmtView::Let { name: opt_sym, mutable: false, ty: opt_string_ty, init: opt_call }, sp()),
            (StmtView::Let { name: arr_sym, mutable: false, ty: arr_str2_ty, init: arr_call }, sp()),
            (StmtView::Print { value: src_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: p_b, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: opt_match, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: arr_0, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: arr_1, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "alias_ok box_ok opt_ok hd lia\n");
}

#[test]
fn test_r12_r11_1_sret_15_args_9level_chain_and_by_value_self_zero_leak() {
    let mut t = AstTable::default();
    let box_sym = t.symbols.intern("ValBox");
    let tag_sym = t.symbols.intern("tag");
    let txt_sym = t.symbols.intern("txt");
    let box_idx = t.structs.len();
    t.structs.push(StructDef {
        name: box_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: tag_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: txt_sym, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        is_copy: false,
        total_slots: 5,
        span: sp(),
    });
    let box_ty = TypeId::struct_type(box_idx as u32);

    // 1. 9-level non-recursive chain f9 -> ... -> f1 -> String.
    let s_arg_sym = t.symbols.intern("in_s");
    let s_arg_var = t.pod.push_expr(ExprView::Var(s_arg_sym), sp());
    push_fn(
        &mut t,
        "chain_f1",
        vec![(s_arg_sym, TypeId::STRING)],
        vec![None],
        TypeId::STRING,
        false,
        None,
        None,
        &[(StmtView::Return(s_arg_var), sp())],
    );
    for lv in 2..=9 {
        let prev = format!("chain_f{}", lv - 1);
        let cur = format!("chain_f{}", lv);
        let c = call(&mut t, &prev, &[s_arg_var]);
        push_fn(
            &mut t,
            &cur,
            vec![(s_arg_sym, TypeId::STRING)],
            vec![None],
            TypeId::STRING,
            false,
            None,
            None,
            &[(StmtView::Return(c), sp())],
        );
    }

    // 2. 15-param function returning String (explicit 15 + 1 sret = 16 slots).
    let mut p15 = Vec::with_capacity(15);
    let mut b15 = Vec::with_capacity(15);
    for idx in 0..15 {
        let ps = t.symbols.intern(&format!("k{}", idx));
        p15.push((ps, TypeId::I32));
        b15.push(None);
    }
    let str15 = str_from(&mut t, "p15_ok");
    push_fn(
        &mut t,
        "ret_str_15",
        p15,
        b15,
        TypeId::STRING,
        false,
        None,
        None,
        &[(StmtView::Return(str15), sp())],
    );

    // 3. By-value `self` method invoked in non-inline path (depth 9).
    let self_sym = t.symbols.intern("self");
    let self_var = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let self_txt = t.pod.push_expr(ExprView::FieldAccess { base: self_var, field: txt_sym }, sp());
    push_fn(
        &mut t,
        "ValBox::into_txt",
        vec![(self_sym, box_ty)],
        vec![None],
        TypeId::STRING,
        false,
        Some(box_idx),
        None,
        &[(StmtView::Return(self_txt), sp())],
    );

    let d_sym = t.symbols.intern("d");
    let d_var = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let d_le_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: d_var, rhs: c0 }, sp());
    let d_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_var, rhs: c1 }, sp());
    let base_m = call(&mut t, "ValBox::into_txt", &[self_var]);
    let rec_m = call(&mut t, "deep_into_txt", &[d_sub_1, self_var]);
    let (bsm, _) = t.pod.push_stmts(&[
        (StmtView::Return(base_m), sp()),
        (StmtView::Return(rec_m), sp()),
    ]);
    push_fn(
        &mut t,
        "deep_into_txt",
        vec![(d_sym, TypeId::I32), (self_sym, box_ty)],
        vec![None, None],
        TypeId::STRING,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: bsm, then_len: 1, else_len: 1 }, sp())],
    );

    let r_chain_sym = t.symbols.intern("r_chain");
    let r15_sym = t.symbols.intern("r15");
    let rself_sym = t.symbols.intern("rself");
    let bx_sym = t.symbols.intern("bx");
    let chain_arg = str_from(&mut t, "chain9");
    let chain_call = call(&mut t, "chain_f9", &[chain_arg]);
    let args15: Vec<ExprId> = (0..15)
        .map(|k| t.pod.push_expr(ExprView::IntLit(k), sp()))
        .collect();
    let call15 = call(&mut t, "ret_str_15", &args15);
    let bx_txt = str_from(&mut t, "self_val");
    let (bxl, bxc) = t.pod.push_expr_list(&[c1, bx_txt]);
    let bx_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: box_sym, list_start: bxl, list_len: bxc },
        sp(),
    );
    let bx_var = t.pod.push_expr(ExprView::Var(bx_sym), sp());
    let self_call = call(&mut t, "deep_into_txt", &[c9, bx_var]);
    let r_chain_var = t.pod.push_expr(ExprView::Var(r_chain_sym), sp());
    let r15_var = t.pod.push_expr(ExprView::Var(r15_sym), sp());
    let rself_var = t.pod.push_expr(ExprView::Var(rself_sym), sp());
    let spc = str_lit(&mut t, " ");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: r_chain_sym, mutable: false, ty: TypeId::STRING, init: chain_call }, sp()),
            (StmtView::Let { name: r15_sym, mutable: false, ty: TypeId::STRING, init: call15 }, sp()),
            (StmtView::Let { name: bx_sym, mutable: false, ty: box_ty, init: bx_init }, sp()),
            (StmtView::Let { name: rself_sym, mutable: false, ty: TypeId::STRING, init: self_call }, sp()),
            (StmtView::Print { value: r_chain_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r15_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: rself_var, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "chain9 p15_ok self_val\n");
}

#[test]
fn test_r12_r11_1_sret_try_err_early_return_zero_leak() {
    let mut t = AstTable::default();
    let res_str_ty =
        register_concrete_enum_two(&mut t, "__Result_String_i32", "Err", Some(TypeId::I32), "Ok", Some(TypeId::STRING));

    let d_sym = t.symbols.intern("d");
    let flag_sym = t.symbols.intern("flag");
    let err_sym = t.symbols.intern("Err");
    let ok_sym = t.symbols.intern("Ok");

    let d_var = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let flag_var = t.pod.push_expr(ExprView::Var(flag_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let d_le_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: d_var, rhs: c0 }, sp());
    let d_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_var, rhs: c1 }, sp());
    let flag_eq_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: flag_var, rhs: c0 }, sp());

    // leaf_res(flag): if flag == 0 { Err(42) } else { Ok(String::from("ok_val")) }
    let (el1, ec1) = t.pod.push_expr_list(&[c42]);
    let err_v = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant: err_sym,
            list_start: el1,
            payload_len: ec1 as u8,
        },
        sp(),
    );
    let ok_s = str_from(&mut t, "ok_val");
    let (ol1, oc1) = t.pod.push_expr_list(&[ok_s]);
    let ok_v = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant: ok_sym,
            list_start: ol1,
            payload_len: oc1 as u8,
        },
        sp(),
    );
    let (lbs, _) = t.pod.push_stmts(&[
        (StmtView::Return(err_v), sp()),
        (StmtView::Return(ok_v), sp()),
    ]);
    push_fn(
        &mut t,
        "leaf_res",
        vec![(flag_sym, TypeId::I32)],
        vec![None],
        res_str_ty,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: flag_eq_0, then_start: lbs, then_len: 1, else_len: 1 }, sp())],
    );

    // deep_try(d, flag) -> Result<String, i32> using `?` operator in non-inline path!
    let leaf_c = call(&mut t, "leaf_res", &[flag_var]);
    let try_e = t.pod.push_expr(ExprView::Try(leaf_c), sp());
    let val_sym = t.symbols.intern("val");
    let val_var = t.pod.push_expr(ExprView::Var(val_sym), sp());
    let (ol2, oc2) = t.pod.push_expr_list(&[val_var]);
    let ret_ok = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant: ok_sym,
            list_start: ol2,
            payload_len: oc2 as u8,
        },
        sp(),
    );
    let rec_c = call(&mut t, "deep_try", &[d_sub_1, flag_var]);
    let (dbs, _) = t.pod.push_stmts(&[
        (StmtView::Let { name: val_sym, mutable: false, ty: TypeId::STRING, init: try_e }, sp()),
        (StmtView::Return(ret_ok), sp()),
        (StmtView::Return(rec_c), sp()),
    ]);
    push_fn(
        &mut t,
        "deep_try",
        vec![(d_sym, TypeId::I32), (flag_sym, TypeId::I32)],
        vec![None, None],
        res_str_ty,
        false,
        None,
        None,
        &[(StmtView::IfStmt { cond: d_le_0, then_start: dbs, then_len: 2, else_len: 1 }, sp())],
    );

    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let r_err_sym = t.symbols.intern("r_err");
    let r_ok_sym = t.symbols.intern("r_ok");
    let call_err = call(&mut t, "deep_try", &[c9, c0]);
    let call_ok = call(&mut t, "deep_try", &[c9, c1]);
    let r_err_var = t.pod.push_expr(ExprView::Var(r_err_sym), sp());
    let r_ok_var = t.pod.push_expr(ExprView::Var(r_ok_sym), sp());
    let ev_sym = t.symbols.intern("ev");
    let sv_sym = t.symbols.intern("sv");
    let ev_var = t.pod.push_expr(ExprView::Var(ev_sym), sp());
    let sv_var = t.pod.push_expr(ExprView::Var(sv_sym), sp());
    let bad_s = str_from(&mut t, "bad");
    let err_arms = [
        MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: err_sym,
            is_wildcard: false,
            bindings: bind1(ev_sym),
            binding_count: 1,
            body: ev_var,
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
    ];
    let (eas, eal) = t.pod.push_match_arms(&err_arms);
    let err_code = t.pod.push_expr(
        ExprView::Match { scrutinee: r_err_var, arm_start: eas, arm_count: eal },
        sp(),
    );
    let ok_arms = [
        MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: ok_sym,
            is_wildcard: false,
            bindings: bind1(sv_sym),
            binding_count: 1,
            body: sv_var,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: bad_s,
            span: sp(),
        },
    ];
    let (oks, okl) = t.pod.push_match_arms(&ok_arms);
    let ok_str = t.pod.push_expr(
        ExprView::Match { scrutinee: r_ok_var, arm_start: oks, arm_count: okl },
        sp(),
    );
    let spc = str_lit(&mut t, " ");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: r_err_sym, mutable: false, ty: res_str_ty, init: call_err }, sp()),
            (StmtView::Let { name: r_ok_sym, mutable: false, ty: res_str_ty, init: call_ok }, sp()),
            (StmtView::Print { value: err_code, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: ok_str, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "42 ok_val\n");
}

