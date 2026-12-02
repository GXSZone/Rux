use super::*;

#[test]
fn test_r12_1_enum_ref_and_ref_mut_bindings_zero_leak() {
    let mut t = AstTable::default();
    let opt_str_s = t.symbols.intern("__Option_String");
    let none_s = t.symbols.intern("None");
    let some_s = t.symbols.intern("Some");
    t.enums.push(EnumDef {
        name: opt_str_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
            EnumVariantDef { name: some_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STRING], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let opt_str_ty = TypeId::enum_type(0);

    let box_s = t.symbols.intern("BoxOpt");
    let f_opt = t.symbols.intern("opt");
    let f_tail = t.symbols.intern("tail");
    t.structs.push(StructDef {
        name: box_s,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_opt, ty: opt_str_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_tail, ty: TypeId::STR, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 36,
        align_bytes: 4,
        is_copy: false,
        total_slots: 9,
        span: sp(),
    });
    let box_ty = TypeId::struct_type(0);

    let o_sym = t.symbols.intern("o");
    let b_sym = t.symbols.intern("b");
    let s_sym = t.symbols.intern("s");
    let s2_sym = t.symbols.intern("s2");
    let s3_sym = t.symbols.intern("s3");
    let s4_sym = t.symbols.intern("s4");

    let s_1234 = str_from(&mut t, "1234");
    let (pl1, pc1) = t.pod.push_expr_list(&[s_1234]);
    let some_1234 = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_str_s, variant: some_s, list_start: pl1, payload_len: pc1 as u8 },
        sp(),
    );
    let tail_lit = str_lit(&mut t, "tail");
    let (bf_l, bf_c) = t.pod.push_expr_list(&[some_1234, tail_lit]);
    let box_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: box_s, list_start: bf_l, list_len: bf_c },
        sp(),
    );
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let b_opt = t.pod.push_expr(ExprView::FieldAccess { base: b_var, field: f_opt }, sp());
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s2_var = t.pod.push_expr(ExprView::Var(s2_sym), sp());
    let s3_var = t.pod.push_expr(ExprView::Var(s3_sym), sp());
    let s4_var = t.pod.push_expr(ExprView::Var(s4_sym), sp());
    let none_lit = str_lit(&mut t, "none");
    let s_as_str = call(&mut t, "String::as_str", &[s_var]);
    let arms_box = [
        MatchArm {
            enum_name: opt_str_s,
            variant_name: some_s,
            is_wildcard: false,
            bindings: bind1(s_sym),
            binding_count: 1,
            body: s_as_str,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: none_lit,
            span: sp(),
        },
    ];
    let (ab_s, ab_c) = t.pod.push_match_arms_with_muts_and_refs(&arms_box, &[0, 0], &[1, 0]);
    let m_box = t.pod.push_expr(ExprView::Match { scrutinee: b_opt, arm_start: ab_s, arm_count: ab_c }, sp());

    let s2_as_str = call(&mut t, "String::as_str", &[s2_var]);
    let bang = str_lit(&mut t, "!");
    let s2_push = call(&mut t, "String::push_str", &[s2_var, bang]);
    let (mut_bs, mut_bl) = t.pod.push_stmts(&[(StmtView::Expr(s2_push), sp())]);
    let mut_blk = t.pod.push_expr(
        ExprView::Block { stmt_start: mut_bs, stmt_len: mut_bl as u16, tail: ExprId::NONE },
        sp(),
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let arms_mut = [
        MatchArm {
            enum_name: opt_str_s,
            variant_name: some_s,
            is_wildcard: false,
            bindings: bind1(s2_sym),
            binding_count: 1,
            body: mut_blk,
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
    let (am_s, am_c) = t.pod.push_match_arms_with_muts_and_refs(&arms_mut, &[1, 0], &[1, 0]);
    let m_mut = t.pod.push_expr(ExprView::Match { scrutinee: b_opt, arm_start: am_s, arm_count: am_c }, sp());
    let m_box2 = t.pod.push_expr(ExprView::Match { scrutinee: b_opt, arm_start: ab_s, arm_count: ab_c }, sp());

    let s_alive = str_from(&mut t, "alive");
    let (pl2, pc2) = t.pod.push_expr_list(&[s_alive]);
    let some_alive = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_str_s, variant: some_s, list_start: pl2, payload_len: pc2 as u8 },
        sp(),
    );
    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let s3_len = call(&mut t, "String::len", &[s3_var]);
    let arms_o_ref = [
        MatchArm {
            enum_name: opt_str_s,
            variant_name: some_s,
            is_wildcard: false,
            bindings: bind1(s3_sym),
            binding_count: 1,
            body: s3_len,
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
    let (aor_s, aor_c) = t.pod.push_match_arms_with_muts_and_refs(&arms_o_ref, &[0, 0], &[1, 0]);
    let m_o_ref = t.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: aor_s, arm_count: aor_c }, sp());

    let s4_none = str_from(&mut t, "none");
    let arms_o_own = [
        MatchArm {
            enum_name: opt_str_s,
            variant_name: some_s,
            is_wildcard: false,
            bindings: bind1(s4_sym),
            binding_count: 1,
            body: s4_var,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: s4_none,
            span: sp(),
        },
    ];
    let (aoo_s, aoo_c) = t.pod.push_match_arms(&arms_o_own);
    let m_o_own = t.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: aoo_s, arm_count: aoo_c }, sp());
    let owned_s_sym = t.symbols.intern("owned_s");
    let owned_s_var = t.pod.push_expr(ExprView::Var(owned_s_sym), sp());

    let s_temp = str_from(&mut t, "temp_ref");
    let (pl3, pc3) = t.pod.push_expr_list(&[s_temp]);
    let some_temp = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_str_s, variant: some_s, list_start: pl3, payload_len: pc3 as u8 },
        sp(),
    );
    let m_temp_ref = t.pod.push_expr(
        ExprView::Match { scrutinee: some_temp, arm_start: aor_s, arm_count: aor_c },
        sp(),
    );

    let spc = str_lit(&mut t, " ");
    let _ = s2_as_str;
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
            (StmtView::Let { name: b_sym, mutable: true, ty: box_ty, init: box_init }, sp()),
            (StmtView::Print { value: m_box, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Expr(m_mut), sp()),
            (StmtView::Print { value: m_box2, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Let { name: o_sym, mutable: false, ty: opt_str_ty, init: some_alive }, sp()),
            (StmtView::Print { value: m_o_ref, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Let { name: owned_s_sym, mutable: false, ty: TypeId::STRING, init: m_o_own }, sp()),
            (StmtView::Print { value: owned_s_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: m_temp_ref, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "1234 1234! 5 alive 8\n");
}

#[test]
fn test_r12_m1_borrowed_result_deref_try_err_clone_zero_leak() {
    let mut t = AstTable::default();
    let res_s = t.symbols.intern("__Result_i32___str");
    let err_s = t.symbols.intern("Err");
    let ok_s = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: res_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::STR], span: sp() },
            EnumVariantDef { name: ok_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let res_ty = TypeId::enum_type(0);

    let r_sym = t.symbols.intern("r");
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let r_deref = t.pod.push_expr(ExprView::Deref(r_var), sp());
    let try_deref = t.pod.push_expr(ExprView::Try(r_deref), sp());
    let v_sym = t.symbols.intern("v");
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let v_plus_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: v_var, rhs: c1 }, sp());
    let (pl_ok, pc_ok) = t.pod.push_expr_list(&[v_plus_1]);
    let ret_ok = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_s, variant: ok_s, list_start: pl_ok, payload_len: pc_ok as u8 },
        sp(),
    );

    // Inline small path: (*r)?
    push_fn(
        &mut t,
        "try_ref_inline",
        vec![(r_sym, res_ty)],
        vec![Some(BorrowKind::Shared)],
        res_ty,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: v_sym, mutable: false, ty: TypeId::I32, init: try_deref }, sp()),
            (StmtView::Return(ret_ok), sp()),
        ],
    );

    // Non-inline large sret path (> 24 stmts)
    let mut big_stmts = vec![
        (StmtView::Let { name: v_sym, mutable: false, ty: TypeId::I32, init: try_deref }, sp()),
    ];
    let acc_sym = t.symbols.intern("acc");
    let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
    big_stmts.push((StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: v_var }, sp()));
    for _ in 0..26 {
        let plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: c1 }, sp());
        big_stmts.push((StmtView::Assign { target: acc_sym, value: plus }, sp()));
    }
    let (pl_ok2, pc_ok2) = t.pod.push_expr_list(&[acc_var]);
    let ret_ok2 = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_s, variant: ok_s, list_start: pl_ok2, payload_len: pc_ok2 as u8 },
        sp(),
    );
    big_stmts.push((StmtView::Return(ret_ok2), sp()));
    push_fn(
        &mut t,
        "try_ref_noninline",
        vec![(r_sym, res_ty)],
        vec![Some(BorrowKind::Shared)],
        res_ty,
        false,
        None,
        None,
        &big_stmts,
    );

    let src_sym = t.symbols.intern("src");
    let src_init = str_from(&mut t, "abcdef");
    let src_var = t.pod.push_expr(ExprView::Var(src_sym), sp());
    let dyn_err = subslice(&mut t, src_var, 1, 4);
    let (pl_err, pc_err) = t.pod.push_expr_list(&[dyn_err]);
    let res_err_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_s, variant: err_s, list_start: pl_err, payload_len: pc_err as u8 },
        sp(),
    );
    let re_sym = t.symbols.intern("re");
    let re_borrow = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: re_sym }, sp());
    let c_inline = call(&mut t, "try_ref_inline", &[re_borrow]);
    let c_noninline = call(&mut t, "try_ref_noninline", &[re_borrow]);
    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let es_sym = t.symbols.intern("es");
    let es_var = t.pod.push_expr(ExprView::Var(es_sym), sp());
    let bad = str_lit(&mut t, "bad");
    let err_arms = [
        MatchArm {
            enum_name: res_s,
            variant_name: err_s,
            is_wildcard: false,
            bindings: bind1(es_sym),
            binding_count: 1,
            body: es_var,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: bad,
            span: sp(),
        },
    ];
    let (ea_s, ea_c) = t.pod.push_match_arms(&err_arms);
    let m_r1 = t.pod.push_expr(ExprView::Match { scrutinee: r1_var, arm_start: ea_s, arm_count: ea_c }, sp());
    let m_r2 = t.pod.push_expr(ExprView::Match { scrutinee: r2_var, arm_start: ea_s, arm_count: ea_c }, sp());
    let spc = str_lit(&mut t, " ");
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());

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
            (StmtView::Let { name: src_sym, mutable: false, ty: TypeId::STRING, init: src_init }, sp()),
            (StmtView::Let { name: re_sym, mutable: false, ty: res_ty, init: res_err_init }, sp()),
            (StmtView::Let { name: r1_sym, mutable: false, ty: res_ty, init: c_inline }, sp()),
            (StmtView::Let { name: r2_sym, mutable: false, ty: res_ty, init: c_noninline }, sp()),
            (StmtView::Print { value: m_r1, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: m_r2, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "bcd bcd\n");
}

#[test]
fn test_r14_same_arm_ref_and_move_pair_zero_leak() {
    let mut t = AstTable::default();
    let pair_s = t.symbols.intern("PairStr");
    let pair_v = t.symbols.intern("Pair");
    let empty_v = t.symbols.intern("Empty");
    t.enums.push(EnumDef {
        name: pair_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: pair_v,
                name_span: sp(),
                discriminant: 0,
                payload_types: vec![TypeId::STRING, TypeId::STRING],
                span: sp(),
            },
            EnumVariantDef {
                name: empty_v,
                name_span: sp(),
                discriminant: 1,
                payload_types: Vec::new(),
                span: sp(),
            },
        ],
        max_payload_slots: 8,
        total_slots: 9,
        span: sp(),
    });
    let pair_ty = TypeId::enum_type(0);

    let s_l = str_from(&mut t, "left_ok");
    let s_r = str_from(&mut t, "right_ok");
    let (pl, pc) = t.pod.push_expr_list(&[s_l, s_r]);
    let pair_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: pair_s,
            variant: pair_v,
            list_start: pl,
            payload_len: pc as u8,
        },
        sp(),
    );
    let pair_tmp = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: pair_s,
            variant: pair_v,
            list_start: pl,
            payload_len: pc as u8,
        },
        sp(),
    );

    let p_sym = t.symbols.intern("p");
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let a_var = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let spc = str_lit(&mut t, " ");
    let (b_s, b_l) = t.pod.push_stmts(&[
        (StmtView::Print { value: a_var, newline: false }, sp()),
        (StmtView::Print { value: spc, newline: false }, sp()),
        (StmtView::Print { value: b_var, newline: false }, sp()),
    ]);
    let len_a = call(&mut t, "String::len", &[a_var]);
    let len_b = call(&mut t, "String::len", &[b_var]);
    let sum_ab = t.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Add, lhs: len_a, rhs: len_b },
        sp(),
    );
    let arm_body = t.pod.push_expr(
        ExprView::Block { stmt_start: b_s, stmt_len: b_l as u16, tail: sum_ab },
        sp(),
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let mut binds = [SymbolId::NONE; 8];
    binds[0] = a_sym;
    binds[1] = b_sym;
    let arms = [
        MatchArm {
            enum_name: pair_s,
            variant_name: pair_v,
            is_wildcard: false,
            bindings: binds,
            binding_count: 2,
            body: arm_body,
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
    let (am_s, am_c) = t.pod.push_match_arms_with_muts_and_refs(&arms, &[0, 0], &[1, 0]);
    let m_local = t.pod.push_expr(
        ExprView::Match { scrutinee: p_var, arm_start: am_s, arm_count: am_c },
        sp(),
    );
    let m_temp = t.pod.push_expr(
        ExprView::Match { scrutinee: pair_tmp, arm_start: am_s, arm_count: am_c },
        sp(),
    );
    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let nl = str_lit(&mut t, "");
    let total_sum = t.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Add, lhs: r1_var, rhs: r2_var },
        sp(),
    );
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
            (StmtView::Let { name: p_sym, mutable: false, ty: pair_ty, init: pair_init }, sp()),
            (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::I32, init: m_local }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::I32, init: m_temp }, sp()),
            (StmtView::Print { value: nl, newline: true }, sp()),
            (StmtView::Return(total_sum), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 30, "left_ok right_ok left_ok right_ok\n");
}

#[test]
fn test_r14_shrink_sret_borrowed_result_err_str_zero_leak() {
    let mut t = AstTable::default();
    let big_res_s = t.symbols.intern("__Result_Arr_i32_8___str");
    let small_res_s = t.symbols.intern("__Result_i32___str");
    let err_s = t.symbols.intern("Err");
    let ok_s = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: big_res_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::STR], span: sp() },
            EnumVariantDef { name: ok_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::array_i32(8)], span: sp() },
        ],
        max_payload_slots: 8,
        total_slots: 9,
        span: sp(),
    });
    t.enums.push(EnumDef {
        name: small_res_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::STR], span: sp() },
            EnumVariantDef { name: ok_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let big_ty = TypeId::enum_type(0);
    let small_ty = TypeId::enum_type(1);

    let r_sym = t.symbols.intern("r");
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let r_deref = t.pod.push_expr(ExprView::Deref(r_var), sp());
    let try_deref = t.pod.push_expr(ExprView::Try(r_deref), sp());
    let arr_sym = t.symbols.intern("arr");
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let arr_0 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: c0 }, sp());
    let (pl_ok, pc_ok) = t.pod.push_expr_list(&[arr_0]);
    let ret_ok = t.pod.push_expr(
        ExprView::EnumInit { enum_name: small_res_s, variant: ok_s, list_start: pl_ok, payload_len: pc_ok as u8 },
        sp(),
    );

    let mut big_stmts = vec![
        (StmtView::Let { name: arr_sym, mutable: false, ty: TypeId::array_i32(8), init: try_deref }, sp()),
    ];
    let acc_sym = t.symbols.intern("acc");
    let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
    big_stmts.push((StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()));
    for _ in 0..26 {
        let plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: c1 }, sp());
        big_stmts.push((StmtView::Assign { target: acc_sym, value: plus }, sp()));
    }
    big_stmts.push((StmtView::Return(ret_ok), sp()));
    push_fn(
        &mut t,
        "shrink_noninline",
        vec![(r_sym, big_ty)],
        vec![Some(BorrowKind::Shared)],
        small_ty,
        false,
        None,
        None,
        &big_stmts,
    );

    let src_sym = t.symbols.intern("src");
    let src_init = str_from(&mut t, "abcdef");
    let src_var = t.pod.push_expr(ExprView::Var(src_sym), sp());
    let dyn_err = subslice(&mut t, src_var, 1, 4);
    let (pl_err, pc_err) = t.pod.push_expr_list(&[dyn_err]);
    let big_err_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: big_res_s, variant: err_s, list_start: pl_err, payload_len: pc_err as u8 },
        sp(),
    );
    let re_sym = t.symbols.intern("re");
    let re_borrow = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: re_sym }, sp());
    let call_shrink = call(&mut t, "shrink_noninline", &[re_borrow]);
    let out_sym = t.symbols.intern("out");
    let out_var = t.pod.push_expr(ExprView::Var(out_sym), sp());
    let es_sym = t.symbols.intern("es");
    let es_var = t.pod.push_expr(ExprView::Var(es_sym), sp());
    let bad = str_lit(&mut t, "bad");
    let err_arms = [
        MatchArm { enum_name: small_res_s, variant_name: err_s, is_wildcard: false, bindings: bind1(es_sym), binding_count: 1, body: es_var, span: sp() },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: bad, span: sp() },
    ];
    let (ea_s, ea_c) = t.pod.push_match_arms(&err_arms);
    let m_out = t.pod.push_expr(ExprView::Match { scrutinee: out_var, arm_start: ea_s, arm_count: ea_c }, sp());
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
            (StmtView::Let { name: src_sym, mutable: false, ty: TypeId::STRING, init: src_init }, sp()),
            (StmtView::Let { name: re_sym, mutable: false, ty: big_ty, init: big_err_init }, sp()),
            (StmtView::Let { name: out_sym, mutable: false, ty: small_ty, init: call_shrink }, sp()),
            (StmtView::Print { value: m_out, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "bcd\n");
}

#[test]
fn test_r14_vec_and_array_index_try_copy_err_str_zero_leak() {
    let mut t = AstTable::default();
    let res_s = t.symbols.intern("__Result_i32_Str");
    let err_s = t.symbols.intern("Err");
    let ok_s = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: res_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::STR], span: sp() },
            EnumVariantDef { name: ok_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let res_ty = TypeId::enum_type(0);
    let vec_res_ty = TypeId::vec_of(res_ty);
    let arr_res_ty = TypeId::array_of(res_ty, 1);

    let v_sym = t.symbols.intern("v");
    let refs_sym = t.symbols.intern("refs");
    let z = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let v_idx0 = t.pod.push_expr(ExprView::SliceIndex { base: v_var, index: z }, sp());
    let try_v0 = t.pod.push_expr(ExprView::Try(v_idx0), sp());
    let arr_idx0 = t.pod.push_expr(ExprView::ArrayIndex { base: refs_sym, index: z }, sp());
    let try_arr0 = t.pod.push_expr(ExprView::Try(arr_idx0), sp());

    let x_sym = t.symbols.intern("x");
    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let x_plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: x_var, rhs: c1 }, sp());
    let (pl_ok, pc_ok) = t.pod.push_expr_list(&[x_plus]);
    let ret_ok = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_s, variant: ok_s, list_start: pl_ok, payload_len: pc_ok as u8 },
        sp(),
    );
    push_fn(
        &mut t,
        "try_vec_idx",
        vec![(v_sym, vec_res_ty)],
        vec![Some(BorrowKind::Shared)],
        res_ty,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: try_v0 }, sp()),
            (StmtView::Return(ret_ok), sp()),
        ],
    );
    push_fn(
        &mut t,
        "try_arr_idx",
        vec![(refs_sym, arr_res_ty)],
        vec![Some(BorrowKind::Shared)],
        res_ty,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: try_arr0 }, sp()),
            (StmtView::Return(ret_ok), sp()),
        ],
    );

    let src_sym = t.symbols.intern("src");
    let src_var = t.pod.push_expr(ExprView::Var(src_sym), sp());
    let src_init = str_from(&mut t, "abcdef");
    let dyn_err = subslice(&mut t, src_var, 1, 4);
    let (pl_err, pc_err) = t.pod.push_expr_list(&[dyn_err]);
    let err_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_s, variant: err_s, list_start: pl_err, payload_len: pc_err as u8 },
        sp(),
    );
    let lv_sym = t.symbols.intern("lv");
    let lv_var = t.pod.push_expr(ExprView::Var(lv_sym), sp());
    let vec_new = call(&mut t, "Vec::new", &[]);
    let push_lv = call(&mut t, "Vec::push", &[lv_var, err_init]);
    let lv_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: lv_sym }, sp());
    let call_tv = call(&mut t, "try_vec_idx", &[lv_bor]);

    let la_sym = t.symbols.intern("la");
    let (al_s, al_c) = t.pod.push_expr_list(&[err_init]);
    let arr_lit = t.pod.push_expr(ExprView::ArrayLit { list_start: al_s, list_len: al_c }, sp());
    let la_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: la_sym }, sp());
    let call_ta = call(&mut t, "try_arr_idx", &[la_bor]);

    let o1_sym = t.symbols.intern("o1");
    let o2_sym = t.symbols.intern("o2");
    let o1_var = t.pod.push_expr(ExprView::Var(o1_sym), sp());
    let o2_var = t.pod.push_expr(ExprView::Var(o2_sym), sp());
    let es_sym = t.symbols.intern("es");
    let es_var = t.pod.push_expr(ExprView::Var(es_sym), sp());
    let bad = str_lit(&mut t, "bad");
    let m_arms = [
        MatchArm { enum_name: res_s, variant_name: err_s, is_wildcard: false, bindings: bind1(es_sym), binding_count: 1, body: es_var, span: sp() },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: bad, span: sp() },
    ];
    let (ms1, mc1) = t.pod.push_match_arms(&m_arms);
    let m1 = t.pod.push_expr(ExprView::Match { scrutinee: o1_var, arm_start: ms1, arm_count: mc1 }, sp());
    let (ms2, mc2) = t.pod.push_match_arms(&m_arms);
    let m2 = t.pod.push_expr(ExprView::Match { scrutinee: o2_var, arm_start: ms2, arm_count: mc2 }, sp());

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
            (StmtView::Let { name: src_sym, mutable: false, ty: TypeId::STRING, init: src_init }, sp()),
            (StmtView::Let { name: lv_sym, mutable: true, ty: vec_res_ty, init: vec_new }, sp()),
            (StmtView::Expr(push_lv), sp()),
            (StmtView::Let { name: o1_sym, mutable: false, ty: res_ty, init: call_tv }, sp()),
            (StmtView::Let { name: la_sym, mutable: false, ty: arr_res_ty, init: arr_lit }, sp()),
            (StmtView::Let { name: o2_sym, mutable: false, ty: res_ty, init: call_ta }, sp()),
            (StmtView::Print { value: m1, newline: true }, sp()),
            (StmtView::Print { value: m2, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );
    assert_o0_o2_zero_leak(&t, 0, "bcd\nbcd\n");
}

#[test]
fn test_r14_hashmap_get_if_let_alias_loop_reassign_zero_leak() {
    let mut t = AstTable::default();
    let opt_s = t.symbols.intern("__Option_Str");
    let none_s = t.symbols.intern("None");
    let some_s = t.symbols.intern("Some");
    t.enums.push(EnumDef {
        name: opt_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
            EnumVariantDef { name: some_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STR], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let hm_ty = TypeId::map_of(TypeId::STR, TypeId::STRING);
    let hm_sym = t.symbols.intern("hm");
    let hm_var = t.pod.push_expr(ExprView::Var(hm_sym), sp());
    let hm_new = call(&mut t, "HashMap::new", &[]);
    let k1 = str_lit(&mut t, "k1");
    let k2 = str_lit(&mut t, "k2");
    let v1s = str_from(&mut t, "alpha");
    let v2s = str_from(&mut t, "beta");
    let ins1 = call(&mut t, "HashMap::insert", &[hm_var, k1, v1s]);
    let ins2 = call(&mut t, "HashMap::insert", &[hm_var, k2, v2s]);
    let get1 = call(&mut t, "HashMap::get", &[hm_var, k1]);
    let get2 = call(&mut t, "HashMap::get", &[hm_var, k2]);

    let cur_sym = t.symbols.intern("cur");
    let cur_var = t.pod.push_expr(ExprView::Var(cur_sym), sp());
    let v_sym = t.symbols.intern("v");
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let v2_sym = t.symbols.intern("v2");
    let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
    let i_sym = t.symbols.intern("i");
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: i_var, rhs: c5 }, sp());
    let i_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_var, rhs: c1 }, sp());

    let (st_in, len_in) = t.pod.push_stmts(&[(StmtView::Assign { target: cur_sym, value: v2_var }, sp())]);
    let blk_in = t.pod.push_expr(ExprView::Block { stmt_start: st_in, stmt_len: len_in as u16, tail: ExprId::NONE }, sp());
    let inner_arms = [
        MatchArm { enum_name: opt_s, variant_name: some_s, is_wildcard: false, bindings: bind1(v2_sym), binding_count: 1, body: blk_in, span: sp() },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: c0, span: sp() },
    ];
    let (ias, iac) = t.pod.push_match_arms(&inner_arms);
    let m_inner = t.pod.push_expr(ExprView::Match { scrutinee: get2, arm_start: ias, arm_count: iac }, sp());
    let (wb_s, wb_l) = t.pod.push_stmts(&[
        (StmtView::Expr(m_inner), sp()),
        (StmtView::Assign { target: i_sym, value: i_next }, sp()),
    ]);
    let (ob_s, ob_l) = t.pod.push_stmts(&[
        (StmtView::Let { name: cur_sym, mutable: true, ty: TypeId::UNKNOWN, init: v_var }, sp()),
        (StmtView::Let { name: i_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
        (StmtView::While { cond, body_start: wb_s, body_len: wb_l }, sp()),
        (StmtView::Print { value: cur_var, newline: true }, sp()),
    ]);
    let blk_out = t.pod.push_expr(ExprView::Block { stmt_start: ob_s, stmt_len: ob_l as u16, tail: ExprId::NONE }, sp());
    let outer_arms = [
        MatchArm { enum_name: opt_s, variant_name: some_s, is_wildcard: false, bindings: bind1(v_sym), binding_count: 1, body: blk_out, span: sp() },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: c0, span: sp() },
    ];
    let (oas, oac) = t.pod.push_match_arms(&outer_arms);
    let m_outer = t.pod.push_expr(ExprView::Match { scrutinee: get1, arm_start: oas, arm_count: oac }, sp());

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
            (StmtView::Let { name: hm_sym, mutable: true, ty: hm_ty, init: hm_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(m_outer), sp()),
            (StmtView::Return(c0), sp()),
        ],
    );
    assert_o0_o2_zero_leak(&t, 0, "beta\n");
}

#[test]
fn test_r15_bug2_mixed_arm_match_subfield_preserves_sibling_userdrop() {
    let mut t = AstTable::default();
    let g_sym = t.symbols.intern("Guard");
    let id_f = t.symbols.intern("id");
    t.structs.push(StructDef {
        name: g_sym,
        name_span: sp(),
        fields: vec![StructFieldDef { name: id_f, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(0, true);
    let g_ty = TypeId::struct_type(0);

    let pair_s = t.symbols.intern("PairStr");
    let pv = t.symbols.intern("Pair");
    let uv = t.symbols.intern("Unit");
    t.enums.push(EnumDef {
        name: pair_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: uv, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
            EnumVariantDef { name: pv, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STRING, TypeId::STRING], span: sp() },
        ],
        max_payload_slots: 8,
        total_slots: 9,
        span: sp(),
    });
    let pair_ty = TypeId::enum_type(0);

    let h_sym = t.symbols.intern("Holder");
    let ab_f = t.symbols.intern("a_before");
    let p_f = t.symbols.intern("p");
    let ba_f = t.symbols.intern("buf_after");
    let gf_f = t.symbols.intern("g");
    t.structs.push(StructDef {
        name: h_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: ab_f, ty: TypeId::STRING, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: p_f, ty: pair_ty, offset_bytes: 16, slot_index: 4, span: sp() },
            StructFieldDef { name: ba_f, ty: TypeId::STRING, offset_bytes: 52, slot_index: 13, span: sp() },
            StructFieldDef { name: gf_f, ty: g_ty, offset_bytes: 68, slot_index: 17, span: sp() },
        ],
        size_bytes: 72,
        align_bytes: 4,
        total_slots: 18,
        is_copy: false,
        span: sp(),
    });
    let h_ty = TypeId::struct_type(1);

    let self_s = t.symbols.intern("self");
    let self_v = t.pod.push_expr(ExprView::Var(self_s), sp());
    let self_id = t.pod.push_expr(ExprView::FieldAccess { base: self_v, field: id_f }, sp());
    let drop_tag = str_lit(&mut t, "drop_g:");
    push_fn(
        &mut t,
        "Guard::drop",
        vec![(self_s, g_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        false,
        Some(0),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: drop_tag, newline: false }, sp()),
            (StmtView::Print { value: self_id, newline: true }, sp()),
        ],
    );

    let h_var_s = t.symbols.intern("h");
    let h_var = t.pod.push_expr(ExprView::Var(h_var_s), sp());
    let hp_expr = t.pod.push_expr(ExprView::FieldAccess { base: h_var, field: p_f }, sp());
    let a_s = t.symbols.intern("a");
    let b_s = t.symbols.intern("b");
    let mut b2 = [SymbolId::NONE; 8];
    b2[0] = a_s;
    b2[1] = b_s;
    let a_v = t.pod.push_expr(ExprView::Var(a_s), sp());
    let b_v = t.pod.push_expr(ExprView::Var(b_s), sp());
    let a_len = call(&mut t, "String::len", &[a_v]);
    let b_len = call(&mut t, "String::len", &[b_v]);
    let sum_ab = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a_len, rhs: b_len }, sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let arms = [
        MatchArm { enum_name: pair_s, variant_name: pv, is_wildcard: false, bindings: b2, binding_count: 2, body: sum_ab, span: sp() },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: c0, span: sp() },
    ];
    let (mas, mac) = t.pod.push_match_arms_with_muts_and_refs(&arms, &[0, 0], &[0b01, 0]);
    let m_expr = t.pod.push_expr(ExprView::Match { scrutinee: hp_expr, arm_start: mas, arm_count: mac }, sp());

    let s_ab = str_from(&mut t, "bef");
    let s_p1 = str_from(&mut t, "aa");
    let s_p2 = str_from(&mut t, "bbb");
    let (pls, plc) = t.pod.push_expr_list(&[s_p1, s_p2]);
    let p_init = t.pod.push_expr(ExprView::EnumInit { enum_name: pair_s, variant: pv, list_start: pls, payload_len: plc as u8 }, sp());
    let s_ba = str_from(&mut t, "af");
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let (gls, glc) = t.pod.push_expr_list(&[c77]);
    let g_init = t.pod.push_expr(ExprView::StructInit { struct_name: g_sym, list_start: gls, list_len: glc }, sp());
    let (hls, hlc) = t.pod.push_expr_list(&[s_ab, p_init, s_ba, g_init]);
    let h_init = t.pod.push_expr(ExprView::StructInit { struct_name: h_sym, list_start: hls, list_len: hlc }, sp());
    let t_s = t.symbols.intern("t");
    let t_v = t.pod.push_expr(ExprView::Var(t_s), sp());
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
            (StmtView::Let { name: h_var_s, mutable: false, ty: h_ty, init: h_init }, sp()),
            (StmtView::Let { name: t_s, mutable: false, ty: TypeId::I32, init: m_expr }, sp()),
            (StmtView::Print { value: t_v, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );
    assert_o0_o2_zero_leak(&t, 0, "5\ndrop_g:77\n");
}

#[test]
fn test_r16_borrowed_str_tuple_field_zero_leak() {
    let mut t = AstTable::default();
    let (tup_s, f0, f1) = (t.symbols.intern("__Tuple2_String_i32"), t.symbols.intern("_0"), t.symbols.intern("_1"));
    t.structs.push(StructDef {
        name: tup_s, name_span: sp(), total_slots: 5, size_bytes: 20, align_bytes: 4, is_copy: false, span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::STRING, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 16, slot_index: 4, span: sp() },
        ],
    });
    let (s_s, sr_s, t_s) = (t.symbols.intern("s"), t.symbols.intern("sr"), t.symbols.intern("tup"));
    let s_init = str_from(&mut t, "readonly");
    let sr_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s_s }, sp());
    let (sr_v, c1, c0) = (t.pod.push_expr(ExprView::Var(sr_s), sp()), t.pod.push_expr(ExprView::IntLit(1), sp()), t.pod.push_expr(ExprView::IntLit(0), sp()));
    let (ls, ll) = t.pod.push_expr_list(&[sr_v, c1]);
    let t_init = t.pod.push_expr(ExprView::StructInit { struct_name: tup_s, list_start: ls, list_len: ll }, sp());
    let t_v = t.pod.push_expr(ExprView::Var(t_s), sp());
    let tf0 = t.pod.push_expr(ExprView::FieldAccess { base: t_v, field: f0 }, sp());
    let dtf0 = t.pod.push_expr(ExprView::Deref(tf0), sp());
    let len_e = call(&mut t, "String::len", &[dtf0]);
    push_fn(&mut t, "main", Vec::new(), Vec::new(), TypeId::I32, false, None, None, &[
        (StmtView::Let { name: s_s, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
        (StmtView::Let { name: sr_s, mutable: false, ty: TypeId::STRING, init: sr_init }, sp()),
        (StmtView::Let { name: t_s, mutable: false, ty: TypeId::struct_type(0), init: t_init }, sp()),
        (StmtView::Print { value: len_e, newline: true }, sp()),
        (StmtView::Return(c0), sp()),
    ]);
    assert_o0_o2_zero_leak(&t, 0, "8\n");
}