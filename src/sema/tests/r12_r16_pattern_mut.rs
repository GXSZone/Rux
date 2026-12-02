use super::{
    add_test_fn, AstTable, BorrowKind, ExprId, ExprView, SemaAnalyzer, Span, StmtView, SymbolId,
    TypeId,
};

#[test]
fn test_r12_16_param_agg_sret_emits_e0401_while_16_scalar_str_passes() {
    use crate::core::pod_ast::{StructDef, StructFieldDef};

    let mut t = AstTable::default();
    let sp = Span::new(1, 20);
    let pair_s = t.symbols.intern("Pair");
    let f0 = t.symbols.intern("a");
    let f1 = t.symbols.intern("b");
    t.structs.push(StructDef {
        name: pair_s,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 8,
        align_bytes: 4,
        is_copy: true,
        total_slots: 2,
        span: sp,
    });
    let mut params16 = Vec::with_capacity(16);
    let mut call16_args = Vec::with_capacity(16);
    for i in 0..16 {
        params16.push((t.symbols.intern(&format!("p{}", i)), TypeId::I32));
        call16_args.push(t.pod.push_expr(ExprView::IntLit(i), sp));
    }

    add_test_fn(&mut t, "fn_16_scalar_str", params16.clone(), TypeId::STR, false, Vec::new());
    add_test_fn(&mut t, "fn_16_ret_string", params16.clone(), TypeId::STRING, false, Vec::new());
    add_test_fn(&mut t, "fn_16_ret_struct", params16, TypeId::struct_type(0), false, Vec::new());

    let (ls1, ac1) = t.pod.push_expr_list(&call16_args);
    let c_string = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("fn_16_ret_string"), list_start: ls1, arg_count: ac1 },
        sp,
    );
    let (ls2, ac2) = t.pod.push_expr_list(&call16_args);
    let c_struct = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("fn_16_ret_struct"), list_start: ls2, arg_count: ac2 },
        sp,
    );
    add_test_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![(StmtView::Expr(c_string), sp), (StmtView::Expr(c_struct), sp)],
    );

    let rep = SemaAnalyzer::analyze(&t);
    let e0401_msgs: Vec<&str> = rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0401")
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(e0401_msgs.len(), 4, "Expected 4 E0401 diagnostics (2 defs + 2 calls): {:?}", rep.diagnostics);
    assert!(
        e0401_msgs.iter().all(|m| m.contains("maximum supported is 15")),
        "Expected limit 15 wording: {:?}",
        e0401_msgs
    );
    assert!(
        !e0401_msgs.iter().any(|m| m.contains("fn_16_scalar_str")),
        "fn_16_scalar_str must remain exempt: {:?}",
        e0401_msgs
    );
}

#[test]
fn test_r12_1_ref_and_ref_mut_enum_pattern_borrow_rules() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm};

    let build_case = |use_ref_mut: bool, try_mut_call: bool, try_move_out: bool, reuse_after: bool| {
        let mut t = AstTable::default();
        let sp = Span::new(1, 20);
        let opt_s = t.symbols.intern("__Option_Vec_i32");
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
        let vec_ty = TypeId::vec_of(TypeId::I32);
        t.enums.push(EnumDef {
            name: opt_s,
            name_span: sp,
            variants: vec![
                EnumVariantDef {
                    name: none_s,
                    name_span: sp,
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: sp,
                },
                EnumVariantDef {
                    name: some_s,
                    name_span: sp,
                    discriminant: 1,
                    payload_types: vec![vec_ty],
                    span: sp,
                },
            ],
            max_payload_slots: 4,
            total_slots: 5,
            span: sp,
        });
        let opt_ty = TypeId::enum_type(0);

        let o_sym = t.symbols.intern("o");
        let s_sym = t.symbols.intern("v");
        let u_sym = t.symbols.intern("u");
        let t_sym = t.symbols.intern("t");

        let (ls_from, ac_from) = t.pod.push_expr_list(&[]);
        let vec_new = t.pod.push_expr(
            ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: ls_from, arg_count: ac_from },
            sp,
        );
        let (ls_some, ac_some) = t.pod.push_expr_list(&[vec_new]);
        let some_init = t.pod.push_expr(
            ExprView::EnumInit { enum_name: opt_s, variant: some_s, list_start: ls_some, payload_len: ac_some as u8 },
            sp,
        );
        let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp);
        let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp);
        let u_var = t.pod.push_expr(ExprView::Var(u_sym), sp);

        let body_expr = if try_mut_call {
            let c1 = t.pod.push_expr(ExprView::IntLit(1), sp);
            let (ls_p, ac_p) = t.pod.push_expr_list(&[s_var, c1]);
            t.pod.push_expr(
                ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: ls_p, arg_count: ac_p },
                sp,
            )
        } else if try_move_out {
            let (st_s, st_l) = t.pod.push_stmts(&[(
                StmtView::Let { name: t_sym, mutable: false, ty: vec_ty, init: s_var },
                sp,
            )]);
            t.pod.push_expr(
                ExprView::Block { stmt_start: st_s, stmt_len: st_l as u16, tail: ExprId::NONE },
                sp,
            )
        } else {
            let (ls_len, ac_len) = t.pod.push_expr_list(&[s_var]);
            t.pod.push_expr(
                ExprView::Call { callee: t.symbols.intern("Vec::len"), list_start: ls_len, arg_count: ac_len },
                sp,
            )
        };
        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp);
        let mut binds = [SymbolId::NONE; 8];
        binds[0] = s_sym;
        let arms1 = [
            MatchArm {
                enum_name: opt_s,
                variant_name: some_s,
                is_wildcard: false,
                bindings: binds,
                binding_count: 1,
                body: body_expr,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c0,
                span: sp,
            },
        ];
        let mut_mask = u8::from(use_ref_mut);
        let (a1_s, a1_c) = t.pod.push_match_arms_with_muts_and_refs(&arms1, &[mut_mask, 0], &[1, 0]);
        let m1 = t.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: a1_s, arm_count: a1_c }, sp);

        let mut stmts = vec![
            (StmtView::Let { name: o_sym, mutable: use_ref_mut, ty: opt_ty, init: some_init }, sp),
            (StmtView::Expr(m1), sp),
        ];
        if reuse_after {
            let mut binds2 = [SymbolId::NONE; 8];
            binds2[0] = u_sym;
            let (ls_len2, ac_len2) = t.pod.push_expr_list(&[u_var]);
            let len_u = t.pod.push_expr(
                ExprView::Call { callee: t.symbols.intern("Vec::len"), list_start: ls_len2, arg_count: ac_len2 },
                sp,
            );
            let arms2 = [
                MatchArm {
                    enum_name: opt_s,
                    variant_name: some_s,
                    is_wildcard: false,
                    bindings: binds2,
                    binding_count: 1,
                    body: len_u,
                    span: sp,
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 8],
                    binding_count: 0,
                    body: c0,
                    span: sp,
                },
            ];
            let (a2_s, a2_c) = t.pod.push_match_arms(&arms2);
            let m2 = t.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: a2_s, arm_count: a2_c }, sp);
            stmts.push((StmtView::Expr(m2), sp));
        }
        add_test_fn(&mut t, "main", Vec::new(), TypeId::UNIT, false, stmts);
        SemaAnalyzer::analyze(&t)
    };

    let rep_reuse = build_case(false, false, false, true);
    assert!(rep_reuse.diagnostics.is_empty(), "ref match + reuse must pass: {:?}", rep_reuse.diagnostics);

    let rep_ref_mut = build_case(true, true, false, true);
    assert!(rep_ref_mut.diagnostics.is_empty(), "ref mut push_str + reuse must pass: {:?}", rep_ref_mut.diagnostics);

    let rep_shared_mut = build_case(false, true, false, false);
    assert!(
        rep_shared_mut.diagnostics.iter().any(|d| d.code == "E0596"),
        "Expected E0596 when mutating behind shared ref binding: {:?}",
        rep_shared_mut.diagnostics
    );

    let rep_move_out = build_case(false, false, true, false);
    assert!(
        rep_move_out.diagnostics.iter().any(|d| d.code == "E0507"),
        "Expected E0507 when moving non-Copy value out of ref binding: {:?}",
        rep_move_out.diagnostics
    );
}

#[test]
fn test_r12_2_assign_same_var_move_and_reinit_rules() {
    let mut t = AstTable::default();
    let sp = Span::new(1, 20);
    let p_sym = t.symbols.intern("x");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp);
    add_test_fn(
        &mut t,
        "echo_s",
        vec![(p_sym, TypeId::STRING)],
        TypeId::STRING,
        false,
        vec![(StmtView::Return(p_var), sp)],
    );
    let c_sym = t.symbols.intern("c");
    add_test_fn(&mut t, "consume_s", vec![(c_sym, TypeId::STRING)], TypeId::UNIT, false, Vec::new());

    let s_sym = t.symbols.intern("s");
    let r_sym = t.symbols.intern("r");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp);
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp);
    let lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hi")), sp);
    let (ls_f, ac_f) = t.pod.push_expr_list(&[lit]);
    let s_init = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("String::from"), list_start: ls_f, arg_count: ac_f },
        sp,
    );
    let (ls_e, ac_e) = t.pod.push_expr_list(&[s_var]);
    let echo_call = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("echo_s"), list_start: ls_e, arg_count: ac_e },
        sp,
    );
    let (ls_l, ac_l) = t.pod.push_expr_list(&[s_var]);
    let len_call = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("String::len"), list_start: ls_l, arg_count: ac_l },
        sp,
    );

    let mut t_ok = t.clone();
    add_test_fn(
        &mut t_ok,
        "main",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: s_sym, mutable: true, ty: TypeId::STRING, init: s_init }, sp),
            (StmtView::Assign { target: s_sym, value: echo_call }, sp),
            (StmtView::Expr(len_call), sp),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&t_ok);
    assert!(rep_ok.diagnostics.is_empty(), "s = echo_s(s); s.len() must pass: {:?}", rep_ok.diagnostics);

    let mut t_moved = t.clone();
    let (ls_c, ac_c) = t_moved.pod.push_expr_list(&[s_var]);
    let consume_call = t_moved.pod.push_expr(
        ExprView::Call { callee: t_moved.symbols.intern("consume_s"), list_start: ls_c, arg_count: ac_c },
        sp,
    );
    add_test_fn(
        &mut t_moved,
        "main",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: s_sym, mutable: true, ty: TypeId::STRING, init: s_init }, sp),
            (StmtView::Expr(consume_call), sp),
            (StmtView::Assign { target: s_sym, value: echo_call }, sp),
        ],
    );
    let rep_moved = SemaAnalyzer::analyze(&t_moved);
    assert!(
        rep_moved.diagnostics.iter().any(|d| d.code == "E0382"),
        "Expected E0382 when RHS consumes already-moved s: {:?}",
        rep_moved.diagnostics
    );

    let mut t_loan = t;
    let borrow_s = t_loan.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s_sym }, sp);
    let (ls_rl, ac_rl) = t_loan.pod.push_expr_list(&[r_var]);
    let r_len = t_loan.pod.push_expr(
        ExprView::Call { callee: t_loan.symbols.intern("String::len"), list_start: ls_rl, arg_count: ac_rl },
        sp,
    );
    add_test_fn(
        &mut t_loan,
        "main",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: s_sym, mutable: true, ty: TypeId::STRING, init: s_init }, sp),
            (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::UNKNOWN, init: borrow_s }, sp),
            (StmtView::Assign { target: s_sym, value: echo_call }, sp),
            (StmtView::Expr(r_len), sp),
        ],
    );
    let rep_loan = SemaAnalyzer::analyze(&t_loan);
    assert!(
        rep_loan.diagnostics.iter().any(|d| d.code == "E0506"),
        "Expected E0506 when assigning while borrowed: {:?}",
        rep_loan.diagnostics
    );
}

#[test]
fn test_r14_ref_mut_immut_scrutinee_and_string_push_str_e0596() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm};
    let mut t = AstTable::default();
    let sp = Span::new(1, 20);
    let opt_s = t.symbols.intern("__Option_String");
    let none_s = t.symbols.intern("None");
    let some_s = t.symbols.intern("Some");
    t.enums.push(EnumDef {
        name: opt_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp, discriminant: 0, payload_types: Vec::new(), span: sp },
            EnumVariantDef { name: some_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let opt_ty = TypeId::enum_type(0);
    let o_sym = t.symbols.intern("o");
    let s_sym = t.symbols.intern("s");
    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp);
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp);
    let lit_hi = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hi")), sp);
    let lit_bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let (ls_f, ac_f) = t.pod.push_expr_list(&[lit_hi]);
    let s_from = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("String::from"), list_start: ls_f, arg_count: ac_f },
        sp,
    );
    let (ls_some, ac_some) = t.pod.push_expr_list(&[s_from]);
    let some_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_s, variant: some_s, list_start: ls_some, payload_len: ac_some as u8 },
        sp,
    );
    let (ls_ps, ac_ps) = t.pod.push_expr_list(&[s_var, lit_bang]);
    let push_call = t.pod.push_expr(
        ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls_ps, arg_count: ac_ps },
        sp,
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp);
    let mut binds = [SymbolId::NONE; 8];
    binds[0] = s_sym;
    let arms = [
        MatchArm { enum_name: opt_s, variant_name: some_s, is_wildcard: false, bindings: binds, binding_count: 1, body: push_call, span: sp },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: c0, span: sp },
    ];

    // 1) Immutable o with ref mut s => E0596
    let mut t1 = t.clone();
    let (a1_s, a1_c) = t1.pod.push_match_arms_with_muts_and_refs(&arms, &[1, 0], &[1, 0]);
    let m1 = t1.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: a1_s, arm_count: a1_c }, sp);
    add_test_fn(&mut t1, "main", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: o_sym, mutable: false, ty: opt_ty, init: some_init }, sp),
        (StmtView::Expr(m1), sp),
    ]);
    let rep1 = SemaAnalyzer::analyze(&t1);
    assert!(rep1.diagnostics.iter().any(|d| d.code == "E0596"), "Expected E0596 for ref mut on immutable o: {:?}", rep1.diagnostics);

    // 2) Shared ref s with String::push_str => E0596
    let mut t2 = t.clone();
    let (a2_s, a2_c) = t2.pod.push_match_arms_with_muts_and_refs(&arms, &[0, 0], &[1, 0]);
    let m2 = t2.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: a2_s, arm_count: a2_c }, sp);
    add_test_fn(&mut t2, "main", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: o_sym, mutable: true, ty: opt_ty, init: some_init }, sp),
        (StmtView::Expr(m2), sp),
    ]);
    let rep2 = SemaAnalyzer::analyze(&t2);
    assert!(rep2.diagnostics.iter().any(|d| d.code == "E0596"), "Expected E0596 for push_str behind shared ref: {:?}", rep2.diagnostics);

    // 3) Mutable o with ref mut s => OK; temporary Some(...) with ref mut s => OK
    let mut t3 = t;
    let (a3_s, a3_c) = t3.pod.push_match_arms_with_muts_and_refs(&arms, &[1, 0], &[1, 0]);
    let m3 = t3.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: a3_s, arm_count: a3_c }, sp);
    let m_tmp = t3.pod.push_expr(ExprView::Match { scrutinee: some_init, arm_start: a3_s, arm_count: a3_c }, sp);
    add_test_fn(&mut t3, "main", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: o_sym, mutable: true, ty: opt_ty, init: some_init }, sp),
        (StmtView::Expr(m3), sp),
        (StmtView::Expr(m_tmp), sp),
    ]);
    let rep3 = SemaAnalyzer::analyze(&t3);
    assert!(rep3.diagnostics.is_empty(), "Expected valid ref mut + temp scrutinee to pass: {:?}", rep3.diagnostics);
}

#[test]
fn test_r14_try_borrowed_non_copy_e0507_and_field_self_assign() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, StructDef, StructFieldDef};
    let mut t = AstTable::default();
    let sp = Span::new(1, 20);
    let res_copy_s = t.symbols.intern("__Result_Arr_8_Str");
    let res_noncopy_s = t.symbols.intern("__Result_String_Str");
    let err_s = t.symbols.intern("Err");
    let ok_s = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: res_copy_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::array_i32(8)], span: sp },
        ],
        max_payload_slots: 8,
        total_slots: 9,
        span: sp,
    });
    t.enums.push(EnumDef {
        name: res_noncopy_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let r_sym = t.symbols.intern("r");
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp);
    let r_deref = t.pod.push_expr(ExprView::Deref(r_var), sp);
    let try_r = t.pod.push_expr(ExprView::Try(r_deref), sp);

    // 1) &Result<[i32; 8], &str> ? => Copy, allowed
    let mut t_copy = t.clone();
    let fidx0 = t_copy.functions.len();
    add_test_fn(&mut t_copy, "try_copy", vec![(r_sym, TypeId::enum_type(0))], TypeId::enum_type(0), false, vec![
        (StmtView::Expr(try_r), sp),
    ]);
    t_copy.set_fn_param_borrows(fidx0, vec![Some(BorrowKind::Shared)]);
    let rep_copy = SemaAnalyzer::analyze(&t_copy);
    assert!(rep_copy.diagnostics.is_empty(), "Expected Copy &Result<[i32; 8], &str> ? to pass: {:?}", rep_copy.diagnostics);

    // 2) &Result<String, &str> ? => E0507
    let mut t_nc = t.clone();
    let fidx1 = t_nc.functions.len();
    add_test_fn(&mut t_nc, "try_nc", vec![(r_sym, TypeId::enum_type(1))], TypeId::enum_type(1), false, vec![
        (StmtView::Expr(try_r), sp),
    ]);
    t_nc.set_fn_param_borrows(fidx1, vec![Some(BorrowKind::Shared)]);
    let rep_nc = SemaAnalyzer::analyze(&t_nc);
    assert!(rep_nc.diagnostics.iter().any(|d| d.code == "E0507"), "Expected E0507 for &Result<String, &str> ?: {:?}", rep_nc.diagnostics);

    // 3) FieldAssign self-move writeback b.s = echo_s(b.s); println(b.s, b.n)
    let box_s = t.symbols.intern("BoxS");
    let sf_s = t.symbols.intern("s");
    let nf_s = t.symbols.intern("n");
    t.structs.push(StructDef {
        name: box_s,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: sf_s, ty: TypeId::STRING, slot_index: 0, offset_bytes: 0, span: sp },
            StructFieldDef { name: nf_s, ty: TypeId::I32, slot_index: 4, offset_bytes: 16, span: sp },
        ],
        total_slots: 5,
        size_bytes: 20,
        align_bytes: 8,
        is_copy: false,
        span: sp,
    });
    let box_ty = TypeId::struct_type(0);
    let x_sym = t.symbols.intern("x");
    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp);
    add_test_fn(&mut t, "echo_s", vec![(x_sym, TypeId::STRING)], TypeId::STRING, false, vec![(StmtView::Return(x_var), sp)]);
    let b_sym = t.symbols.intern("b");
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp);
    let b_s = t.pod.push_expr(ExprView::FieldAccess { base: b_var, field: sf_s }, sp);
    let b_n = t.pod.push_expr(ExprView::FieldAccess { base: b_var, field: nf_s }, sp);
    let lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("fld")), sp);
    let (ls_f, ac_f) = t.pod.push_expr_list(&[lit]);
    let s_from = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::from"), list_start: ls_f, arg_count: ac_f }, sp);
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_si, ac_si) = t.pod.push_expr_list(&[s_from, c1]);
    let b_init = t.pod.push_expr(ExprView::StructInit { struct_name: box_s, list_start: ls_si, list_len: ac_si }, sp);
    let (ls_ec, ac_ec) = t.pod.push_expr_list(&[b_s]);
    let echo_bs = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("echo_s"), list_start: ls_ec, arg_count: ac_ec }, sp);
    let (ls_len, ac_len) = t.pod.push_expr_list(&[b_s]);
    let bs_len = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: ls_len, arg_count: ac_len }, sp);
    add_test_fn(&mut t, "main", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: b_sym, mutable: true, ty: box_ty, init: b_init }, sp),
        (StmtView::FieldAssign { base: b_sym, field: sf_s, value: echo_bs }, sp),
        (StmtView::Expr(bs_len), sp),
        (StmtView::Expr(b_n), sp),
    ]);
    let rep_fa = SemaAnalyzer::analyze(&t);
    assert!(rep_fa.diagnostics.is_empty(), "Expected b.s = echo_s(b.s) to pass: {:?}", rep_fa.diagnostics);
}

#[test]
fn test_r14_borrowed_try_indexed_mut_method_and_copy_ref_pattern() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm};
    use crate::core::BinaryOp;
    let sp = Span::new(1, 10);

    // 1) R14-BUG1: (*get_ref_res(r))?, refs[0]?, (*(if flag > 0 { r1 } else { r2 }))? => E0507
    let mut t1 = AstTable::default();
    let res_s = t1.symbols.intern("__Result_String_Str");
    let err_s = t1.symbols.intern("Err");
    let ok_s = t1.symbols.intern("Ok");
    t1.enums.push(EnumDef {
        name: res_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let res_ty = TypeId::enum_type(0);
    let r_sym = t1.symbols.intern("r");
    let r1_sym = t1.symbols.intern("r1");
    let r2_sym = t1.symbols.intern("r2");
    let refs_sym = t1.symbols.intern("refs");
    let flag_sym = t1.symbols.intern("flag");
    let r_var = t1.pod.push_expr(ExprView::Var(r_sym), sp);
    let r1_var = t1.pod.push_expr(ExprView::Var(r1_sym), sp);
    let r2_var = t1.pod.push_expr(ExprView::Var(r2_sym), sp);
    let flag_var = t1.pod.push_expr(ExprView::Var(flag_sym), sp);
    let zero = t1.pod.push_expr(ExprView::IntLit(0), sp);
    let cond = t1.pod.push_expr(ExprView::Binary { op: BinaryOp::Gt, lhs: flag_var, rhs: zero }, sp);
    let get_fn = t1.symbols.intern("get_ref_res");
    let gf_idx = t1.functions.len();
    add_test_fn(&mut t1, "get_ref_res", vec![(r_sym, res_ty)], res_ty, false, vec![(StmtView::Return(r_var), sp)]);
    t1.set_fn_param_borrows(gf_idx, vec![Some(BorrowKind::Shared)]);
    t1.set_fn_ret_borrow(gf_idx, Some(BorrowKind::Shared));

    let (ls_g, ac_g) = t1.pod.push_expr_list(&[r_var]);
    let call_get = t1.pod.push_expr(ExprView::Call { callee: get_fn, list_start: ls_g, arg_count: ac_g }, sp);
    let deref_call = t1.pod.push_expr(ExprView::Deref(call_get), sp);
    let try_call = t1.pod.push_expr(ExprView::Try(deref_call), sp);
    let arr_idx = t1.pod.push_expr(ExprView::ArrayIndex { base: refs_sym, index: zero }, sp);
    let try_arr = t1.pod.push_expr(ExprView::Try(arr_idx), sp);
    let if_e = t1.pod.push_expr(ExprView::If { cond, then_expr: r1_var, else_expr: r2_var, has_else: true }, sp);
    let deref_if = t1.pod.push_expr(ExprView::Deref(if_e), sp);
    let try_if = t1.pod.push_expr(ExprView::Try(deref_if), sp);

    let f_bad_idx = t1.functions.len();
    add_test_fn(
        &mut t1,
        "bad_try",
        vec![
            (r_sym, res_ty),
            (refs_sym, TypeId::array_of(res_ty, 1)),
            (r1_sym, res_ty),
            (r2_sym, res_ty),
            (flag_sym, TypeId::I32),
        ],
        res_ty,
        false,
        vec![
            (StmtView::Expr(try_call), sp),
            (StmtView::Expr(try_arr), sp),
            (StmtView::Return(try_if), sp),
        ],
    );
    t1.set_fn_param_borrows(
        f_bad_idx,
        vec![
            Some(BorrowKind::Shared),
            Some(BorrowKind::Shared),
            Some(BorrowKind::Shared),
            Some(BorrowKind::Shared),
            None,
        ],
    );
    let rep1 = SemaAnalyzer::analyze(&t1);
    let e0507_cnt = rep1.diagnostics.iter().filter(|d| d.code == "E0507").count();
    assert_eq!(e0507_cnt, 3, "Expected 3 E0507 errors for borrowed Call/ArrayIndex/If ?, got: {:?}", rep1.diagnostics);

    // 2) R14-BUG4 / R14-NEW-2: immutable/shared indexed container String::push_str / Vec::push => E0596
    let mut t2 = AstTable::default();
    let v_sym = t2.symbols.intern("v");
    let arr_sym = t2.symbols.intern("arr");
    let rv_sym = t2.symbols.intern("rv");
    let v_var = t2.pod.push_expr(ExprView::Var(v_sym), sp);
    let z = t2.pod.push_expr(ExprView::IntLit(0), sp);
    let one = t2.pod.push_expr(ExprView::IntLit(1), sp);
    let bang = t2.pod.push_expr(ExprView::StrLit(t2.symbols.intern("!")), sp);
    let s_from = {
        let (ls, ac) = t2.pod.push_expr_list(&[bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::from"), list_start: ls, arg_count: ac }, sp)
    };
    let vec_new = t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let arr_lit = {
        let (ls, ac) = t2.pod.push_expr_list(&[s_from]);
        t2.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ac }, sp)
    };
    let v_idx0 = t2.pod.push_expr(ExprView::SliceIndex { base: v_var, index: z }, sp);
    let arr_idx0 = t2.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: z }, sp);
    let rv_var = t2.pod.push_expr(ExprView::Var(rv_sym), sp);
    let rv_idx0 = t2.pod.push_expr(ExprView::SliceIndex { base: rv_var, index: z }, sp);
    let push_v = {
        let (ls, ac) = t2.pod.push_expr_list(&[v_idx0, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let push_arr = {
        let (ls, ac) = t2.pod.push_expr_list(&[arr_idx0, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let push_rv = {
        let (ls, ac) = t2.pod.push_expr_list(&[rv_idx0, one]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("Vec::push"), list_start: ls, arg_count: ac }, sp)
    };
    let f_mut_idx = t2.functions.len();
    add_test_fn(
        &mut t2,
        "bad_idx_mut",
        vec![(rv_sym, TypeId::vec_of(TypeId::vec_of(TypeId::I32)))],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: v_sym, mutable: false, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
            (StmtView::Let { name: arr_sym, mutable: false, ty: TypeId::array_of(TypeId::STRING, 1), init: arr_lit }, sp),
            (StmtView::Expr(push_v), sp),
            (StmtView::Expr(push_arr), sp),
            (StmtView::Expr(push_rv), sp),
        ],
    );
    t2.set_fn_param_borrows(f_mut_idx, vec![Some(BorrowKind::Shared)]);
    let rep2 = SemaAnalyzer::analyze(&t2);
    let e0596_cnt = rep2.diagnostics.iter().filter(|d| d.code == "E0596").count();
    assert_eq!(e0596_cnt, 3, "Expected 3 E0596 errors for immutable/shared indexed mut methods, got: {:?}", rep2.diagnostics);

    // 3) R14-NEW-3: Some(ref n) => *n = 99 on Copy payload => E0594, while ref mut n => OK
    let mut t3 = AstTable::default();
    let opt_s = t3.symbols.intern("Option");
    let none_s = t3.symbols.intern("None");
    let some_s = t3.symbols.intern("Some");
    t3.enums.push(EnumDef {
        name: opt_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp, discriminant: 0, payload_types: Vec::new(), span: sp },
            EnumVariantDef { name: some_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp,
    });
    let opt_ty = TypeId::enum_type(0);
    let o_sym = t3.symbols.intern("o");
    let o_var = t3.pod.push_expr(ExprView::Var(o_sym), sp);
    let n_sym = t3.symbols.intern("n");
    let v42 = t3.pod.push_expr(ExprView::IntLit(42), sp);
    let v99 = t3.pod.push_expr(ExprView::IntLit(99), sp);
    let (ls_o, ac_o) = t3.pod.push_expr_list(&[v42]);
    let some_init = t3.pod.push_expr(ExprView::EnumInit { enum_name: opt_s, variant: some_s, list_start: ls_o, payload_len: ac_o as u8 }, sp);
    let (st_da, len_da) = t3.pod.push_stmts(&[(StmtView::DerefAssign { target: n_sym, value: v99 }, sp)]);
    let blk_da = t3.pod.push_expr(ExprView::Block { stmt_start: st_da, stmt_len: len_da as u16, tail: ExprId::NONE }, sp);
    let z0 = t3.pod.push_expr(ExprView::IntLit(0), sp);
    let mut binds = [SymbolId::NONE; 8];
    binds[0] = n_sym;
    let arms = [
        MatchArm { enum_name: opt_s, variant_name: some_s, is_wildcard: false, bindings: binds, binding_count: 1, body: blk_da, span: sp },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: z0, span: sp },
    ];
    let (as_bad, ac_bad) = t3.pod.push_match_arms_with_muts_and_refs(&arms, &[0, 0], &[1, 0]);
    let m_bad = t3.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: as_bad, arm_count: ac_bad }, sp);
    add_test_fn(&mut t3, "bad_ref_copy", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: o_sym, mutable: false, ty: opt_ty, init: some_init }, sp),
        (StmtView::Expr(m_bad), sp),
    ]);
    let rep3 = SemaAnalyzer::analyze(&t3);
    assert!(rep3.diagnostics.iter().any(|d| d.code == "E0594"), "Expected E0594 for Some(ref n) => *n = 99, got: {:?}", rep3.diagnostics);

    let mut t4 = t3;
    t4.functions.clear();
    let (as_ok, ac_ok) = t4.pod.push_match_arms_with_muts_and_refs(&arms, &[1, 0], &[1, 0]);
    let m_ok = t4.pod.push_expr(ExprView::Match { scrutinee: o_var, arm_start: as_ok, arm_count: ac_ok }, sp);
    add_test_fn(&mut t4, "ok_ref_mut_copy", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: o_sym, mutable: true, ty: opt_ty, init: some_init }, sp),
        (StmtView::Expr(m_ok), sp),
    ]);
    let rep4 = SemaAnalyzer::analyze(&t4);
    assert!(rep4.diagnostics.is_empty(), "Expected Some(ref mut n) => *n = 99 to pass, got: {:?}", rep4.diagnostics);
}

#[test]
fn test_r15_bug1_bug3_bug4_sema_guards() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm, StructDef, StructFieldDef};

    let sp = Span::new(10, 20);
    // 1) R15-BUG1: tuple field & match forwarding &Result<String, &str> into ? => E0507
    let mut t1 = AstTable::default();
    let res_s = t1.symbols.intern("__Result_String_Str");
    let err_s = t1.symbols.intern("Err");
    let ok_s = t1.symbols.intern("Ok");
    t1.enums.push(EnumDef {
        name: res_s,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let res_ty = TypeId::enum_type(0);
    let f0 = t1.symbols.intern("_0");
    let f1 = t1.symbols.intern("_1");
    let tup_s = t1.symbols.intern("__Tuple2_ResStr_i32");
    t1.structs.push(StructDef {
        name: tup_s,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: res_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let tup_ty = TypeId::struct_type(0);
    let r_sym = t1.symbols.intern("r");
    let t_sym = t1.symbols.intern("t");
    let x_sym = t1.symbols.intern("x");
    let y_sym = t1.symbols.intern("y");
    let r_var = t1.pod.push_expr(ExprView::Var(r_sym), sp);
    let one = t1.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_tup, ac_tup) = t1.pod.push_expr_list(&[r_var, one]);
    let tup_init = t1.pod.push_expr(ExprView::StructInit { struct_name: tup_s, list_start: ls_tup, list_len: ac_tup }, sp);
    let t_var = t1.pod.push_expr(ExprView::Var(t_sym), sp);
    let t_0 = t1.pod.push_expr(ExprView::FieldAccess { base: t_var, field: f0 }, sp);
    let deref_t0 = t1.pod.push_expr(ExprView::Deref(t_0), sp);
    let try_t0 = t1.pod.push_expr(ExprView::Try(deref_t0), sp);
    let x_var = t1.pod.push_expr(ExprView::Var(x_sym), sp);
    let deref_x = t1.pod.push_expr(ExprView::Deref(x_var), sp);
    let try_x = t1.pod.push_expr(ExprView::Try(deref_x), sp);
    let m_arms = [
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: r_var, span: sp },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: r_var, span: sp },
    ];
    let (mas, mac) = t1.pod.push_match_arms(&m_arms);
    let m_init = t1.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: mas, arm_count: mac }, sp);
    let y_var = t1.pod.push_expr(ExprView::Var(y_sym), sp);
    let deref_y = t1.pod.push_expr(ExprView::Deref(y_var), sp);
    let try_y = t1.pod.push_expr(ExprView::Try(deref_y), sp);
    add_test_fn(
        &mut t1,
        "bad_tup_match_try",
        vec![(r_sym, res_ty)],
        res_ty,
        false,
        vec![
            (StmtView::Let { name: t_sym, mutable: false, ty: tup_ty, init: tup_init }, sp),
            (StmtView::Expr(try_t0), sp),
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::UNKNOWN, init: t_0 }, sp),
            (StmtView::Expr(try_x), sp),
            (StmtView::Let { name: y_sym, mutable: false, ty: TypeId::UNKNOWN, init: m_init }, sp),
            (StmtView::Return(try_y), sp),
        ],
    );
    t1.set_fn_param_borrows(0, vec![Some(BorrowKind::Shared)]);
    let rep1 = SemaAnalyzer::analyze(&t1);
    assert_eq!(rep1.diagnostics.iter().filter(|d| d.code == "E0507").count(), 3, "got {:?}", rep1.diagnostics);

    // 2) R15-BUG3: Call / If / Match / Block shared ref mut method => E0596, while &mut passes
    let mut t2 = AstTable::default();
    let v_sym = t2.symbols.intern("v");
    let v1_sym = t2.symbols.intern("v1");
    let s1_sym = t2.symbols.intern("s1");
    let s2_sym = t2.symbols.intern("s2");
    let v_var = t2.pod.push_expr(ExprView::Var(v_sym), sp);
    let v1_var = t2.pod.push_expr(ExprView::Var(v1_sym), sp);
    let s1_bor = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s1_sym }, sp);
    let s2_bor = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s2_sym }, sp);
    let v1_bor = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v1_sym }, sp);
    let s1_mut_bor = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: s1_sym }, sp);
    let s2_mut_bor = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: s2_sym }, sp);
    let bang = t2.pod.push_expr(ExprView::StrLit(t2.symbols.intern("!")), sp);
    let z = t2.pod.push_expr(ExprView::IntLit(0), sp);
    let btrue = t2.pod.push_expr(ExprView::BoolLit(true), sp);
    add_test_fn(&mut t2, "get_v", vec![(v_sym, TypeId::vec_of(TypeId::STRING))], TypeId::vec_of(TypeId::STRING), false, vec![(StmtView::Return(v_var), sp)]);
    t2.set_fn_param_borrows(0, vec![Some(BorrowKind::Shared)]);
    t2.set_fn_ret_borrow(0, Some(BorrowKind::Shared));

    let call_get_v = {
        let (ls, ac) = t2.pod.push_expr_list(&[v1_bor]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("get_v"), list_start: ls, arg_count: ac }, sp)
    };
    let idx_get_v = t2.pod.push_expr(ExprView::SliceIndex { base: call_get_v, index: z }, sp);
    let call_push_str = {
        let (ls, ac) = t2.pod.push_expr_list(&[idx_get_v, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let if_shared = t2.pod.push_expr(ExprView::If { cond: btrue, then_expr: s1_bor, else_expr: s2_bor, has_else: true }, sp);
    let deref_if_shared = t2.pod.push_expr(ExprView::Deref(if_shared), sp);
    let if_push_str = {
        let (ls, ac) = t2.pod.push_expr_list(&[deref_if_shared, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let match_arms = [
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: s1_bor, span: sp },
        MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: s2_bor, span: sp },
    ];
    let (mas2, mac2) = t2.pod.push_match_arms(&match_arms);
    let match_shared = t2.pod.push_expr(ExprView::Match { scrutinee: z, arm_start: mas2, arm_count: mac2 }, sp);
    let deref_match_shared = t2.pod.push_expr(ExprView::Deref(match_shared), sp);
    let match_push_str = {
        let (ls, ac) = t2.pod.push_expr_list(&[deref_match_shared, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let lv_sym = t2.symbols.intern("lv");
    let lv_idx = t2.pod.push_expr(ExprView::ArrayIndex { base: lv_sym, index: z }, sp);
    let lv_push_str = {
        let (ls, ac) = t2.pod.push_expr_list(&[lv_idx, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let if_mut = t2.pod.push_expr(ExprView::If { cond: btrue, then_expr: s1_mut_bor, else_expr: s2_mut_bor, has_else: true }, sp);
    let deref_if_mut = t2.pod.push_expr(ExprView::Deref(if_mut), sp);
    let ok_if_mut_push = {
        let (ls, ac) = t2.pod.push_expr_list(&[deref_if_mut, bang]);
        t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let vec_new = t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let str_new = t2.pod.push_expr(ExprView::Call { callee: t2.symbols.intern("String::new"), list_start: 0, arg_count: 0 }, sp);
    add_test_fn(
        &mut t2,
        "bad_shared_muts",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: v1_sym, mutable: false, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
            (StmtView::Let { name: s1_sym, mutable: true, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Let { name: s2_sym, mutable: true, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Expr(call_push_str), sp),
            (StmtView::Expr(if_push_str), sp),
            (StmtView::Expr(match_push_str), sp),
            (StmtView::Let { name: lv_sym, mutable: false, ty: TypeId::UNKNOWN, init: call_get_v }, sp),
            (StmtView::Expr(lv_push_str), sp),
            (StmtView::Expr(ok_if_mut_push), sp),
        ],
    );
    let rep2 = SemaAnalyzer::analyze(&t2);
    assert_eq!(rep2.diagnostics.iter().filter(|d| d.code == "E0596").count(), 6, "got {:?}", rep2.diagnostics);
    let _ = v1_var;

    // 3) R15-BUG4: placeholder Result/Option compatible with __Result_*/__Option_*, but Result vs Option => E0308
    let mut t3 = AstTable::default();
    let ph_res = t3.symbols.intern("Result");
    let mono_res = t3.symbols.intern("__Result_i32_Str");
    let ph_opt = t3.symbols.intern("Option");
    let ok_s2 = t3.symbols.intern("Ok");
    let err_s2 = t3.symbols.intern("Err");
    let some_s2 = t3.symbols.intern("Some");
    t3.enums.push(EnumDef { name: ph_res, name_span: sp, variants: vec![EnumVariantDef { name: err_s2, name_span: sp, discriminant: 0, payload_types: vec![TypeId::I32], span: sp }, EnumVariantDef { name: ok_s2, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp }], max_payload_slots: 1, total_slots: 2, span: sp });
    t3.enums.push(EnumDef { name: mono_res, name_span: sp, variants: vec![EnumVariantDef { name: err_s2, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp }, EnumVariantDef { name: ok_s2, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp }], max_payload_slots: 4, total_slots: 5, span: sp });
    t3.enums.push(EnumDef { name: ph_opt, name_span: sp, variants: vec![EnumVariantDef { name: some_s2, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp }], max_payload_slots: 1, total_slots: 2, span: sp });
    let v25 = t3.pod.push_expr(ExprView::IntLit(25), sp);
    let e_ok = { let (ls, ac) = t3.pod.push_expr_list(&[v25]); t3.pod.push_expr(ExprView::EnumInit { enum_name: ph_res, variant: ok_s2, list_start: ls, payload_len: ac as u8 }, sp) };
    let sx = t3.pod.push_expr(ExprView::StrLit(t3.symbols.intern("x")), sp);
    let e_err = { let (ls, ac) = t3.pod.push_expr_list(&[sx]); t3.pod.push_expr(ExprView::EnumInit { enum_name: mono_res, variant: err_s2, list_start: ls, payload_len: ac as u8 }, sp) };
    let v1 = t3.pod.push_expr(ExprView::IntLit(1), sp);
    let e_some = { let (ls, ac) = t3.pod.push_expr_list(&[v1]); t3.pod.push_expr(ExprView::EnumInit { enum_name: ph_opt, variant: some_s2, list_start: ls, payload_len: ac as u8 }, sp) };
    let ok_arr = { let (ls, ac) = t3.pod.push_expr_list(&[e_ok, e_err]); t3.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ac }, sp) };
    let mono_ok_str = t3.symbols.intern("__Result_Str_i32");
    t3.enums.push(EnumDef { name: mono_ok_str, name_span: sp, variants: vec![EnumVariantDef { name: err_s2, name_span: sp, discriminant: 0, payload_types: vec![TypeId::I32], span: sp }, EnumVariantDef { name: ok_s2, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STR], span: sp }], max_payload_slots: 4, total_slots: 5, span: sp });
    let e_ok_str = { let (ls, ac) = t3.pod.push_expr_list(&[sx]); t3.pod.push_expr(ExprView::EnumInit { enum_name: mono_ok_str, variant: ok_s2, list_start: ls, payload_len: ac as u8 }, sp) };
    let bad_arr = { let (ls, ac) = t3.pod.push_expr_list(&[e_ok, e_some]); t3.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ac }, sp) };
    let bad_conflict = { let (ls, ac) = t3.pod.push_expr_list(&[e_ok, e_ok_str]); t3.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ac }, sp) };
    let a1 = t3.symbols.intern("a1");
    let a2 = t3.symbols.intern("a2");
    let a3 = t3.symbols.intern("a3");
    add_test_fn(&mut t3, "arr_mix", Vec::new(), TypeId::UNIT, false, vec![
        (StmtView::Let { name: a1, mutable: false, ty: TypeId::UNKNOWN, init: ok_arr }, sp),
        (StmtView::Let { name: a2, mutable: false, ty: TypeId::UNKNOWN, init: bad_arr }, sp),
        (StmtView::Let { name: a3, mutable: false, ty: TypeId::UNKNOWN, init: bad_conflict }, sp),
    ]);
    let rep3 = SemaAnalyzer::analyze(&t3);
    assert_eq!(rep3.diagnostics.iter().filter(|d| d.code == "E0308").count(), 2, "got {:?}", rep3.diagnostics);
}


#[test]
fn test_r16_deref_match_unwrap_e0507_and_shared_vec_index_e0596() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm, StructDef, StructFieldDef};
    let mut t = AstTable::default();
    let sp = Span::new(0, 1);
    let (res_s, ok_s, err_s) = (t.symbols.intern("__Result_String_Str"), t.symbols.intern("Ok"), t.symbols.intern("Err"));
    t.enums.push(EnumDef {
        name: res_s, name_span: sp, span: sp, max_payload_slots: 4, total_slots: 5,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
    });
    let res_ty = TypeId::enum_type(0);
    let (tup_s, f0_s, f1_s) = (t.symbols.intern("__Tuple2_Res_i32"), t.symbols.intern("_0"), t.symbols.intern("_1"));
    t.structs.push(StructDef {
        name: tup_s, name_span: sp, span: sp, size_bytes: 24, align_bytes: 4, total_slots: 6, is_copy: false,
        fields: vec![
            StructFieldDef { name: f0_s, ty: res_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1_s, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
    });
    let (r_s, t_s, b_s, z, one) = (t.symbols.intern("r"), t.symbols.intern("tup"), t.symbols.intern("u"), t.pod.push_expr(ExprView::IntLit(0), sp), t.pod.push_expr(ExprView::IntLit(1), sp));
    let r_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: r_s }, sp);
    let tup_init = { let (ls, ll) = t.pod.push_expr_list(&[r_bor, one]); t.pod.push_expr(ExprView::StructInit { struct_name: tup_s, list_start: ls, list_len: ll }, sp) };
    let t_f0 = { let tv = t.pod.push_expr(ExprView::Var(t_s), sp); t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0_s }, sp) };
    let deref_f0 = t.pod.push_expr(ExprView::Deref(t_f0), sp);
    let mut b1 = [SymbolId::NONE; 8];
    b1[0] = b_s;
    let bv = t.pod.push_expr(ExprView::Var(b_s), sp);
    let arms = [
        MatchArm { enum_name: res_s, variant_name: ok_s, is_wildcard: false, bindings: b1, binding_count: 1, body: bv, span: sp },
        MatchArm { enum_name: res_s, variant_name: err_s, is_wildcard: false, bindings: b1, binding_count: 1, body: z, span: sp },
    ];
    let (mas, mac) = t.pod.push_match_arms(&arms);
    let m_unwrap = t.pod.push_expr(ExprView::Match { scrutinee: deref_f0, arm_start: mas, arm_count: mac }, sp);
    let (v1_s, v2_s, rv_s) = (t.symbols.intern("v1"), t.symbols.intern("v2"), t.symbols.intern("rv"));
    let v1_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v1_s }, sp);
    let v2_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2_s }, sp);
    let bt = t.pod.push_expr(ExprView::BoolLit(true), sp);
    let if_sh = t.pod.push_expr(ExprView::If { cond: bt, then_expr: v1_bor, else_expr: v2_bor, has_else: true }, sp);
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let idx_if = t.pod.push_expr(ExprView::SliceIndex { base: if_sh, index: z }, sp);
    let idx_rv = t.pod.push_expr(ExprView::ArrayIndex { base: rv_s, index: z }, sp);
    let c1 = { let (ls, ac) = t.pod.push_expr_list(&[idx_if, bang]); t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Self::push_str"), list_start: ls, arg_count: ac }, sp) };
    let c2 = { let (ls, ac) = t.pod.push_expr_list(&[idx_rv, bang]); t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp) };
    let vec_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    add_test_fn(&mut t, "r16_checks", vec![(r_s, res_ty)], TypeId::UNIT, false, vec![
        (StmtView::Let { name: t_s, mutable: false, ty: TypeId::struct_type(0), init: tup_init }, sp),
        (StmtView::Expr(m_unwrap), sp),
        (StmtView::Let { name: v1_s, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
        (StmtView::Let { name: v2_s, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
        (StmtView::Let { name: rv_s, mutable: false, ty: TypeId::UNKNOWN, init: if_sh }, sp),
        (StmtView::Expr(c1), sp),
        (StmtView::Expr(c2), sp),
    ]);
    let rep = SemaAnalyzer::analyze(&t);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0507"), "expected E0507, got {:?}", rep.diagnostics);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0596").count(), 3, "got {:?}", rep.diagnostics);
}