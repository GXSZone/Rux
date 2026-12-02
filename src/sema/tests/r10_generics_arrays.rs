use super::{add_test_fn, AstTable, ExprView, SemaAnalyzer, Span, StmtId, StmtView, SymbolId, TypeId};

#[test]
fn test_r10_sema_skips_uninstantiated_generic_and_checks_mono_str() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);

    let x_sym = table.symbols.intern("x");
    let bad_call_sym = table.symbols.intern("nonexistent_in_generic_template");
    let (ls, ac) = table.pod.push_expr_list(&[]);
    let bad_call = table.pod.push_expr(
        ExprView::Call {
            callee: bad_call_sym,
            list_start: ls,
            arg_count: ac,
        },
        sp,
    );
    add_test_fn(
        &mut table,
        "unused_gen",
        vec![(x_sym, TypeId::GENERIC_T)],
        TypeId::GENERIC_T,
        true,
        vec![(StmtView::Return(bad_call), sp)],
    );

    let a_sym = table.symbols.intern("a");
    let a_var = table.pod.push_expr(ExprView::Var(a_sym), sp);
    add_test_fn(
        &mut table,
        "pick_gen__mono___str",
        vec![(a_sym, TypeId::STR)],
        TypeId::STR,
        false,
        vec![(StmtView::Return(a_var), sp)],
    );

    let lit_sym = table.symbols.intern("hello");
    let lit_expr = table.pod.push_expr(ExprView::StrLit(lit_sym), sp);
    let mono_callee = table.symbols.intern("pick_gen__mono___str");
    let (cls, cac) = table.pod.push_expr_list(&[lit_expr]);
    let call_expr = table.pod.push_expr(
        ExprView::Call {
            callee: mono_callee,
            list_start: cls,
            arg_count: cac,
        },
        sp,
    );
    let res_sym = table.symbols.intern("res");
    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![(
            StmtView::Let {
                name: res_sym,
                mutable: false,
                ty: TypeId::STR,
                init: call_expr,
            },
            sp,
        )],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.diagnostics.is_empty(),
        "Expected zero diagnostics when skipping generic template function: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_r10_sema_generic_str_sret_15_vs_16_param_limit() {
    let mut table_ok = AstTable::default();
    let sp = Span::new(10, 20);
    let mut p15 = Vec::new();
    for i in 0..15 {
        let ps = table_ok.symbols.intern(&format!("p{}", i));
        p15.push((ps, if i == 0 { TypeId::STR } else { TypeId::I32 }));
    }
    let ret0 = table_ok.pod.push_expr(ExprView::Var(p15[0].0), sp);
    add_test_fn(
        &mut table_ok,
        "gen15__mono___str",
        p15.clone(),
        TypeId::STR,
        false,
        vec![(StmtView::Return(ret0), sp)],
    );
    let rep_ok = SemaAnalyzer::analyze(&table_ok);
    assert!(
        rep_ok.diagnostics.is_empty(),
        "15-param mono -> &str (sret) must pass Sema: {:?}",
        rep_ok.diagnostics
    );

    let mut table_err = AstTable::default();
    let mut p16_gen = Vec::new();
    let mut p16_mono = Vec::new();
    for i in 0..16 {
        let ps_g = table_err.symbols.intern(&format!("g{}", i));
        p16_gen.push((ps_g, TypeId::GENERIC_T));
        let ps_m = table_err.symbols.intern(&format!("m{}", i));
        p16_mono.push((ps_m, if i == 0 { TypeId::STR } else { TypeId::I32 }));
    }
    let ret_g = table_err.pod.push_expr(ExprView::Var(p16_gen[0].0), sp);
    add_test_fn(
        &mut table_err,
        "gen16",
        p16_gen,
        TypeId::GENERIC_T,
        true,
        vec![(StmtView::Return(ret_g), sp)],
    );
    let ret_m = table_err.pod.push_expr(ExprView::Var(p16_mono[0].0), sp);
    add_test_fn(
        &mut table_err,
        "gen16__mono___str",
        p16_mono,
        TypeId::STR,
        false,
        vec![(StmtView::Return(ret_m), sp)],
    );
    let rep_err = SemaAnalyzer::analyze(&table_err);
    assert_eq!(
        rep_err.diagnostics.len(),
        1,
        "Expected single E0401 on monomorphized 16-param sret fn (skipping generic template): {:?}",
        rep_err.diagnostics
    );
    assert_eq!(rep_err.diagnostics[0].code, "E0401");
    assert!(rep_err.diagnostics[0].message.contains("gen16__mono___str"));
}

#[test]
fn test_r10_sema_generic_non_copy_move_tracking() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);
    let v_sym = table.symbols.intern("v");
    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
    add_test_fn(
        &mut table,
        "take_val__mono__String",
        vec![(v_sym, TypeId::STRING)],
        TypeId::I32,
        false,
        vec![(StmtView::Return(one), sp)],
    );

    let s_sym = table.symbols.intern("s");
    let from_callee = table.symbols.intern("String::from");
    let lit_sym = table.symbols.intern("owned");
    let lit_e = table.pod.push_expr(ExprView::StrLit(lit_sym), sp);
    let (fls, fac) = table.pod.push_expr_list(&[lit_e]);
    let init_str = table.pod.push_expr(
        ExprView::Call {
            callee: from_callee,
            list_start: fls,
            arg_count: fac,
        },
        sp,
    );
    let s_var1 = table.pod.push_expr(ExprView::Var(s_sym), sp);
    let take_callee = table.symbols.intern("take_val__mono__String");
    let (cls, cac) = table.pod.push_expr_list(&[s_var1]);
    let call_take = table.pod.push_expr(
        ExprView::Call {
            callee: take_callee,
            list_start: cls,
            arg_count: cac,
        },
        sp,
    );
    let s_var2 = table.pod.push_expr(ExprView::Var(s_sym), sp);
    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (
                StmtView::Let {
                    name: s_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: init_str,
                },
                sp,
            ),
            (StmtView::Expr(call_take), sp),
            (
                StmtView::Print {
                    value: s_var2,
                    newline: true,
                },
                sp,
            ),
        ],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        !report.diagnostics.is_empty(),
        "Expected Sema use-after-move error when monomorphized generic consumes String"
    );
}

#[test]
fn test_r10_typed_fixed_array_element_mismatch_and_non_copy_move() {
    let sp = Span::new(10, 20);

    // 1. Valid [&str; 2] passes cleanly.
    let mut ok_table = AstTable::default();
    let arr_sym = ok_table.symbols.intern("arr");
    let lit1 = ok_table.symbols.intern("lit");
    let lit2 = ok_table.symbols.intern("two");
    let e1 = ok_table.pod.push_expr(ExprView::StrLit(lit1), sp);
    let e2 = ok_table.pod.push_expr(ExprView::StrLit(lit2), sp);
    let (ls, ll) = ok_table.pod.push_expr_list(&[e1, e2]);
    let arr_lit = ok_table.pod.push_expr(
        ExprView::ArrayLit {
            list_start: ls,
            list_len: ll,
        },
        sp,
    );
    let idx0 = ok_table.pod.push_expr(ExprView::IntLit(0), sp);
    let idx_read = ok_table.pod.push_expr(
        ExprView::ArrayIndex {
            base: arr_sym,
            index: idx0,
        },
        sp,
    );
    add_test_fn(
        &mut ok_table,
        "ok_str_arr",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (
                StmtView::Let {
                    name: arr_sym,
                    mutable: false,
                    ty: TypeId::array_of(TypeId::STR, 2),
                    init: arr_lit,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: idx_read,
                    newline: true,
                },
                sp,
            ),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&ok_table);
    assert!(
        ok_rep.diagnostics.is_empty(),
        "Valid [&str; 2] must pass Sema, got {:?}",
        ok_rep.diagnostics
    );

    // 2. Type mismatch: [&str; 2] initialized with [i32; 2] triggers E0308.
    let mut bad_ty_table = AstTable::default();
    let barr_sym = bad_ty_table.symbols.intern("bad");
    let n1 = bad_ty_table.pod.push_expr(ExprView::IntLit(1), sp);
    let n2 = bad_ty_table.pod.push_expr(ExprView::IntLit(2), sp);
    let (bls, bll) = bad_ty_table.pod.push_expr_list(&[n1, n2]);
    let bad_lit = bad_ty_table.pod.push_expr(
        ExprView::ArrayLit {
            list_start: bls,
            list_len: bll,
        },
        sp,
    );
    add_test_fn(
        &mut bad_ty_table,
        "bad_str_arr",
        vec![],
        TypeId::UNIT,
        false,
        vec![(
            StmtView::Let {
                name: barr_sym,
                mutable: false,
                ty: TypeId::array_of(TypeId::STR, 2),
                init: bad_lit,
            },
            sp,
        )],
    );
    let bad_rep = SemaAnalyzer::analyze(&bad_ty_table);
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0308"),
        "Mismatched [&str; 2] element type must emit E0308, got {:?}",
        bad_rep.diagnostics
    );

    // 3. Non-Copy [String; 1] consumes String element and rejects subsequent use (E0382).
    let mut mv_table = AstTable::default();
    let s_sym = mv_table.symbols.intern("s");
    let a_sym = mv_table.symbols.intern("a");
    let from_sym = mv_table.symbols.intern("String::from");
    let raw_sym = mv_table.symbols.intern("hello");
    let raw_e = mv_table.pod.push_expr(ExprView::StrLit(raw_sym), sp);
    let (fls, flen) = mv_table.pod.push_expr_list(&[raw_e]);
    let s_init = mv_table.pod.push_expr(
        ExprView::Call {
            callee: from_sym,
            list_start: fls,
            arg_count: flen,
        },
        sp,
    );
    let s_use1 = mv_table.pod.push_expr(ExprView::Var(s_sym), sp);
    let (als, alen) = mv_table.pod.push_expr_list(&[s_use1]);
    let a_init = mv_table.pod.push_expr(
        ExprView::ArrayLit {
            list_start: als,
            list_len: alen,
        },
        sp,
    );
    let s_use2 = mv_table.pod.push_expr(ExprView::Var(s_sym), sp);
    add_test_fn(
        &mut mv_table,
        "non_copy_arr_move",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (
                StmtView::Let {
                    name: s_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: s_init,
                },
                sp,
            ),
            (
                StmtView::Let {
                    name: a_sym,
                    mutable: false,
                    ty: TypeId::array_of(TypeId::STRING, 1),
                    init: a_init,
                },
                sp,
            ),
            (
                StmtView::Print {
                    value: s_use2,
                    newline: true,
                },
                sp,
            ),
        ],
    );
    let mv_rep = SemaAnalyzer::analyze(&mv_table);
    assert!(
        mv_rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Using String after moving into [String; 1] must emit E0382, got {:?}",
        mv_rep.diagnostics
    );
}

fn add_concrete_opt_enum(table: &mut AstTable, name: &str, payload: TypeId) -> TypeId {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef};
    let zsp = Span::new(1, 2);
    let esym = table.symbols.intern(name);
    let none_s = table.symbols.intern("None");
    let some_s = table.symbols.intern("Some");
    let pslots = if payload == TypeId::STR || payload == TypeId::STRING { 4 } else { 1 };
    let idx = table.enums.len();
    table.enums.push(EnumDef {
        name: esym,
        name_span: zsp,
        variants: vec![
            EnumVariantDef {
                name: none_s,
                name_span: zsp,
                discriminant: 0,
                payload_types: Vec::new(),
                span: zsp,
            },
            EnumVariantDef {
                name: some_s,
                name_span: zsp,
                discriminant: 1,
                payload_types: vec![payload],
                span: zsp,
            },
        ],
        max_payload_slots: pslots,
        total_slots: 1 + pslots,
        span: zsp,
    });
    TypeId::enum_type(idx as u32)
}

#[test]
fn test_r10_1_sema_vec_pop_option_tag_probe_and_move_tracking() {
    use crate::core::pod_ast::MatchArm;

    let sp = Span::new(10, 20);
    let mut table = AstTable::default();
    let opt_str_ty = add_concrete_opt_enum(&mut table, "__Option___str", TypeId::STR);
    let opt_string_ty = add_concrete_opt_enum(&mut table, "__Option_String", TypeId::STRING);
    let opt_sym = table.symbols.intern("Option");
    let some_sym = table.symbols.intern("Some");
    let none_sym = table.symbols.intern("None");

    let o1_sym = table.symbols.intern("o");
    let fb1_sym = table.symbols.intern("fb");
    let fb1_var = table.pod.push_expr(ExprView::Var(fb1_sym), sp);
    add_test_fn(
        &mut table,
        "take_opt_str",
        vec![(o1_sym, opt_str_ty), (fb1_sym, TypeId::STR)],
        TypeId::STR,
        false,
        vec![(StmtView::Return(fb1_var), sp)],
    );

    let o2_sym = table.symbols.intern("o2");
    let fb2_sym = table.symbols.intern("fb2");
    let fb2_var = table.pod.push_expr(ExprView::Var(fb2_sym), sp);
    add_test_fn(
        &mut table,
        "take_opt_string",
        vec![(o2_sym, opt_string_ty), (fb2_sym, TypeId::STRING)],
        TypeId::STRING,
        false,
        vec![(StmtView::Return(fb2_var), sp)],
    );

    let vs_sym = table.symbols.intern("vs");
    let p_str_sym = table.symbols.intern("p_str");
    let vown_sym = table.symbols.intern("vown");
    let p_string_sym = table.symbols.intern("p_string");
    let adt_sym = table.symbols.intern("__adt_v_0");

    let vs_new = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 },
        sp,
    );
    let vs_var = table.pod.push_expr(ExprView::Var(vs_sym), sp);
    let (pls1, pac1) = table.pod.push_expr_list(&[vs_var]);
    let pop1 = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("Vec::pop"), list_start: pls1, arg_count: pac1 },
        sp,
    );
    let p_str_var1 = table.pod.push_expr(ExprView::Var(p_str_sym), sp);
    let p_str_var2 = table.pod.push_expr(ExprView::Var(p_str_sym), sp);
    let lit_fb = table.pod.push_expr(ExprView::StrLit(table.symbols.intern("miss")), sp);
    let (cls1, cac1) = table.pod.push_expr_list(&[p_str_var1, lit_fb]);
    let call_str_1 = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("take_opt_str"), list_start: cls1, arg_count: cac1 },
        sp,
    );
    let (cls2, cac2) = table.pod.push_expr_list(&[p_str_var2, lit_fb]);
    let call_str_2 = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("take_opt_str"), list_start: cls2, arg_count: cac2 },
        sp,
    );

    let vown_new = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 },
        sp,
    );
    let vown_var = table.pod.push_expr(ExprView::Var(vown_sym), sp);
    let (pls2, pac2) = table.pod.push_expr_list(&[vown_var]);
    let pop2 = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("Vec::pop"), list_start: pls2, arg_count: pac2 },
        sp,
    );
    let p_string_var = table.pod.push_expr(ExprView::Var(p_string_sym), sp);
    let bt = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let bf = table.pod.push_expr(ExprView::BoolLit(false), sp);
    let mut binds = [SymbolId::NONE; 8];
    binds[0] = adt_sym;
    let probe_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: binds,
            binding_count: 1,
            body: bt,
            span: sp,
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: bf,
            span: sp,
        },
    ];
    let (as1, al1) = table.pod.push_match_arms(&probe_arms);
    let is_some_e = table.pod.push_expr(
        ExprView::Match { scrutinee: p_string_var, arm_start: as1, arm_count: al1 },
        sp,
    );
    let str_from_call = {
        let (fl, fc) = table.pod.push_expr_list(&[lit_fb]);
        table.pod.push_expr(
            ExprView::Call { callee: table.symbols.intern("String::from"), list_start: fl, arg_count: fc },
            sp,
        )
    };
    let (cls3, cac3) = table.pod.push_expr_list(&[p_string_var, str_from_call]);
    let call_string = table.pod.push_expr(
        ExprView::Call { callee: table.symbols.intern("take_opt_string"), list_start: cls3, arg_count: cac3 },
        sp,
    );

    add_test_fn(
        &mut table,
        "main",
        Vec::new(),
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STR), init: vs_new }, sp),
            (StmtView::Let { name: p_str_sym, mutable: false, ty: TypeId::UNKNOWN, init: pop1 }, sp),
            (StmtView::Expr(call_str_1), sp),
            (StmtView::Expr(call_str_2), sp),
            (StmtView::Let { name: vown_sym, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vown_new }, sp),
            (StmtView::Let { name: p_string_sym, mutable: false, ty: TypeId::UNKNOWN, init: pop2 }, sp),
            (StmtView::Expr(is_some_e), sp),
            (StmtView::Expr(call_string), sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&table);
    assert!(
        rep.diagnostics.is_empty(),
        "Tag probe .is_some() before moving Option<String> and Copy reuse of Option<&str> must pass Sema: {:?}",
        rep.diagnostics
    );

    // Calling take_opt_string a second time on moved Option<String> must emit E0382.
    let mut err_table = table;
    let p_str_var3 = err_table.pod.push_expr(ExprView::Var(p_string_sym), sp);
    let str_from2 = {
        let (fl, fc) = err_table.pod.push_expr_list(&[lit_fb]);
        err_table.pod.push_expr(
            ExprView::Call { callee: err_table.symbols.intern("String::from"), list_start: fl, arg_count: fc },
            sp,
        )
    };
    let (cls4, cac4) = err_table.pod.push_expr_list(&[p_str_var3, str_from2]);
    let call_string_2 = err_table.pod.push_expr(
        ExprView::Call { callee: err_table.symbols.intern("take_opt_string"), list_start: cls4, arg_count: cac4 },
        sp,
    );
    let main_fn = err_table.functions.last_mut().unwrap();
    let mut stmts: Vec<_> = (0..main_fn.stmt_len)
        .filter_map(|i| err_table.pod.stmt_node(StmtId(main_fn.stmt_start + i)))
        .collect();
    stmts.push((StmtView::Expr(call_string_2), sp));
    let (ns, nl) = err_table.pod.push_stmts(&stmts);
    err_table.functions.last_mut().unwrap().stmt_start = ns;
    err_table.functions.last_mut().unwrap().stmt_len = nl;

    let err_rep = SemaAnalyzer::analyze(&err_table);
    assert!(
        err_rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Reusing moved Option<String> from Vec<String>::pop() must emit E0382: {:?}",
        err_rep.diagnostics
    );
}

#[test]
fn test_r12_non_enum_scrutinee_match_emits_e0308_and_allows_valid_int_and_enum_matches() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm, StructDef, StructFieldDef};

    let sp = Span::new(1, 20);
    let make_opt_res_table = || {
        let mut t = AstTable::default();
        let opt_s = t.symbols.intern("Option");
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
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
                    payload_types: vec![TypeId::I32],
                    span: sp,
                },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp,
        });
        let res_s = t.symbols.intern("Result");
        let err_s = t.symbols.intern("Err");
        let ok_s = t.symbols.intern("Ok");
        t.enums.push(EnumDef {
            name: res_s,
            name_span: sp,
            variants: vec![
                EnumVariantDef {
                    name: err_s,
                    name_span: sp,
                    discriminant: 0,
                    payload_types: vec![TypeId::I32],
                    span: sp,
                },
                EnumVariantDef {
                    name: ok_s,
                    name_span: sp,
                    discriminant: 1,
                    payload_types: vec![TypeId::I32],
                    span: sp,
                },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp,
        });
        t
    };

    // 1. &str matched against Some(v) / None must emit E0308.
    {
        let mut t = make_opt_res_table();
        let y_s = t.symbols.intern("y");
        let v_s = t.symbols.intern("v");
        let opt_s = t.symbols.intern("Option");
        let some_s = t.symbols.intern("Some");
        let none_s = t.symbols.intern("None");
        let hi = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hi")), sp);
        let n_lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("n")), sp);
        let y_var = t.pod.push_expr(ExprView::Var(y_s), sp);
        let v_var = t.pod.push_expr(ExprView::Var(v_s), sp);
        let mut b1 = [SymbolId::NONE; 8];
        b1[0] = v_s;
        let arms = [
            MatchArm {
                enum_name: opt_s,
                variant_name: some_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: v_var,
                span: sp,
            },
            MatchArm {
                enum_name: opt_s,
                variant_name: none_s,
                is_wildcard: false,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: n_lit,
                span: sp,
            },
        ];
        let (as1, al1) = t.pod.push_match_arms(&arms);
        let me = t.pod.push_expr(
            ExprView::Match { scrutinee: y_var, arm_start: as1, arm_count: al1 },
            sp,
        );
        add_test_fn(
            &mut t,
            "main",
            Vec::new(),
            TypeId::UNIT,
            false,
            vec![
                (StmtView::Let { name: y_s, mutable: false, ty: TypeId::STR, init: hi }, sp),
                (StmtView::Expr(me), sp),
            ],
        );
        let rep = SemaAnalyzer::analyze(&t);
        assert!(
            rep.diagnostics.iter().any(|d| d.code == "E0308"),
            "Expected E0308 for &str matched with Option arms: {:?}",
            rep.diagnostics
        );
    }

    // 2. i32 matched against Ok/Err and Struct matched with if-let Some/_ must emit E0308.
    {
        let mut t = make_opt_res_table();
        let pair_s = t.symbols.intern("Pair");
        let a_s = t.symbols.intern("a");
        t.structs.push(StructDef {
            name: pair_s,
            name_span: sp,
            fields: vec![StructFieldDef { name: a_s, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp }],
            size_bytes: 4,
            align_bytes: 4,
            is_copy: true,
            total_slots: 1,
            span: sp,
        });
        let p_ty = TypeId::struct_type(0);
        let x_s = t.symbols.intern("x");
        let p_s = t.symbols.intern("p");
        let v_s = t.symbols.intern("v");
        let res_s = t.symbols.intern("Result");
        let ok_s = t.symbols.intern("Ok");
        let err_s = t.symbols.intern("Err");
        let opt_s = t.symbols.intern("Option");
        let some_s = t.symbols.intern("Some");
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp);
        let x_var = t.pod.push_expr(ExprView::Var(x_s), sp);
        let v_var = t.pod.push_expr(ExprView::Var(v_s), sp);
        let (fl, fc) = t.pod.push_expr_list(&[c1]);
        let p_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: pair_s, list_start: fl, list_len: fc },
            sp,
        );
        let p_var = t.pod.push_expr(ExprView::Var(p_s), sp);
        let mut b1 = [SymbolId::NONE; 8];
        b1[0] = v_s;
        let res_arms = [
            MatchArm {
                enum_name: res_s,
                variant_name: ok_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: v_var,
                span: sp,
            },
            MatchArm {
                enum_name: res_s,
                variant_name: err_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: c1,
                span: sp,
            },
        ];
        let (as1, al1) = t.pod.push_match_arms(&res_arms);
        let m1 = t.pod.push_expr(
            ExprView::Match { scrutinee: x_var, arm_start: as1, arm_count: al1 },
            sp,
        );
        let iflet_arms = [
            MatchArm {
                enum_name: opt_s,
                variant_name: some_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: v_var,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c1,
                span: sp,
            },
        ];
        let (as2, al2) = t.pod.push_match_arms(&iflet_arms);
        let m2 = t.pod.push_expr(
            ExprView::Match { scrutinee: p_var, arm_start: as2, arm_count: al2 },
            sp,
        );
        add_test_fn(
            &mut t,
            "main",
            Vec::new(),
            TypeId::UNIT,
            false,
            vec![
                (StmtView::Let { name: x_s, mutable: false, ty: TypeId::I32, init: c1 }, sp),
                (StmtView::Expr(m1), sp),
                (StmtView::Let { name: p_s, mutable: false, ty: p_ty, init: p_init }, sp),
                (StmtView::Expr(m2), sp),
            ],
        );
        let rep = SemaAnalyzer::analyze(&t);
        let e308_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0308").count();
        assert_eq!(e308_cnt, 2, "Expected 2 E0308 diagnostics: {:?}", rep.diagnostics);
    }

    // 3. Cross-enum mismatch (Result scrutinee matched against Option::Some) must emit E0308.
    {
        let mut t = make_opt_res_table();
        let r_s = t.symbols.intern("r");
        let v_s = t.symbols.intern("v");
        let res_s = t.symbols.intern("Result");
        let ok_s = t.symbols.intern("Ok");
        let opt_s = t.symbols.intern("Option");
        let some_s = t.symbols.intern("Some");
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp);
        let (pl, pc) = t.pod.push_expr_list(&[c1]);
        let r_init = t.pod.push_expr(
            ExprView::EnumInit { enum_name: res_s, variant: ok_s, list_start: pl, payload_len: pc as u8 },
            sp,
        );
        let r_var = t.pod.push_expr(ExprView::Var(r_s), sp);
        let v_var = t.pod.push_expr(ExprView::Var(v_s), sp);
        let mut b1 = [SymbolId::NONE; 8];
        b1[0] = v_s;
        let arms = [
            MatchArm {
                enum_name: opt_s,
                variant_name: some_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: v_var,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c1,
                span: sp,
            },
        ];
        let (as1, al1) = t.pod.push_match_arms(&arms);
        let me = t.pod.push_expr(
            ExprView::Match { scrutinee: r_var, arm_start: as1, arm_count: al1 },
            sp,
        );
        add_test_fn(
            &mut t,
            "main",
            Vec::new(),
            TypeId::UNIT,
            false,
            vec![
                (StmtView::Let { name: r_s, mutable: false, ty: TypeId::enum_type(1), init: r_init }, sp),
                (StmtView::Expr(me), sp),
            ],
        );
        let rep = SemaAnalyzer::analyze(&t);
        assert!(
            rep.diagnostics.iter().any(|d| d.code == "E0308"),
            "Expected E0308 for Result matched with Option arms: {:?}",
            rep.diagnostics
        );
    }

    // 4. Valid scalar integer match (0, -1, _) and valid Option match must emit 0 diagnostics.
    {
        let mut t = make_opt_res_table();
        let x_s = t.symbols.intern("x");
        let o_s = t.symbols.intern("o");
        let v_s = t.symbols.intern("v");
        let opt_s = t.symbols.intern("Option");
        let some_s = t.symbols.intern("Some");
        let none_s = t.symbols.intern("None");
        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp);
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp);
        let x_var = t.pod.push_expr(ExprView::Var(x_s), sp);
        let o_var = t.pod.push_expr(ExprView::Var(o_s), sp);
        let v_var = t.pod.push_expr(ExprView::Var(v_s), sp);
        let s_zero = t.symbols.intern("0");
        let s_neg1 = t.symbols.intern("-1");
        let int_arms = [
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: s_zero,
                is_wildcard: false,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c0,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: s_neg1,
                is_wildcard: false,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c1,
                span: sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c1,
                span: sp,
            },
        ];
        let (ia_s, ia_l) = t.pod.push_match_arms(&int_arms);
        let m_int = t.pod.push_expr(
            ExprView::Match { scrutinee: x_var, arm_start: ia_s, arm_count: ia_l },
            sp,
        );
        let (pl, pc) = t.pod.push_expr_list(&[c1]);
        let o_init = t.pod.push_expr(
            ExprView::EnumInit { enum_name: opt_s, variant: some_s, list_start: pl, payload_len: pc as u8 },
            sp,
        );
        let mut b1 = [SymbolId::NONE; 8];
        b1[0] = v_s;
        let opt_arms = [
            MatchArm {
                enum_name: opt_s,
                variant_name: some_s,
                is_wildcard: false,
                bindings: b1,
                binding_count: 1,
                body: v_var,
                span: sp,
            },
            MatchArm {
                enum_name: opt_s,
                variant_name: none_s,
                is_wildcard: false,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c0,
                span: sp,
            },
        ];
        let (oa_s, oa_l) = t.pod.push_match_arms(&opt_arms);
        let m_opt = t.pod.push_expr(
            ExprView::Match { scrutinee: o_var, arm_start: oa_s, arm_count: oa_l },
            sp,
        );
        add_test_fn(
            &mut t,
            "main",
            Vec::new(),
            TypeId::UNIT,
            false,
            vec![
                (StmtView::Let { name: x_s, mutable: false, ty: TypeId::I32, init: c1 }, sp),
                (StmtView::Expr(m_int), sp),
                (StmtView::Let { name: o_s, mutable: false, ty: TypeId::enum_type(0), init: o_init }, sp),
                (StmtView::Expr(m_opt), sp),
            ],
        );
        let rep = SemaAnalyzer::analyze(&t);
        assert!(
            rep.diagnostics.is_empty(),
            "Valid int and Option match must produce 0 errors: {:?}",
            rep.diagnostics
        );
    }
}
