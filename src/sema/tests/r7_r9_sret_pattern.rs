use super::{
    add_fn_borrows as add_fn, bind2, push_call, AstTable, BorrowKind, EnumDef, EnumVariantDef,
    ExprId, ExprView, FunctionDef, MatchArm, SemaAnalyzer, SemaReport, Span, StmtView, SymbolId,
    TypeId,
};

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
            .push_match_arms_with_muts_and_refs(&opt_arms, &[mut_mask_single, 0], &[]);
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
            .push_match_arms_with_muts_and_refs(&pair_arms, &[mut_mask_pair, 0], &[]);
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

