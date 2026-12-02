use super::*;

#[test]
fn test_r10_r9b_mir_skip_generic_and_preserve_entry_index() {
    let mut t = AstTable::default();
    let x_sym = t.symbols.intern("x");
    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp());
    push_fn(
        &mut t,
        "id_gen",
        vec![(x_sym, TypeId::I32)],
        vec![None],
        TypeId::I32,
        true,
        None,
        None,
        &[(StmtView::Return(x_var), sp())],
    );
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[(StmtView::Return(c42), sp())],
    );

    let m = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(m.functions.len(), 1);
    assert_eq!(m.entry_index, 0);
    assert_eq!(m.functions[0].symbol_name, "main");
    let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("mir vm run");
    assert_eq!(ret, 42);
    assert_eq!(audit.live_allocs, 0);

    let mono = MirLowerer::lower_function(&t, &t.functions[0], TypeId::I64, OptLevel::O2);
    assert_eq!(mono.symbol_name, "id_gen$mono_i64");
}

#[test]
fn test_r10_r9a_hashmap_get_if_let_move_reassign_zero_leak() {
    let mut t = AstTable::default();
    let (opt_ty, _) = register_placeholder_option_and_result(&mut t);
    let opt_sym = t.symbols.intern("Option");
    let some_sym = t.symbols.intern("Some");
    let none_sym = t.symbols.intern("None");

    let s_sym = t.symbols.intern("s");
    let hm_sym = t.symbols.intern("hm");
    let g_sym = t.symbols.intern("g");
    let g2_sym = t.symbols.intern("g2");
    let v_sym = t.symbols.intern("v");

    let s_init = str_from(&mut t, "0123456789");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let hm_ty = TypeId::map_of(TypeId::STR, TypeId::STR);
    let hm_new = call(&mut t, "HashMap::new", &[]);
    let hm_var = t.pod.push_expr(ExprView::Var(hm_sym), sp());

    let k1 = str_lit(&mut t, "k1");
    let k2 = str_lit(&mut t, "k2");
    let sub1 = subslice(&mut t, s_var, 1, 5);
    let sub2 = subslice(&mut t, s_var, 5, 9);
    let ins1 = call(&mut t, "HashMap::insert", &[hm_var, k1, sub1]);
    let ins2 = call(&mut t, "HashMap::insert", &[hm_var, k2, sub2]);

    let get1 = call(&mut t, "HashMap::get", &[hm_var, k1]);
    let get2 = call(&mut t, "HashMap::get", &[hm_var, k2]);
    let g_var = t.pod.push_expr(ExprView::Var(g_sym), sp());
    let g2_var = t.pod.push_expr(ExprView::Var(g2_sym), sp());
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());

    let (ps, pl) = t.pod.push_stmts(&[(StmtView::Print { value: v_var, newline: true }, sp())]);
    let print_v_blk = t.pod.push_expr(
        ExprView::Block {
            stmt_start: ps,
            stmt_len: pl as u16,
            tail: ExprId::NONE,
        },
        sp(),
    );
    let unit_e = t.pod.push_expr(ExprView::IntLit(0), sp());
    let arms_a = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: print_v_blk,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: unit_e,
            span: sp(),
        },
    ];
    let (as1, al1) = t.pod.push_match_arms(&arms_a);
    let match_g = t.pod.push_expr(
        ExprView::Match {
            scrutinee: g_var,
            arm_start: as1,
            arm_count: al1,
        },
        sp(),
    );
    let match_g2 = t.pod.push_expr(
        ExprView::Match {
            scrutinee: g2_var,
            arm_start: as1,
            arm_count: al1,
        },
        sp(),
    );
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
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: hm_sym, mutable: true, ty: hm_ty, init: hm_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Let { name: g_sym, mutable: true, ty: opt_ty, init: get1 }, sp()),
            (StmtView::Expr(match_g), sp()),
            (StmtView::Let { name: g2_sym, mutable: false, ty: opt_ty, init: g_var }, sp()),
            (StmtView::Expr(match_g2), sp()),
            (StmtView::Assign { target: g_sym, value: get2 }, sp()),
            (StmtView::Expr(match_g), sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "1234\n1234\n5678\n");
}

#[test]
fn test_r10_r9c_placeholder_option_pop_is_some_while_let_zero_leak() {
    let mut t = AstTable::default();
    let (opt_ty, _) = register_placeholder_option_and_result(&mut t);
    let opt_sym = t.symbols.intern("Option");
    let some_sym = t.symbols.intern("Some");
    let none_sym = t.symbols.intern("None");

    let s_sym = t.symbols.intern("s");
    let vs_sym = t.symbols.intern("vs");
    let p_sym = t.symbols.intern("p");
    let probe_sym = t.symbols.intern("probe");
    let v_sym = t.symbols.intern("v");
    let cont_sym = t.symbols.intern("cont");
    let cnt_sym = t.symbols.intern("cnt");

    let s_init = str_from(&mut t, "abcdef");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let vs_new = call(&mut t, "Vec::new", &[]);
    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let sub1 = subslice(&mut t, s_var, 0, 2);
    let sub2 = subslice(&mut t, s_var, 2, 4);
    let sub3 = subslice(&mut t, s_var, 4, 6);
    let push1 = call(&mut t, "Vec::push", &[vs_var, sub1]);
    let push2 = call(&mut t, "Vec::push", &[vs_var, sub2]);
    let push3 = call(&mut t, "Vec::push", &[vs_var, sub3]);

    let pop_e = call(&mut t, "Vec::pop", &[vs_var]);
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let b_false = t.pod.push_expr(ExprView::BoolLit(false), sp());
    let probe_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: b_true,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: b_false,
            span: sp(),
        },
    ];
    let (pas, pal) = t.pod.push_match_arms(&probe_arms);
    let is_some_p = t.pod.push_expr(
        ExprView::Match {
            scrutinee: p_var,
            arm_start: pas,
            arm_count: pal,
        },
        sp(),
    );

    let (ps, pl) = t.pod.push_stmts(&[(StmtView::Print { value: v_var, newline: true }, sp())]);
    let print_v_blk = t.pod.push_expr(
        ExprView::Block {
            stmt_start: ps,
            stmt_len: pl as u16,
            tail: ExprId::NONE,
        },
        sp(),
    );
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let match_p_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: print_v_blk,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
    ];
    let (mpas, mpal) = t.pod.push_match_arms(&match_p_arms);
    let match_p = t.pod.push_expr(
        ExprView::Match {
            scrutinee: p_var,
            arm_start: mpas,
            arm_count: mpal,
        },
        sp(),
    );

    let cnt_var = t.pod.push_expr(ExprView::Var(cnt_sym), sp());
    let cnt_inc = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: cnt_var,
            rhs: c1,
        },
        sp(),
    );
    let (wbs, wbl) = t.pod.push_stmts(&[
        (StmtView::Print { value: v_var, newline: true }, sp()),
        (StmtView::Assign { target: cnt_sym, value: cnt_inc }, sp()),
    ]);
    let w_body_blk = t.pod.push_expr(
        ExprView::Block {
            stmt_start: wbs,
            stmt_len: wbl as u16,
            tail: c1,
        },
        sp(),
    );
    let w_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: w_body_blk,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
    ];
    let (was, wal) = t.pod.push_match_arms(&w_arms);
    let w_match = t.pod.push_expr(
        ExprView::Match {
            scrutinee: pop_e,
            arm_start: was,
            arm_count: wal,
        },
        sp(),
    );
    let cont_var = t.pod.push_expr(ExprView::Var(cont_sym), sp());
    let cont_zero = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: cont_var,
            rhs: c0,
        },
        sp(),
    );
    let (bs_then, bl_then) = t.pod.push_stmts(&[(StmtView::Break, sp())]);
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::Let { name: cont_sym, mutable: false, ty: TypeId::I32, init: w_match }, sp()),
        (StmtView::IfStmt { cond: cont_zero, then_start: bs_then, then_len: bl_then as u16, else_len: 0 }, sp()),
    ]);
    let true_e = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let probe_var = t.pod.push_expr(ExprView::Var(probe_sym), sp());
    let final_ret = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: cnt_var,
            rhs: probe_var,
        },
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
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STR), init: vs_new }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Expr(push3), sp()),
            (StmtView::Let { name: p_sym, mutable: false, ty: opt_ty, init: pop_e }, sp()),
            (StmtView::Let { name: probe_sym, mutable: false, ty: TypeId::I32, init: is_some_p }, sp()),
            (StmtView::Expr(match_p), sp()),
            (StmtView::Let { name: cnt_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: true_e, body_start: ws, body_len: wl }, sp()),
            (StmtView::Return(final_ret), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 3, "ef\ncd\nab\n");
}

#[test]
fn test_r10_r9c_result_try_and_tuple_option_result_zero_leak() {
    let mut t = AstTable::default();
    let opt_sym = t.symbols.intern("__Option_Str");
    let none_sym = t.symbols.intern("None");
    let some_sym = t.symbols.intern("Some");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: none_sym, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
            EnumVariantDef { name: some_sym, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STR], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let opt_str_ty = TypeId::enum_type(opt_idx as u32);

    let res_sym = t.symbols.intern("__Result_Str_i32");
    let err_sym = t.symbols.intern("Err");
    let ok_sym = t.symbols.intern("Ok");
    let res_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: res_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: err_sym, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::I32], span: sp() },
            EnumVariantDef { name: ok_sym, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STR], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let res_str_ty = TypeId::enum_type(res_idx as u32);

    let tup_sym = t.symbols.intern("__Tuple2_OptStr_ResStr");
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let tup_idx = t.structs.len();
    t.structs.push(StructDef {
        name: tup_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: opt_str_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: res_str_ty, offset_bytes: 20, slot_index: 5, span: sp() },
        ],
        size_bytes: 40,
        align_bytes: 4,
        total_slots: 10,
        is_copy: true,
        span: sp(),
    });
    let tup_ty = TypeId::struct_type(tup_idx as u32);

    // fn make_res(flag: i32, s: &str) -> Result<&str, i32>
    let flag_p = t.symbols.intern("flag");
    let s_p = t.symbols.intern("s_p");
    let flag_v = t.pod.push_expr(ExprView::Var(flag_p), sp());
    let sp_v = t.pod.push_expr(ExprView::Var(s_p), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
    let sub_ok = t.pod.push_expr(ExprView::SubSlice { base: sp_v, start: c1, end: c4 }, sp());
    let (ok_l, ok_ll) = t.pod.push_expr_list(&[sub_ok]);
    let ok_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_sym, variant: ok_sym, list_start: ok_l, payload_len: ok_ll as u8 },
        sp(),
    );
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let (err_l, err_ll) = t.pod.push_expr_list(&[c99]);
    let err_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_sym, variant: err_sym, list_start: err_l, payload_len: err_ll as u8 },
        sp(),
    );
    let mk_if = t.pod.push_expr(
        ExprView::If { cond: flag_v, then_expr: ok_init, else_expr: err_init, has_else: true },
        sp(),
    );
    push_fn(
        &mut t,
        "make_res",
        vec![(flag_p, TypeId::I32), (s_p, TypeId::STR)],
        vec![None, Some(BorrowKind::Shared)],
        res_str_ty,
        false,
        None,
        None,
        &[(StmtView::Return(mk_if), sp())],
    );

    // fn forward_try(flag: i32, s: &str) -> Result<&str, i32> { let x = make_res(flag, s)?; Ok(x) }
    let x_sym = t.symbols.intern("x");
    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let mk_call = call(&mut t, "make_res", &[flag_v, sp_v]);
    let try_e = t.pod.push_expr(ExprView::Try(mk_call), sp());
    let (okx_l, okx_ll) = t.pod.push_expr_list(&[x_var]);
    let okx_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: res_sym, variant: ok_sym, list_start: okx_l, payload_len: okx_ll as u8 },
        sp(),
    );
    push_fn(
        &mut t,
        "forward_try",
        vec![(flag_p, TypeId::I32), (s_p, TypeId::STR)],
        vec![None, Some(BorrowKind::Shared)],
        res_str_ty,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::STR, init: try_e }, sp()),
            (StmtView::Return(okx_init), sp()),
        ],
    );

    // main: forward_try + tuple (Option<&str>, Result<&str, i32>) match pair.0 & pair.1
    let ms_sym = t.symbols.intern("ms");
    let ms_init = str_from(&mut t, "012345");
    let ms_var = t.pod.push_expr(ExprView::Var(ms_sym), sp());
    let fwd_call = call(&mut t, "forward_try", &[c1, ms_var]);
    let fwd_sym = t.symbols.intern("fwd");
    let fwd_var = t.pod.push_expr(ExprView::Var(fwd_sym), sp());
    let v_sym = t.symbols.intern("v");
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let fallback_lit = str_lit(&mut t, "none");

    let sub_opt = t.pod.push_expr(
        ExprView::SubSlice { base: ms_var, start: c0, end: c3 },
        sp(),
    );
    let (some_l, some_ll) = t.pod.push_expr_list(&[sub_opt]);
    let some_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_sym, variant: some_sym, list_start: some_l, payload_len: some_ll as u8 },
        sp(),
    );
    let ok_call = call(&mut t, "make_res", &[c1, ms_var]);
    let (pl, pll) = t.pod.push_expr_list(&[some_init, ok_call]);
    let pair_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: tup_sym, list_start: pl, list_len: pll },
        sp(),
    );
    let pair_sym = t.symbols.intern("pair");
    let pair_var = t.pod.push_expr(ExprView::Var(pair_sym), sp());
    let pair_0 = t.pod.push_expr(ExprView::FieldAccess { base: pair_var, field: f0 }, sp());
    let pair_1 = t.pod.push_expr(ExprView::FieldAccess { base: pair_var, field: f1 }, sp());

    let res_arms = [
        MatchArm {
            enum_name: res_sym,
            variant_name: ok_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: v_var,
            span: sp(),
        },
        MatchArm {
            enum_name: res_sym,
            variant_name: err_sym,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: fallback_lit,
            span: sp(),
        },
    ];
    let (ras, ral) = t.pod.push_match_arms(&res_arms);
    let match_fwd = t.pod.push_expr(ExprView::Match { scrutinee: fwd_var, arm_start: ras, arm_count: ral }, sp());
    let match_p1 = t.pod.push_expr(ExprView::Match { scrutinee: pair_1, arm_start: ras, arm_count: ral }, sp());

    let opt_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: v_var,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_sym,
            variant_name: none_sym,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: fallback_lit,
            span: sp(),
        },
    ];
    let (oas, oal) = t.pod.push_match_arms(&opt_arms);
    let match_p0 = t.pod.push_expr(ExprView::Match { scrutinee: pair_0, arm_start: oas, arm_count: oal }, sp());

    let pa_sym = t.symbols.intern("pa");
    let pb_sym = t.symbols.intern("pb");
    let pc_sym = t.symbols.intern("pc");
    let pa_var = t.pod.push_expr(ExprView::Var(pa_sym), sp());
    let pb_var = t.pod.push_expr(ExprView::Var(pb_sym), sp());
    let pc_var = t.pod.push_expr(ExprView::Var(pc_sym), sp());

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
            (StmtView::Let { name: ms_sym, mutable: false, ty: TypeId::STRING, init: ms_init }, sp()),
            (StmtView::Let { name: fwd_sym, mutable: false, ty: res_str_ty, init: fwd_call }, sp()),
            (StmtView::Let { name: pc_sym, mutable: false, ty: TypeId::STR, init: match_fwd }, sp()),
            (StmtView::Let { name: pair_sym, mutable: false, ty: tup_ty, init: pair_init }, sp()),
            (StmtView::Let { name: pa_sym, mutable: false, ty: TypeId::STR, init: match_p0 }, sp()),
            (StmtView::Let { name: pb_sym, mutable: false, ty: TypeId::STR, init: match_p1 }, sp()),
            (StmtView::Print { value: pc_var, newline: true }, sp()),
            (StmtView::Print { value: pa_var, newline: true }, sp()),
            (StmtView::Print { value: pb_var, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "123\n012\n123\n");
}

#[test]
fn test_r10_r9d_rodata_gt_64kb_eliminates_load_byte_slice_and_keeps_small_compact() {
    // 1) Small pure-literal function keeps LoadByteSlice without VecOp::Free
    let mut small = AstTable::default();
    let s_sym = small.symbols.intern("s");
    let s_init = str_lit(&mut small, "compact_literal");
    let s_var = small.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_len = small.pod.push_expr(ExprView::SliceLen(s_var), sp());
    push_fn(
        &mut small,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STR, init: s_init }, sp()),
            (StmtView::Return(s_len), sp()),
        ],
    );
    let m_small = MirLowerer::lower_module(&small, OptLevel::O2);
    assert!(m_small.functions[0]
        .insts
        .iter()
        .any(|i| matches!(i, MirInst::LoadByteSlice { .. })));
    assert!(!m_small.functions[0]
        .insts
        .iter()
        .any(|i| matches!(i, MirInst::VecOp(MirVecOp::Free { .. }))));

    // 2) > 64KB static literal pool eliminates all LoadByteSlice instructions
    let mut large = AstTable::default();
    let mut stmts = Vec::new();
    let mut sum_expr = large.pod.push_expr(ExprView::IntLit(0), sp());
    for i in 0..90 {
        let vname = format!("s_{}", i);
        let vsym = large.symbols.intern(&vname);
        let payload = format!("BLK{:03}_{}", i, "x".repeat(790));
        let lit_e = str_lit(&mut large, &payload);
        stmts.push((
            StmtView::Let {
                name: vsym,
                mutable: false,
                ty: TypeId::STR,
                init: lit_e,
            },
            sp(),
        ));
        let vvar = large.pod.push_expr(ExprView::Var(vsym), sp());
        let len_e = large.pod.push_expr(ExprView::SliceLen(vvar), sp());
        sum_expr = large.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: sum_expr,
                rhs: len_e,
            },
            sp(),
        );
    }
    let dyn_sym = large.symbols.intern("dyn_s");
    let dyn_init = str_from(&mut large, "after_64kb_tail");
    let dyn_var = large.pod.push_expr(ExprView::Var(dyn_sym), sp());
    let dyn_len = large.pod.push_expr(ExprView::SliceLen(dyn_var), sp());
    let total_e = large.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: sum_expr,
            rhs: dyn_len,
        },
        sp(),
    );
    stmts.push((
        StmtView::Let {
            name: dyn_sym,
            mutable: false,
            ty: TypeId::STRING,
            init: dyn_init,
        },
        sp(),
    ));
    stmts.push((StmtView::Return(total_e), sp()));
    push_fn(
        &mut large,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        false,
        None,
        None,
        &stmts,
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let m_large = MirLowerer::lower_module(&large, opt);
        let lbs_count = m_large.functions[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MirInst::LoadByteSlice { .. }))
            .count();
        assert_eq!(lbs_count, 0, "opt={opt:?} must have 0 LoadByteSlice");
        let (ret, _, audit) = MirVm::execute_audited(&m_large, &[]).expect("mir vm run");
        assert_eq!(ret, 90 * 797 + 15);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }
}

