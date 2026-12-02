use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirInst, MirLowerer, MirVecOp, MirVm};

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

fn str_lit(table: &mut AstTable, lit: &str) -> ExprId {
    let sym = table.symbols.intern(lit);
    table.pod.push_expr(ExprView::StrLit(sym), sp())
}

fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let s = str_lit(table, lit);
    call(table, "String::from", &[s])
}

fn subslice(table: &mut AstTable, base: ExprId, start: i32, end: i32) -> ExprId {
    let s = table.pod.push_expr(ExprView::IntLit(start), sp());
    let e = table.pod.push_expr(ExprView::IntLit(end), sp());
    table.pod.push_expr(
        ExprView::SubSlice {
            base,
            start: s,
            end: e,
        },
        sp(),
    )
}

fn bind1(a: SymbolId) -> [SymbolId; 8] {
    [
        a,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    param_borrows: Vec<Option<BorrowKind>>,
    return_ty: TypeId,
    is_generic: bool,
    receiver_struct: Option<usize>,
    receiver_borrow: Option<BorrowKind>,
    stmts: &[(StmtView, Span)],
) {
    let (ms, ml) = t.pod.push_stmts(stmts);
    let fn_idx = t.functions.len();
    let sym = t.symbols.intern(name);
    t.functions.push(FunctionDef {
        name: sym,
        name_span: sp(),
        params,
        return_ty,
        is_generic,
        receiver_struct,
        receiver_borrow,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_idx, param_borrows);
}

fn assert_o0_o2_zero_leak(t: &AstTable, expected_ret: i32, expected_out: &str) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("mir vm run");
        assert_eq!(ret, expected_ret, "opt={opt:?}");
        assert_eq!(out, expected_out, "opt={opt:?}");
        assert_eq!(audit.live_allocs, 0, "opt={opt:?} live_allocs={:?}", audit);
        assert_eq!(audit.live_bytes, 0, "opt={opt:?} live_bytes={:?}", audit);
        assert_eq!(audit.double_frees, 0, "opt={opt:?} double_frees={:?}", audit);
        assert_eq!(
            audit.use_after_frees, 0,
            "opt={opt:?} use_after_frees={:?}",
            audit
        );
    }
}

fn register_placeholder_option_and_result(t: &mut AstTable) -> (TypeId, TypeId) {
    let opt_sym = t.symbols.intern("Option");
    let none_sym = t.symbols.intern("None");
    let some_sym = t.symbols.intern("Some");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: none_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: some_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp(),
    });

    let res_sym = t.symbols.intern("Result");
    let err_sym = t.symbols.intern("Err");
    let ok_sym = t.symbols.intern("Ok");
    let res_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: res_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: err_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
            EnumVariantDef {
                name: ok_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp(),
    });
    (
        TypeId::enum_type(opt_idx as u32),
        TypeId::enum_type(res_idx as u32),
    )
}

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

#[test]
fn test_r10_r9c_non_copy_drop_probe_while_let_and_hashmap_remove_zero_leak() {
    let mut t = AstTable::default();
    let (opt_ty, _) = register_placeholder_option_and_result(&mut t);
    let opt_sym = t.symbols.intern("Option");
    let some_sym = t.symbols.intern("Some");
    let none_sym = t.symbols.intern("None");

    let p_sym = t.symbols.intern("DropProbe");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: p_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_buf, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(sidx, true);
    let probe_ty = TypeId::struct_type(sidx as u32);

    let self_sym = t.symbols.intern("self");
    let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let sv_id = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_id }, sp());
    let d_pfx = str_lit(&mut t, "D:");
    push_fn(
        &mut t,
        "DropProbe::drop",
        vec![(self_sym, probe_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        false,
        Some(sidx),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: d_pfx, newline: false }, sp()),
            (StmtView::Print { value: sv_id, newline: true }, sp()),
        ],
    );

    let pid = t.symbols.intern("id");
    let v_sym = t.symbols.intern("v");
    let v_new = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let pid_var = t.pod.push_expr(ExprView::Var(pid), sp());
    let v_push = call(&mut t, "Vec::push", &[v_var, pid_var]);
    let (pl, pll) = t.pod.push_expr_list(&[pid_var, v_var]);
    let p_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: p_sym, list_start: pl, list_len: pll },
        sp(),
    );
    push_fn(
        &mut t,
        "make_probe",
        vec![(pid, TypeId::I32)],
        vec![None],
        probe_ty,
        false,
        None,
        None,
        &[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Return(p_init), sp()),
        ],
    );

    let vp_sym = t.symbols.intern("vp");
    let vp_var = t.pod.push_expr(ExprView::Var(vp_sym), sp());
    let vp_new = call(&mut t, "Vec::new", &[]);
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let mk1 = call(&mut t, "make_probe", &[c1]);
    let mk2 = call(&mut t, "make_probe", &[c2]);
    let push_p1 = call(&mut t, "Vec::push", &[vp_var, mk1]);
    let push_p2 = call(&mut t, "Vec::push", &[vp_var, mk2]);
    let pop_p = call(&mut t, "Vec::pop", &[vp_var]);

    let bind_p = t.symbols.intern("bp");
    let bp_var = t.pod.push_expr(ExprView::Var(bind_p), sp());
    let bp_id = t.pod.push_expr(ExprView::FieldAccess { base: bp_var, field: f_id }, sp());
    let sum_sym = t.symbols.intern("sum");
    let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
    let next_sum = t.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Add, lhs: sum_var, rhs: bp_id },
        sp(),
    );
    let (wbs, wbl) = t.pod.push_stmts(&[(StmtView::Assign { target: sum_sym, value: next_sum }, sp())]);
    let w_blk = t.pod.push_expr(
        ExprView::Block { stmt_start: wbs, stmt_len: wbl as u16, tail: c1 },
        sp(),
    );
    let w_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(bind_p),
            binding_count: 1,
            body: w_blk,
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
    let w_match = t.pod.push_expr(ExprView::Match { scrutinee: pop_p, arm_start: was, arm_count: wal }, sp());
    let cont_sym = t.symbols.intern("cont");
    let cont_var = t.pod.push_expr(ExprView::Var(cont_sym), sp());
    let cont_z = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: cont_var, rhs: c0 }, sp());
    let (bs, bl) = t.pod.push_stmts(&[(StmtView::Break, sp())]);
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::Let { name: cont_sym, mutable: false, ty: TypeId::I32, init: w_match }, sp()),
        (StmtView::IfStmt { cond: cont_z, then_start: bs, then_len: bl as u16, else_len: 0 }, sp()),
    ]);
    let true_e = t.pod.push_expr(ExprView::BoolLit(true), sp());

    // Also test HashMap<i32, &str>::remove + if let
    let hm_sym = t.symbols.intern("hm");
    let hm_new = call(&mut t, "HashMap::new", &[]);
    let hm_var = t.pod.push_expr(ExprView::Var(hm_sym), sp());
    let src_sym = t.symbols.intern("src");
    let src_init = str_from(&mut t, "hello_hm");
    let src_var = t.pod.push_expr(ExprView::Var(src_sym), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let sub_val = t.pod.push_expr(ExprView::SubSlice { base: src_var, start: c0, end: c5 }, sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let ins_hm = call(&mut t, "HashMap::insert", &[hm_var, c10, sub_val]);
    let rem_hm = call(&mut t, "HashMap::remove", &[hm_var, c10]);
    let rem_sym = t.symbols.intern("rem");
    let rem_var = t.pod.push_expr(ExprView::Var(rem_sym), sp());
    let hs_sym = t.symbols.intern("hs");
    let hs_var = t.pod.push_expr(ExprView::Var(hs_sym), sp());
    let (hs_ps, hs_pl) = t.pod.push_stmts(&[(StmtView::Print { value: hs_var, newline: true }, sp())]);
    let hs_blk = t.pod.push_expr(
        ExprView::Block { stmt_start: hs_ps, stmt_len: hs_pl as u16, tail: ExprId::NONE },
        sp(),
    );
    let rem_arms = [
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(hs_sym),
            binding_count: 1,
            body: hs_blk,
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
    let (ras, ral) = t.pod.push_match_arms(&rem_arms);
    let rem_match = t.pod.push_expr(ExprView::Match { scrutinee: rem_var, arm_start: ras, arm_count: ral }, sp());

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
            (StmtView::Let { name: vp_sym, mutable: true, ty: TypeId::vec_of(probe_ty), init: vp_new }, sp()),
            (StmtView::Expr(push_p1), sp()),
            (StmtView::Expr(push_p2), sp()),
            (StmtView::Let { name: sum_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: true_e, body_start: ws, body_len: wl }, sp()),
            (StmtView::Let { name: src_sym, mutable: false, ty: TypeId::STRING, init: src_init }, sp()),
            (StmtView::Let { name: hm_sym, mutable: true, ty: TypeId::map_of(TypeId::I32, TypeId::STR), init: hm_new }, sp()),
            (StmtView::Expr(ins_hm), sp()),
            (StmtView::Let { name: rem_sym, mutable: false, ty: opt_ty, init: rem_hm }, sp()),
            (StmtView::Expr(rem_match), sp()),
            (StmtView::Return(sum_var), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 3, "D:2\nD:1\nhello\n");
}

#[test]
fn test_r10_b402_typed_str_and_string_arrays_zero_leak() {
    let mut t = AstTable::default();
    let s_param = t.symbols.intern("s");
    let n_param = t.symbols.intern("n");
    let n_var = t.pod.push_expr(ExprView::Var(n_param), sp());
    let s_var_p = t.pod.push_expr(ExprView::Var(s_param), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let cond_gt = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Gt,
            lhs: n_var,
            rhs: c5,
        },
        sp(),
    );
    let sub15 = subslice(&mut t, s_var_p, 1, 5);
    let lit_small = str_lit(&mut t, "sm");
    let rec_if = t.pod.push_expr(
        ExprView::If {
            cond: cond_gt,
            then_expr: sub15,
            else_expr: lit_small,
            has_else: true,
        },
        sp(),
    );
    push_fn(
        &mut t,
        "rec_str",
        vec![(n_param, TypeId::I32), (s_param, TypeId::STRING)],
        vec![None, Some(BorrowKind::Shared)],
        TypeId::STR,
        false,
        None,
        None,
        &[(StmtView::Return(rec_if), sp())],
    );

    let pass_arr = t.symbols.intern("arr_p");
    let pass_idx = t.symbols.intern("idx");
    let pa_var = t.pod.push_expr(ExprView::Var(pass_arr), sp());
    let pidx_var = t.pod.push_expr(ExprView::Var(pass_idx), sp());
    let pa_read = t.pod.push_expr(
        ExprView::SliceIndex {
            base: pa_var,
            index: pidx_var,
        },
        sp(),
    );
    let arr_str2 = TypeId::array_of(TypeId::STR, 2);
    push_fn(
        &mut t,
        "pick_from_arr2",
        vec![(pass_arr, arr_str2), (pass_idx, TypeId::I32)],
        vec![None, None],
        TypeId::STR,
        false,
        None,
        None,
        &[(StmtView::Return(pa_read), sp())],
    );

    let s_sym = t.symbols.intern("s");
    let s_init = str_from(&mut t, "0123456");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let arr_sym = t.symbols.intern("arr");
    let arr_var = t.pod.push_expr(ExprView::Var(arr_sym), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());

    let e0 = str_lit(&mut t, "lit");
    let e1 = subslice(&mut t, s_var, 1, 4);
    let e2 = call(&mut t, "rec_str", &[c9, s_var]);
    let (als, alen) = t.pod.push_expr_list(&[e0, e1, e2]);
    let arr_init = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: als,
            list_len: alen,
        },
        sp(),
    );

    // Loop i = 0..3 printing arr[i]
    let i_sym = t.symbols.intern("i");
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let arr_elem = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: arr_sym,
            index: i_var,
        },
        sp(),
    );
    let next_i = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: i_var,
            rhs: c1,
        },
        sp(),
    );
    let spc = str_lit(&mut t, " ");
    let (bs, bl) = t.pod.push_stmts(&[
        (StmtView::Print { value: arr_elem, newline: false }, sp()),
        (StmtView::Print { value: spc, newline: false }, sp()),
        (StmtView::Assign { target: i_sym, value: next_i }, sp()),
    ]);
    let cond_lt3 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: i_var,
            rhs: c3,
        },
        sp(),
    );

    // Overwrite arr[0] and arr[1], then pass [&str; 2] by value to pick_from_arr2
    let new_e0 = call(&mut t, "rec_str", &[c7, s_var]);
    let new_e1 = str_lit(&mut t, "rep");
    let arr_idx0 = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: arr_sym,
            index: c0,
        },
        sp(),
    );
    let arr_idx1 = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: arr_sym,
            index: c1,
        },
        sp(),
    );

    let a2_sym = t.symbols.intern("a2");
    let a2_e0 = subslice(&mut t, s_var, 0, 2);
    let a2_e1 = str_lit(&mut t, "bb");
    let (a2ls, a2len) = t.pod.push_expr_list(&[a2_e0, a2_e1]);
    let a2_init = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: a2ls,
            list_len: a2len,
        },
        sp(),
    );
    let a2_var = t.pod.push_expr(ExprView::Var(a2_sym), sp());
    let picked = call(&mut t, "pick_from_arr2", &[a2_var, c0]);

    // Also verify [String; 2] RAII drop and [i32; 4] fast path
    let sa_sym = t.symbols.intern("sa");
    let sa_e0 = str_from(&mut t, "own0");
    let sa_e1 = str_from(&mut t, "own1");
    let (sals, salen) = t.pod.push_expr_list(&[sa_e0, sa_e1]);
    let sa_init = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: sals,
            list_len: salen,
        },
        sp(),
    );
    let sa_idx1 = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: sa_sym,
            index: c1,
        },
        sp(),
    );

    let ia_sym = t.symbols.intern("ia");
    let (ials, ialen) = t.pod.push_expr_list(&[c1, c2, c3, c5]);
    let ia_init = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: ials,
            list_len: ialen,
        },
        sp(),
    );
    let ia_idx2 = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: ia_sym,
            index: c2,
        },
        sp(),
    );
    let _ = arr_var;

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
            (StmtView::Let { name: arr_sym, mutable: true, ty: TypeId::array_of(TypeId::STR, 3), init: arr_init }, sp()),
            (StmtView::Let { name: i_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: cond_lt3, body_start: bs, body_len: bl }, sp()),
            (StmtView::IndexAssign { base: arr_sym, index: c0, value: new_e0 }, sp()),
            (StmtView::IndexAssign { base: arr_sym, index: c1, value: new_e1 }, sp()),
            (StmtView::Print { value: arr_idx0, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: arr_idx1, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Let { name: a2_sym, mutable: false, ty: arr_str2, init: a2_init }, sp()),
            (StmtView::Print { value: picked, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Let { name: sa_sym, mutable: false, ty: TypeId::array_of(TypeId::STRING, 2), init: sa_init }, sp()),
            (StmtView::Print { value: sa_idx1, newline: true }, sp()),
            (StmtView::Let { name: ia_sym, mutable: false, ty: TypeId::array_i32(4), init: ia_init }, sp()),
            (StmtView::Return(ia_idx2), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 3, "lit 123 1234 1234 rep 01 own1\n");
}

fn register_concrete_option(t: &mut AstTable, name: &str, payload_ty: TypeId) -> TypeId {
    let opt_sym = t.symbols.intern(name);
    let none_sym = t.symbols.intern("None");
    let some_sym = t.symbols.intern("Some");
    let pslots = if matches!(payload_ty, TypeId::STR | TypeId::BYTES | TypeId::STRING) {
        4
    } else {
        1
    };
    let idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: none_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: some_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![payload_ty],
                span: sp(),
            },
        ],
        max_payload_slots: pslots,
        total_slots: 1 + pslots,
        span: sp(),
    });
    TypeId::enum_type(idx as u32)
}

#[test]
fn test_r10_1_placeholder_and_concrete_option_pop_param_inline_and_noninline_zero_leak() {
    let mut t = AstTable::default();
    let (ph_opt_ty, _) = register_placeholder_option_and_result(&mut t);
    let opt_str_ty = register_concrete_option(&mut t, "__Option___str", TypeId::STR);
    let opt_string_ty = register_concrete_option(&mut t, "__Option_String", TypeId::STRING);

    let some_sym = t.symbols.intern("Some");
    let none_sym = t.symbols.intern("None");
    let o_sym = t.symbols.intern("o");
    let fb_sym = t.symbols.intern("fb");
    let v_sym = t.symbols.intern("v");
    let depth_sym = t.symbols.intern("depth");

    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let fb_var = t.pod.push_expr(ExprView::Var(fb_sym), sp());
    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let str_match_arms = [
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
    let (sma_s, sma_c) = t.pod.push_match_arms(&str_match_arms);
    let str_match = t.pod.push_expr(
        ExprView::Match { scrutinee: o_var, arm_start: sma_s, arm_count: sma_c },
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
        &[(StmtView::Return(str_match), sp())],
    );

    let string_match_arms = [
        MatchArm {
            enum_name: t.symbols.intern("__Option_String"),
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v_sym),
            binding_count: 1,
            body: v_var,
            span: sp(),
        },
        MatchArm {
            enum_name: t.symbols.intern("__Option_String"),
            variant_name: none_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: fb_var,
            span: sp(),
        },
    ];
    let (strma_s, strma_c) = t.pod.push_match_arms(&string_match_arms);
    let string_match = t.pod.push_expr(
        ExprView::Match { scrutinee: o_var, arm_start: strma_s, arm_count: strma_c },
        sp(),
    );
    push_fn(
        &mut t,
        "take_opt_string",
        vec![(o_sym, opt_string_ty), (fb_sym, TypeId::STRING)],
        vec![None, None],
        TypeId::STRING,
        false,
        None,
        None,
        &[(StmtView::Return(string_match), sp())],
    );

    // Depth-8 wrapper to force non-inline lowering path of take_opt_str and take_opt_string.
    let d_var = t.pod.push_expr(ExprView::Var(depth_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let d_le_0 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: d_var, rhs: c0 }, sp());
    let d_sub_1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_var, rhs: c1 }, sp());
    let base_call = call(&mut t, "take_opt_str", &[o_var, fb_var]);
    let rec_call = call(&mut t, "deep_take_str", &[d_sub_1, o_var, fb_var]);
    let (ts1, tl1) = t.pod.push_stmts(&[(StmtView::Return(base_call), sp())]);
    let (es1, el1) = t.pod.push_stmts(&[(StmtView::Return(rec_call), sp())]);
    let _ = el1;
    // Push then/else adjacently in PodPool:
    let base_call2 = call(&mut t, "take_opt_str", &[o_var, fb_var]);
    let rec_call2 = call(&mut t, "deep_take_str", &[d_sub_1, o_var, fb_var]);
    let (branch_s, _) = t.pod.push_stmts(&[
        (StmtView::Return(base_call2), sp()),
        (StmtView::Return(rec_call2), sp()),
    ]);
    let _ = (ts1, tl1, es1);
    push_fn(
        &mut t,
        "deep_take_str",
        vec![(depth_sym, TypeId::I32), (o_sym, opt_str_ty), (fb_sym, TypeId::STR)],
        vec![None, None, Some(BorrowKind::Shared)],
        TypeId::STR,
        false,
        None,
        None,
        &[(
            StmtView::IfStmt {
                cond: d_le_0,
                then_start: branch_s,
                then_len: 1,
                else_len: 1,
            },
            sp(),
        )],
    );

    let s_sym = t.symbols.intern("s");
    let vs_sym = t.symbols.intern("vs");
    let p1_sym = t.symbols.intern("p1");
    let r1_sym = t.symbols.intern("r1");
    let r1b_sym = t.symbols.intern("r1b");
    let vown_sym = t.symbols.intern("vown");
    let p2_sym = t.symbols.intern("p2");
    let r2_sym = t.symbols.intern("r2");

    let s_init = str_from(&mut t, "0123456789");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let vs_new = call(&mut t, "Vec::new", &[]);
    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let sub1 = subslice(&mut t, s_var, 1, 5);
    let push_s = call(&mut t, "Vec::push", &[vs_var, sub1]);
    let pop_s = call(&mut t, "Vec::pop", &[vs_var]);
    let p1_var = t.pod.push_expr(ExprView::Var(p1_sym), sp());
    let miss_lit = str_lit(&mut t, "miss");
    let call_inline_str = call(&mut t, "take_opt_str", &[p1_var, miss_lit]);
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let call_noninline_str = call(&mut t, "deep_take_str", &[c9, p1_var, miss_lit]);

    let vown_new = call(&mut t, "Vec::new", &[]);
    let vown_var = t.pod.push_expr(ExprView::Var(vown_sym), sp());
    let own_hi = str_from(&mut t, "hello");
    let push_o = call(&mut t, "Vec::push", &[vown_var, own_hi]);
    let pop_o = call(&mut t, "Vec::pop", &[vown_var]);
    let p2_var = t.pod.push_expr(ExprView::Var(p2_sym), sp());
    let miss_own = str_from(&mut t, "miss");
    let call_inline_string = call(&mut t, "take_opt_string", &[p2_var, miss_own]);

    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r1b_var = t.pod.push_expr(ExprView::Var(r1b_sym), sp());
    let r2_var = t.pod.push_expr(ExprView::Var(r2_sym), sp());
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
            (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STR), init: vs_new }, sp()),
            (StmtView::Expr(push_s), sp()),
            // Pass placeholder Option from Vec<&str>::pop() to concrete __Option___str (inline & non-inline).
            (StmtView::Let { name: p1_sym, mutable: false, ty: ph_opt_ty, init: pop_s }, sp()),
            (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::STR, init: call_inline_str }, sp()),
            (StmtView::Let { name: r1b_sym, mutable: false, ty: TypeId::STR, init: call_noninline_str }, sp()),
            // Pass placeholder Option from Vec<String>::pop() to concrete __Option_String.
            (StmtView::Let { name: vown_sym, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vown_new }, sp()),
            (StmtView::Expr(push_o), sp()),
            (StmtView::Let { name: p2_sym, mutable: false, ty: ph_opt_ty, init: pop_o }, sp()),
            (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::STRING, init: call_inline_string }, sp()),
            (StmtView::Print { value: r1_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r1b_var, newline: false }, sp()),
            (StmtView::Print { value: spc, newline: false }, sp()),
            (StmtView::Print { value: r2_var, newline: true }, sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    assert_o0_o2_zero_leak(&t, 0, "1234 1234 hello\n");
}
