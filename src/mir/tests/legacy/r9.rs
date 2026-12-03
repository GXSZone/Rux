use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirLowerer, MirVm};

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
    table.pod.push_expr(ExprView::SubSlice { base, start: s, end: e }, sp())
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    param_borrows: Vec<Option<BorrowKind>>,
    return_ty: TypeId,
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
        is_generic: false,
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

fn register_option_str(t: &mut AstTable) -> (TypeId, SymbolId, SymbolId, SymbolId) {
    let opt_sym = t.symbols.intern("__Option_str");
    let none_sym = t.symbols.intern("None");
    let some_sym = t.symbols.intern("Some");
    let eidx = t.enums.len();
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
                payload_types: vec![TypeId::STR],
                span: sp(),
            },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    (TypeId::enum_type(eidx as u32), opt_sym, none_sym, some_sym)
}

fn register_tuple_i32_str(t: &mut AstTable) -> (TypeId, SymbolId, SymbolId, SymbolId) {
    let tup_sym = t.symbols.intern("__Tuple2_i32_str");
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: tup_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f0,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f1,
                ty: TypeId::STR,
                offset_bytes: 4,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: true,
        span: sp(),
    });
    (TypeId::struct_type(sidx as u32), tup_sym, f0, f1)
}

fn assert_o0_o2_zero_leak(t: &AstTable, expected_ret: i32, expected_out: &str) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("MirVm execution failed");
        assert_eq!(ret, expected_ret, "ret mismatch at {:?}", opt);
        assert_eq!(out, expected_out, "stdout mismatch at {:?}", opt);
        assert_eq!(audit.live_allocs, 0, "live_allocs != 0 at {:?}", opt);
        assert_eq!(audit.live_bytes, 0, "live_bytes != 0 at {:?}", opt);
        assert_eq!(audit.double_frees, 0, "double_frees != 0 at {:?}", opt);
        assert_eq!(audit.use_after_frees, 0, "use_after_frees != 0 at {:?}", opt);
    }
}

#[test]
fn test_r9_mod809_inline_and_depth9_dyn_slice_return_zero_leak() {
    let mut t = AstTable::default();
    let s_p = t.symbols.intern("s");
    let cur_sym = t.symbols.intern("cur");
    let flag_p = t.symbols.intern("flag");
    let n_p = t.symbols.intern("n");
    let s_p_var = t.pod.push_expr(ExprView::Var(s_p), sp());
    let cur_var = t.pod.push_expr(ExprView::Var(cur_sym), sp());
    let flag_var = t.pod.push_expr(ExprView::Var(flag_p), sp());
    let n_var = t.pod.push_expr(ExprView::Var(n_p), sp());

    // 1. pure_inline_let_subslice_ret: let cur = &s[1..5]; return cur;
    let sub15 = subslice(&mut t, s_p_var, 1, 5);
    push_fn(
        &mut t,
        "inline_let_ret",
        vec![(s_p, TypeId::STRING)],
        vec![Some(BorrowKind::Shared)],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::Let {
                    name: cur_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: sub15,
                },
                sp(),
            ),
            (StmtView::Return(cur_var), sp()),
        ],
    );

    // 2. inline_tail_promoted_cur: let mut cur = "init"; if flag { cur = &s[1..5]; } else { cur = "lit_br"; } cur
    let lit_init = str_lit(&mut t, "init");
    let lit_br = str_lit(&mut t, "lit_br");
    let sub15_b = subslice(&mut t, s_p_var, 1, 5);
    let (ts, tl) = t.pod.push_stmts(&[(
        StmtView::Assign {
            target: cur_sym,
            value: sub15_b,
        },
        sp(),
    )]);
    let (es, el) = t.pod.push_stmts(&[(
        StmtView::Assign {
            target: cur_sym,
            value: lit_br,
        },
        sp(),
    )]);
    let (if_start, if_len) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: cur_sym,
                mutable: true,
                ty: TypeId::STR,
                init: lit_init,
            },
            sp(),
        ),
        (
            StmtView::IfStmt {
                cond: flag_var,
                then_start: ts,
                then_len: tl as u16,
                else_len: el as u16,
            },
            sp(),
        ),
        (StmtView::Return(cur_var), sp()),
    ]);
    let prom_sym = t.symbols.intern("inline_tail_promoted");
    t.functions.push(FunctionDef {
        name: prom_sym,
        name_span: sp(),
        params: vec![(s_p, TypeId::STRING), (flag_p, TypeId::BOOL)],
        return_ty: TypeId::STR,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: if_start,
        stmt_len: if_len,
        span: sp(),
    });
    let prom_idx = t.functions.len() - 1;
    t.set_fn_param_borrows(prom_idx, vec![Some(BorrowKind::Shared), None]);
    let _ = es;

    // 3. noninline_depth9_local_cur_ret
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let cond_le = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Le,
            lhs: n_var,
            rhs: c0,
        },
        sp(),
    );
    let sub15_c = subslice(&mut t, s_p_var, 1, 5);
    let (bs, bl) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: cur_sym,
                mutable: false,
                ty: TypeId::STR,
                init: sub15_c,
            },
            sp(),
        ),
        (StmtView::Return(cur_var), sp()),
    ]);
    let n_m1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: n_var,
            rhs: c1,
        },
        sp(),
    );
    let rec_call = call(&mut t, "rec_local_cur", &[n_m1, s_p_var]);
    push_fn(
        &mut t,
        "rec_local_cur",
        vec![(n_p, TypeId::I32), (s_p, TypeId::STRING)],
        vec![None, Some(BorrowKind::Shared)],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: bs,
                    then_len: bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(rec_call), sp()),
        ],
    );

    let s_sym = t.symbols.intern("s");
    let i_sym = t.symbols.intern("i");
    let sum_sym = t.symbols.intern("sum");
    let r_sym = t.symbols.intern("r");
    let p1_sym = t.symbols.intern("p1");
    let p2_sym = t.symbols.intern("p2");
    let ni_sym = t.symbols.intern("ni");
    let s_init = str_from(&mut t, "0123456789");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let borrow_s = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp(),
    );
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let b_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let b_false = t.pod.push_expr(ExprView::BoolLit(false), sp());
    let loop_call = call(&mut t, "inline_let_ret", &[borrow_s]);
    let r_len = t.pod.push_expr(ExprView::SliceLen(r_var), sp());
    let sum_next = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: sum_var,
            rhs: r_len,
        },
        sp(),
    );
    let i_next = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: i_var,
            rhs: c1,
        },
        sp(),
    );
    let (ws, wl) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: r_sym,
                mutable: false,
                ty: TypeId::STR,
                init: loop_call,
            },
            sp(),
        ),
        (
            StmtView::Assign {
                target: sum_sym,
                value: sum_next,
            },
            sp(),
        ),
        (
            StmtView::Assign {
                target: i_sym,
                value: i_next,
            },
            sp(),
        ),
    ]);
    let w_cond = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: i_var,
            rhs: c10,
        },
        sp(),
    );
    let p1_call = call(&mut t, "inline_tail_promoted", &[borrow_s, b_true]);
    let p2_call = call(&mut t, "inline_tail_promoted", &[borrow_s, b_false]);
    let ni_call = call(&mut t, "rec_local_cur", &[c9, borrow_s]);
    let p1_var = t.pod.push_expr(ExprView::Var(p1_sym), sp());
    let p2_var = t.pod.push_expr(ExprView::Var(p2_sym), sp());
    let ni_var = t.pod.push_expr(ExprView::Var(ni_sym), sp());
    let p1_len = t.pod.push_expr(ExprView::SliceLen(p1_var), sp());
    let p2_len = t.pod.push_expr(ExprView::SliceLen(p2_var), sp());
    let ni_len = t.pod.push_expr(ExprView::SliceLen(ni_var), sp());
    let a1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: sum_var,
            rhs: p1_len,
        },
        sp(),
    );
    let a2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: a1,
            rhs: p2_len,
        },
        sp(),
    );
    let a3 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: a2,
            rhs: ni_len,
        },
        sp(),
    );
    let _ = s_var;
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            (
                StmtView::Let {
                    name: s_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: s_init,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: i_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: sum_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond: w_cond,
                    body_start: ws,
                    body_len: wl,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: p1_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: p1_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: p2_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: p2_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: ni_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: ni_call,
                },
                sp(),
            ),
            (StmtView::Print { value: p1_var, newline: false }, sp()),
            (StmtView::Print { value: p2_var, newline: false }, sp()),
            (StmtView::Print { value: ni_var, newline: true }, sp()),
            (StmtView::Return(a3), sp()),
        ],
    );

    // 10 * 4 + 4 + 6 + 4 = 54
    assert_o0_o2_zero_leak(&t, 54, "1234lit_br1234\n");
}

#[test]
fn test_r9_r8_1_str_param_inline_noninline_sret_and_vreg0_trap() {
    let mut t = AstTable::default();
    let n_p = t.symbols.intern("n");
    let x_p = t.symbols.intern("x");
    let n_var = t.pod.push_expr(ExprView::Var(n_p), sp());
    let x_var = t.pod.push_expr(ExprView::Var(x_p), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let cond_le = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Le,
            lhs: n_var,
            rhs: c0,
        },
        sp(),
    );
    let n_m1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: n_var,
            rhs: c1,
        },
        sp(),
    );

    // id_str(n, x) -> x
    let (id_bs, id_bl) = t.pod.push_stmts(&[(StmtView::Return(x_var), sp())]);
    let id_rec = call(&mut t, "id_str", &[n_m1, x_var]);
    push_fn(
        &mut t,
        "id_str",
        vec![(n_p, TypeId::I32), (x_p, TypeId::STR)],
        vec![None, None],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: id_bs,
                    then_len: id_bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(id_rec), sp()),
        ],
    );

    // sub_str(n, x) -> &x[1..5]
    let sub_x15 = subslice(&mut t, x_var, 1, 5);
    let (sub_bs, sub_bl) = t.pod.push_stmts(&[(StmtView::Return(sub_x15), sp())]);
    let sub_rec = call(&mut t, "sub_str", &[n_m1, x_var]);
    push_fn(
        &mut t,
        "sub_str",
        vec![(n_p, TypeId::I32), (x_p, TypeId::STR)],
        vec![None, None],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: sub_bs,
                    then_len: sub_bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(sub_rec), sp()),
        ],
    );

    // takes_str_noninline(n, x) -> usize
    let x_len = t.pod.push_expr(ExprView::SliceLen(x_var), sp());
    let (tk_bs, tk_bl) = t.pod.push_stmts(&[(StmtView::Return(x_len), sp())]);
    let tk_rec = call(&mut t, "takes_str_noninline", &[n_m1, x_var]);
    push_fn(
        &mut t,
        "takes_str_noninline",
        vec![(n_p, TypeId::I32), (x_p, TypeId::STR)],
        vec![None, None],
        TypeId::I32,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: tk_bs,
                    then_len: tk_bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(tk_rec), sp()),
        ],
    );

    // rec_str(n, s: &String) -> &str { &s[1..5] }
    let s_p = t.symbols.intern("s");
    let s_p_var = t.pod.push_expr(ExprView::Var(s_p), sp());
    let s_p_sub = subslice(&mut t, s_p_var, 1, 5);
    let (rs_bs, rs_bl) = t.pod.push_stmts(&[(StmtView::Return(s_p_sub), sp())]);
    let rs_rec = call(&mut t, "rec_str", &[n_m1, s_p_var]);
    push_fn(
        &mut t,
        "rec_str",
        vec![(n_p, TypeId::I32), (s_p, TypeId::STRING)],
        vec![None, Some(BorrowKind::Shared)],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: rs_bs,
                    then_len: rs_bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(rs_rec), sp()),
        ],
    );

    let dummy_sym = t.symbols.intern("dummy");
    let s_sym = t.symbols.intern("s");
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let c_sym = t.symbols.intern("c");
    let d_sym = t.symbols.intern("d");
    let e_sym = t.symbols.intern("e");
    let c999999 = t.pod.push_expr(ExprView::IntLit(999_999), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let s_init = str_from(&mut t, "0123456789abcdef");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_borrow = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp(),
    );
    let sub_16 = subslice(&mut t, s_var, 1, 6);
    let sub_18 = subslice(&mut t, s_var, 1, 8);
    let ca = call(&mut t, "id_str", &[c0, sub_16]);
    let cb = call(&mut t, "id_str", &[c9, sub_16]);
    let cc = call(&mut t, "sub_str", &[c0, sub_18]);
    let cd = call(&mut t, "sub_str", &[c9, sub_18]);
    let rec9 = call(&mut t, "rec_str", &[c9, s_borrow]);
    let ce = call(&mut t, "takes_str_noninline", &[c9, rec9]);

    let va = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let vb = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let vc = t.pod.push_expr(ExprView::Var(c_sym), sp());
    let vd = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let ve = t.pod.push_expr(ExprView::Var(e_sym), sp());
    let sep = str_lit(&mut t, "|");
    let la = t.pod.push_expr(ExprView::SliceLen(va), sp());
    let lb = t.pod.push_expr(ExprView::SliceLen(vb), sp());
    let lc = t.pod.push_expr(ExprView::SliceLen(vc), sp());
    let ld = t.pod.push_expr(ExprView::SliceLen(vd), sp());
    let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: la, rhs: lb }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: lc }, sp());
    let s3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s2, rhs: ld }, sp());
    let s4 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s3, rhs: ve }, sp());

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            (StmtView::Let { name: dummy_sym, mutable: false, ty: TypeId::I32, init: c999999 }, sp()),
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: a_sym, mutable: false, ty: TypeId::STR, init: ca }, sp()),
            (StmtView::Let { name: b_sym, mutable: false, ty: TypeId::STR, init: cb }, sp()),
            (StmtView::Let { name: c_sym, mutable: false, ty: TypeId::STR, init: cc }, sp()),
            (StmtView::Let { name: d_sym, mutable: false, ty: TypeId::STR, init: cd }, sp()),
            (StmtView::Let { name: e_sym, mutable: false, ty: TypeId::I32, init: ce }, sp()),
            (StmtView::Print { value: va, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vb, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vc, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vd, newline: true }, sp()),
            (StmtView::Return(s4), sp()),
        ],
    );

    // 5 + 5 + 4 + 4 + 4 = 22
    assert_o0_o2_zero_leak(&t, 22, "12345|12345|2345|2345\n");
}

#[test]
fn test_r9_r8_2_vec_option_tuple_struct_str_and_sret_containers_zero_leak() {
    let mut t = AstTable::default();
    let (opt_ty, opt_sym, _none_sym, some_sym) = register_option_str(&mut t);
    let (tup_ty, tup_sym, f0, f1) = register_tuple_i32_str(&mut t);

    // struct Foo { s: &str } (Copy)
    let foo_sym = t.symbols.intern("Foo");
    let f_s = t.symbols.intern("s");
    let foo_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: foo_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_s,
            ty: TypeId::STR,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: true,
        span: sp(),
    });
    let foo_ty = TypeId::struct_type(foo_sidx as u32);

    // rec_str(n, s: &String) -> &str
    let n_p = t.symbols.intern("n");
    let s_p = t.symbols.intern("s");
    let n_var = t.pod.push_expr(ExprView::Var(n_p), sp());
    let s_p_var = t.pod.push_expr(ExprView::Var(s_p), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let cond_le = t.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Le, lhs: n_var, rhs: c0 },
        sp(),
    );
    let n_m1 = t.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Sub, lhs: n_var, rhs: c1 },
        sp(),
    );
    let s_p_sub = subslice(&mut t, s_p_var, 1, 5);
    let (rs_bs, rs_bl) = t.pod.push_stmts(&[(StmtView::Return(s_p_sub), sp())]);
    let rs_rec = call(&mut t, "rec_str", &[n_m1, s_p_var]);
    push_fn(
        &mut t,
        "rec_str",
        vec![(n_p, TypeId::I32), (s_p, TypeId::STRING)],
        vec![None, Some(BorrowKind::Shared)],
        TypeId::STR,
        None,
        None,
        &[
            (
                StmtView::IfStmt {
                    cond: cond_le,
                    then_start: rs_bs,
                    then_len: rs_bl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(rs_rec), sp()),
        ],
    );

    let s_sym = t.symbols.intern("s");
    let vs_sym = t.symbols.intern("vs");
    let opt_v_sym = t.symbols.intern("opt_v");
    let mv_sym = t.symbols.intern("mv");
    let tup_v_sym = t.symbols.intern("t");
    let tup2_v_sym = t.symbols.intern("t2");
    let foo_v_sym = t.symbols.intern("foo");
    let foo2_v_sym = t.symbols.intern("foo2");
    let out_s_sym = t.symbols.intern("out_s");

    let s_init = str_from(&mut t, "01234567");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_borrow = t.pod.push_expr(
        ExprView::Borrow { kind: BorrowKind::Shared, target: s_sym },
        sp(),
    );
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let lit_static = str_lit(&mut t, "lit");

    // Vec<&str>: push &s, push &s[1..4], push rec_str(9, &s), push "lit"
    let vs_new = call(&mut t, "Vec::new", &[]);
    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let sub14 = subslice(&mut t, s_var, 1, 4);
    let rec_a = call(&mut t, "rec_str", &[c9, s_borrow]);
    let p_a = call(&mut t, "Vec::push", &[vs_var, s_borrow]);
    let p_b = call(&mut t, "Vec::push", &[vs_var, sub14]);
    let p_c = call(&mut t, "Vec::push", &[vs_var, rec_a]);
    let p_d = call(&mut t, "Vec::push", &[vs_var, lit_static]);

    // Option<&str>: Some(rec_str(9, &s))
    let rec_b = call(&mut t, "rec_str", &[c9, s_borrow]);
    let (ol, oll) = t.pod.push_expr_list(&[rec_b]);
    let some_init = t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: opt_sym,
            variant: some_sym,
            list_start: ol,
            payload_len: oll as u8,
        },
        sp(),
    );
    let opt_v_var = t.pod.push_expr(ExprView::Var(opt_v_sym), sp());
    let mv_var = t.pod.push_expr(ExprView::Var(mv_sym), sp());
    let empty_lit = str_lit(&mut t, "");
    let (ma_s, ma_c) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(mv_sym),
            binding_count: 1,
            body: mv_var,
            span: sp(),
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: empty_lit,
            span: sp(),
        },
    ]);
    let opt_match = t.pod.push_expr(
        ExprView::Match {
            scrutinee: opt_v_var,
            arm_start: ma_s,
            arm_count: ma_c,
        },
        sp(),
    );

    // Tuple (10, rec_str(9, &s)) + Copy second read
    let rec_c = call(&mut t, "rec_str", &[c9, s_borrow]);
    let (tl, tll) = t.pod.push_expr_list(&[c10, rec_c]);
    let tup_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: tup_sym,
            list_start: tl,
            list_len: tll,
        },
        sp(),
    );
    let tup_var = t.pod.push_expr(ExprView::Var(tup_v_sym), sp());
    let tup2_var = t.pod.push_expr(ExprView::Var(tup2_v_sym), sp());
    let t_0 = t.pod.push_expr(ExprView::FieldAccess { base: tup_var, field: f0 }, sp());
    let t_1 = t.pod.push_expr(ExprView::FieldAccess { base: tup_var, field: f1 }, sp());
    let t2_1 = t.pod.push_expr(ExprView::FieldAccess { base: tup2_var, field: f1 }, sp());

    // struct Foo { s: &str } + Copy second read
    let sub26 = subslice(&mut t, s_var, 2, 6);
    let (fl, fll) = t.pod.push_expr_list(&[sub26]);
    let foo_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: foo_sym,
            list_start: fl,
            list_len: fll,
        },
        sp(),
    );
    let foo_var = t.pod.push_expr(ExprView::Var(foo_v_sym), sp());
    let foo2_var = t.pod.push_expr(ExprView::Var(foo2_v_sym), sp());
    let foo_s = t.pod.push_expr(ExprView::FieldAccess { base: foo_var, field: f_s }, sp());
    let foo2_s = t.pod.push_expr(ExprView::FieldAccess { base: foo2_var, field: f_s }, sp());

    let vs_0 = t.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: c0 }, sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let vs_1 = t.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: c1 }, sp());
    let vs_2 = t.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: c2 }, sp());
    let vs_3 = t.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: c3 }, sp());
    let out_s_var = t.pod.push_expr(ExprView::Var(out_s_sym), sp());

    let l_out = t.pod.push_expr(ExprView::SliceLen(out_s_var), sp());
    let l_t2 = t.pod.push_expr(ExprView::SliceLen(t2_1), sp());
    let l_foo2 = t.pod.push_expr(ExprView::SliceLen(foo2_s), sp());
    let r1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: t_0, rhs: l_out }, sp());
    let r2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: r1, rhs: l_t2 }, sp());
    let r3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: r2, rhs: l_foo2 }, sp());

    let sep = str_lit(&mut t, "|");
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STR), init: vs_new }, sp()),
            (StmtView::Expr(p_a), sp()),
            (StmtView::Expr(p_b), sp()),
            (StmtView::Expr(p_c), sp()),
            (StmtView::Expr(p_d), sp()),
            (StmtView::Let { name: opt_v_sym, mutable: false, ty: opt_ty, init: some_init }, sp()),
            (StmtView::Let { name: out_s_sym, mutable: false, ty: TypeId::STR, init: opt_match }, sp()),
            (StmtView::Let { name: tup_v_sym, mutable: false, ty: tup_ty, init: tup_init }, sp()),
            (StmtView::Let { name: tup2_v_sym, mutable: false, ty: tup_ty, init: tup_var }, sp()),
            (StmtView::Let { name: foo_v_sym, mutable: false, ty: foo_ty, init: foo_init }, sp()),
            (StmtView::Let { name: foo2_v_sym, mutable: false, ty: foo_ty, init: foo_var }, sp()),
            (StmtView::Print { value: vs_0, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vs_1, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vs_2, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: vs_3, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: out_s_var, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: t_1, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: t2_1, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: foo_s, newline: true }, sp()),
            (StmtView::Return(r3), sp()),
        ],
    );

    // 10 + 4 + 4 + 4 = 22
    assert_o0_o2_zero_leak(&t, 22, "01234567|123|1234|lit|1234|1234|1234|2345\n");
}

#[test]
fn test_r9_r8_3_and_b3_12_hashmap_str_values_and_as_str_zero_leak() {
    let mut t = AstTable::default();
    let hm_sym = t.symbols.intern("hm");
    let hm2_sym = t.symbols.intern("hm2");
    let s_sym = t.symbols.intern("s");
    let t_sym = t.symbols.intern("t");
    let cur_sym = t.symbols.intern("cur");
    let i_sym = t.symbols.intern("i");
    let sum_sym = t.symbols.intern("sum");

    let s_init = str_from(&mut t, "val_one");
    let t_init = str_from(&mut t, "012345");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let t_var = t.pod.push_expr(ExprView::Var(t_sym), sp());
    let s_borrow = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s_sym }, sp());
    let t_sub15 = subslice(&mut t, t_var, 1, 5);

    let hm_ty = TypeId::map_of(TypeId::I32, TypeId::STR);
    let hm_new = call(&mut t, "HashMap::new", &[]);
    let hm_var = t.pod.push_expr(ExprView::Var(hm_sym), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let lit_stat = str_lit(&mut t, "stat");
    let ins1 = call(&mut t, "HashMap::insert", &[hm_var, c1, s_borrow]);
    let ins2 = call(&mut t, "HashMap::insert", &[hm_var, c2, t_sub15]);
    let ins3 = call(&mut t, "HashMap::insert", &[hm_var, c3, lit_stat]);
    let idx1 = call(&mut t, "HashMap::index", &[hm_var, c1]);
    let idx2 = call(&mut t, "HashMap::index", &[hm_var, c2]);
    let idx3 = call(&mut t, "HashMap::index", &[hm_var, c3]);

    // HashMap<&str, &str> with &hm2["k"]
    let hm2_ty = TypeId::map_of(TypeId::STR, TypeId::STR);
    let hm2_new = call(&mut t, "HashMap::new", &[]);
    let hm2_var = t.pod.push_expr(ExprView::Var(hm2_sym), sp());
    let k_str = str_lit(&mut t, "k");
    let v_str = call(&mut t, "String::as_str", &[t_var]);
    let ins_kv = call(&mut t, "HashMap::insert", &[hm2_var, k_str, v_str]);
    let idx_kv = call(&mut t, "HashMap::index", &[hm2_var, k_str]);

    // b3_12: let mut cur = "init"; loop { cur = s.as_str(); sum += cur.len(); }
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
    let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
    let cur_var = t.pod.push_expr(ExprView::Var(cur_sym), sp());
    let lit_init = str_lit(&mut t, "init");
    let s_as_str = call(&mut t, "String::as_str", &[s_var]);
    let cur_len = t.pod.push_expr(ExprView::SliceLen(cur_var), sp());
    let sum_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum_var, rhs: cur_len }, sp());
    let i_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_var, rhs: c1 }, sp());
    let (ws, wl) = t.pod.push_stmts(&[
        (StmtView::Assign { target: cur_sym, value: s_as_str }, sp()),
        (StmtView::Assign { target: sum_sym, value: sum_next }, sp()),
        (StmtView::Assign { target: i_sym, value: i_next }, sp()),
    ]);
    let w_cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: i_var, rhs: c3 }, sp());
    let sep = str_lit(&mut t, "|");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: t_sym, mutable: false, ty: TypeId::STRING, init: t_init }, sp()),
            (StmtView::Let { name: hm_sym, mutable: true, ty: hm_ty, init: hm_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(ins3), sp()),
            (StmtView::Let { name: hm2_sym, mutable: true, ty: hm2_ty, init: hm2_new }, sp()),
            (StmtView::Expr(ins_kv), sp()),
            (StmtView::Let { name: cur_sym, mutable: true, ty: TypeId::STR, init: lit_init }, sp()),
            (StmtView::Let { name: i_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::Let { name: sum_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: w_cond, body_start: ws, body_len: wl }, sp()),
            (StmtView::Print { value: idx1, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: idx2, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: idx3, newline: false }, sp()),
            (StmtView::Print { value: sep, newline: false }, sp()),
            (StmtView::Print { value: idx_kv, newline: true }, sp()),
            (StmtView::Return(sum_var), sp()),
        ],
    );

    // 3 * "val_one".len() = 21
    assert_o0_o2_zero_leak(&t, 21, "val_one|1234|stat|012345\n");
}

#[test]
fn test_r9_r8_4_stmt_temp_user_drop_nested_field_and_println_seq_zero_leak() {
    let mut t = AstTable::default();
    let box_sym = t.symbols.intern("DropBox");
    let inner_sym = t.symbols.intern("Inner");
    let outer_sym = t.symbols.intern("Outer");
    let f_val = t.symbols.intern("val");
    let f_s = t.symbols.intern("s");
    let f_inner = t.symbols.intern("inner");

    // 0: DropBox { val: i32, s: String }, total 5 slots, Drop
    t.structs.push(StructDef {
        name: box_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_val, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_s, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(0, true);
    let box_ty = TypeId::struct_type(0);

    // 1: Inner { val: i32 }, Drop
    t.structs.push(StructDef {
        name: inner_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_val,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(1, true);
    let inner_ty = TypeId::struct_type(1);

    // 2: Outer { inner: Inner }, Drop
    t.structs.push(StructDef {
        name: outer_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_inner,
            ty: inner_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(2, true);
    let outer_ty = TypeId::struct_type(2);

    let self_sym = t.symbols.intern("self");
    let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let sv_val = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_val }, sp());
    let d_pfx = str_lit(&mut t, "DROP:");
    push_fn(
        &mut t,
        "DropBox::drop",
        vec![(self_sym, box_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        Some(0),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: d_pfx, newline: false }, sp()),
            (StmtView::Print { value: sv_val, newline: true }, sp()),
        ],
    );
    let i_pfx = str_lit(&mut t, "DI:");
    push_fn(
        &mut t,
        "Inner::drop",
        vec![(self_sym, inner_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        Some(1),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: i_pfx, newline: false }, sp()),
            (StmtView::Print { value: sv_val, newline: true }, sp()),
        ],
    );
    let sv_inner = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_inner }, sp());
    let sv_inner_val = t.pod.push_expr(ExprView::FieldAccess { base: sv_inner, field: f_val }, sp());
    let o_pfx = str_lit(&mut t, "DO:");
    push_fn(
        &mut t,
        "Outer::drop",
        vec![(self_sym, outer_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        Some(2),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: o_pfx, newline: false }, sp()),
            (StmtView::Print { value: sv_inner_val, newline: true }, sp()),
        ],
    );

    let v_p = t.symbols.intern("v");
    let vp_var = t.pod.push_expr(ExprView::Var(v_p), sp());
    let hello_str = str_from(&mut t, "hello");
    let (bl, bll) = t.pod.push_expr_list(&[vp_var, hello_str]);
    let mk_box_expr = t.pod.push_expr(
        ExprView::StructInit { struct_name: box_sym, list_start: bl, list_len: bll },
        sp(),
    );
    push_fn(
        &mut t,
        "make_box",
        vec![(v_p, TypeId::I32)],
        vec![None],
        box_ty,
        None,
        None,
        &[(StmtView::Return(mk_box_expr), sp())],
    );

    let (il, ill) = t.pod.push_expr_list(&[vp_var]);
    let inner_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: inner_sym, list_start: il, list_len: ill },
        sp(),
    );
    let (ol, oll) = t.pod.push_expr_list(&[inner_init]);
    let outer_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: outer_sym, list_start: ol, list_len: oll },
        sp(),
    );
    push_fn(
        &mut t,
        "make_outer",
        vec![(v_p, TypeId::I32)],
        vec![None],
        outer_ty,
        None,
        None,
        &[(StmtView::Return(outer_init), sp())],
    );

    // Same Span for expanded println!("val={}", make_box(7).val)
    let sp_p1 = Span::new(100, 140);
    let sp_p2 = Span::new(200, 240);
    let sp_p3 = Span::new(300, 340);
    let sp_p4 = Span::new(400, 440);
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let arg0_sym = t.symbols.intern("__fmt_arg_0");
    let arg1_sym = t.symbols.intern("__fmt_arg_1");
    let arg2_sym = t.symbols.intern("__fmt_arg_2");
    let arg0_var = t.pod.push_expr(ExprView::Var(arg0_sym), sp());
    let arg1_var = t.pod.push_expr(ExprView::Var(arg1_sym), sp());
    let arg2_var = t.pod.push_expr(ExprView::Var(arg2_sym), sp());

    let mb7_a = call(&mut t, "make_box", &[c7]);
    let mb7_a_val = t.pod.push_expr(ExprView::FieldAccess { base: mb7_a, field: f_val }, sp());
    let mb1 = call(&mut t, "make_box", &[c1]);
    let mb1_s = t.pod.push_expr(ExprView::FieldAccess { base: mb1, field: f_s }, sp());
    let mb1_slen = call(&mut t, "String::len", &[mb1_s]);
    let mb7_b = call(&mut t, "make_box", &[c7]);
    let mb7_b_val = t.pod.push_expr(ExprView::FieldAccess { base: mb7_b, field: f_val }, sp());
    let mo9 = call(&mut t, "make_outer", &[c9]);
    let mo9_in = t.pod.push_expr(ExprView::FieldAccess { base: mo9, field: f_inner }, sp());
    let mo9_val = t.pod.push_expr(ExprView::FieldAccess { base: mo9_in, field: f_val }, sp());
    let ov_sym = t.symbols.intern("ov");
    let ov_var = t.pod.push_expr(ExprView::Var(ov_sym), sp());

    let l_val = str_lit(&mut t, "val=");
    let l_len = str_lit(&mut t, "len=");
    let l_suf = str_lit(&mut t, " suffix");

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            // println!("val={}", make_box(7).val)
            (StmtView::Let { name: arg0_sym, mutable: false, ty: TypeId::UNKNOWN, init: mb7_a_val }, sp_p1),
            (StmtView::Print { value: l_val, newline: false }, sp_p1),
            (StmtView::Print { value: arg0_var, newline: true }, sp_p1),
            // println!("len={}", make_box(1).s.len())
            (StmtView::Let { name: arg1_sym, mutable: false, ty: TypeId::UNKNOWN, init: mb1_slen }, sp_p2),
            (StmtView::Print { value: l_len, newline: false }, sp_p2),
            (StmtView::Print { value: arg1_var, newline: true }, sp_p2),
            // println!("{} suffix", make_box(7).val)
            (StmtView::Let { name: arg2_sym, mutable: false, ty: TypeId::UNKNOWN, init: mb7_b_val }, sp_p3),
            (StmtView::Print { value: arg2_var, newline: false }, sp_p3),
            (StmtView::Print { value: l_suf, newline: true }, sp_p3),
            // let ov = make_outer(9).inner.val;
            (StmtView::Let { name: ov_sym, mutable: false, ty: TypeId::I32, init: mo9_val }, sp_p4),
            (StmtView::Return(ov_var), sp()),
        ],
    );

    assert_o0_o2_zero_leak(
        &t,
        9,
        "val=7\nDROP:7\nlen=5\nDROP:1\n7 suffix\nDROP:7\nDO:9\nDI:9\n",
    );
}

#[test]
fn test_r9_r8_4_unhoisted_first_arg_and_prefix_suffix_scalar_field_single_eval() {
    let mut t = AstTable::default();
    let box_sym = t.symbols.intern("DropBox");
    let f_val = t.symbols.intern("val");
    let f_s = t.symbols.intern("s");

    t.structs.push(StructDef {
        name: box_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_val, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_s, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(0, true);
    let box_ty = TypeId::struct_type(0);

    let self_sym = t.symbols.intern("self");
    let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let sv_val = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_val }, sp());
    let d_pfx = str_lit(&mut t, "DROP:");
    push_fn(
        &mut t,
        "DropBox::drop",
        vec![(self_sym, box_ty)],
        vec![Some(BorrowKind::Mutable)],
        TypeId::UNIT,
        Some(0),
        Some(BorrowKind::Mutable),
        &[
            (StmtView::Print { value: d_pfx, newline: false }, sp()),
            (StmtView::Print { value: sv_val, newline: true }, sp()),
        ],
    );

    let v_p = t.symbols.intern("v");
    let vp_var = t.pod.push_expr(ExprView::Var(v_p), sp());
    let hello_str = str_from(&mut t, "hello");
    let (bl, bll) = t.pod.push_expr_list(&[vp_var, hello_str]);
    let mk_box_expr = t.pod.push_expr(
        ExprView::StructInit { struct_name: box_sym, list_start: bl, list_len: bll },
        sp(),
    );
    push_fn(
        &mut t,
        "make_box",
        vec![(v_p, TypeId::I32)],
        vec![None],
        box_ty,
        None,
        None,
        &[(StmtView::Return(mk_box_expr), sp())],
    );

    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c8 = t.pod.push_expr(ExprView::IntLit(8), sp());
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let mb7 = call(&mut t, "make_box", &[c7]);
    let mb7_val = t.pod.push_expr(
        ExprView::FieldAccess { base: mb7, field: f_val },
        sp(),
    );
    let mb8 = call(&mut t, "make_box", &[c8]);
    let mb8_val = t.pod.push_expr(
        ExprView::FieldAccess { base: mb8, field: f_val },
        sp(),
    );
    let mb9 = call(&mut t, "make_box", &[c9]);
    let mb9_val = t.pod.push_expr(
        ExprView::FieldAccess { base: mb9, field: f_val },
        sp(),
    );

    let arg0_sym = t.symbols.intern("__fmt_arg_0");
    let arg0_var = t.pod.push_expr(ExprView::Var(arg0_sym), sp());
    let l_pfx = str_lit(&mut t, "prefix ");
    let l_suf = str_lit(&mut t, " suffix");
    let sp_p1 = Span::new(100, 140);
    let sp_p2 = Span::new(200, 240);
    let sp_p3 = Span::new(300, 340);

    push_fn(
        &mut t,
        "main",
        Vec::new(),
        Vec::new(),
        TypeId::I32,
        None,
        None,
        &[
            // Unhoisted first-arg println!("{} suffix", make_box(7).val)
            (StmtView::Print { value: mb7_val, newline: false }, sp_p1),
            (StmtView::Print { value: l_suf, newline: true }, sp_p1),
            // Unhoisted single-arg println!("{}", make_box(8).val)
            (StmtView::Print { value: mb8_val, newline: true }, sp_p2),
            // Hoisted middle-arg println!("prefix {} suffix", make_box(9).val)
            (StmtView::Let { name: arg0_sym, mutable: false, ty: TypeId::UNKNOWN, init: mb9_val }, sp_p3),
            (StmtView::Print { value: l_pfx, newline: false }, sp_p3),
            (StmtView::Print { value: arg0_var, newline: false }, sp_p3),
            (StmtView::Print { value: l_suf, newline: true }, sp_p3),
            (StmtView::Return(c7), sp()),
        ],
    );

    assert_o0_o2_zero_leak(
        &t,
        7,
        "7 suffix\nDROP:7\n8\nDROP:8\nprefix 9 suffix\nDROP:9\n",
    );
}
