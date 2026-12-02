use crate::core::pod_ast::{AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, TypeId};
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn call(t: &mut AstTable, cname: &str, args: &[ExprId]) -> ExprId {
    let (ls, ac) = t.pod.push_expr_list(args);
    t.pod.push_expr(
        ExprView::Call {
            callee: t.symbols.intern(cname),
            list_start: ls,
            arg_count: ac,
        },
        sp(),
    )
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(crate::core::SymbolId, TypeId, Option<BorrowKind>)>,
    ret: TypeId,
    stmts: Vec<(StmtView, Span)>,
) {
    let (stmt_start, stmt_len) = t.pod.push_stmts(&stmts);
    let fn_idx = t.functions.len();
    let p_borrows: Vec<_> = params.iter().map(|p| p.2).collect();
    let p_muts: Vec<_> = params
        .iter()
        .map(|p| p.2 == Some(BorrowKind::Mutable))
        .collect();
    let p_pairs: Vec<_> = params.into_iter().map(|(s, ty, _)| (s, ty)).collect();
    t.functions.push(FunctionDef {
        name: t.symbols.intern(name),
        name_span: sp(),
        params: p_pairs,
        return_ty: ret,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_idx, p_borrows);
    t.set_fn_param_muts(fn_idx, p_muts);
}

fn register_result_enum(t: &mut AstTable, name: &str, ok_ty: TypeId) {
    let ename = t.symbols.intern(name);
    let err_v = t.symbols.intern("Err");
    let ok_v = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: ename,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: err_v,
                name_span: sp(),
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
            EnumVariantDef {
                name: ok_v,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![ok_ty],
                span: sp(),
            },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
}

#[test]
fn test_m2b_cast_u8_u16_mask_and_u32_passthrough() {
    let mut t = AstTable::default();
    let neg1 = t.pod.push_expr(ExprView::IntLit(-1), sp());
    let u8_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: neg1,
            ty: TypeId::U8,
        },
        sp(),
    );
    let u16_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: neg1,
            ty: TypeId::U16,
        },
        sp(),
    );
    let u32_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: neg1,
            ty: TypeId::U32,
        },
        sp(),
    );
    let sum1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: u8_cast,
            rhs: u16_cast,
        },
        sp(),
    );
    let sum2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: sum1,
            rhs: u32_cast,
        },
        sp(),
    );
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![(StmtView::Return(sum2), sp())],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    assert_eq!(r0, 255 + 65535 - 1);
    assert_eq!(r0, r2);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}

#[test]
fn test_m2b_unsigned_binop_promotion_and_opt_simplification() {
    let mut t = AstTable::default();
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let c_neg1 = t.pod.push_expr(ExprView::IntLit(-1), sp());
    let c_2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c_1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c_0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let a_var = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());

    // Middle-end fallback promotion: `a` has TypeId::U32 so signed `Div/Rem/Shr/Gt` promote to unsigned.
    let q = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Div,
            lhs: a_var,
            rhs: b_var,
        },
        sp(),
    );
    let rem = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Rem,
            lhs: a_var,
            rhs: b_var,
        },
        sp(),
    );
    let shr = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Shr,
            lhs: a_var,
            rhs: c_1,
        },
        sp(),
    );
    let cmp_gt = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Gt,
            lhs: a_var,
            rhs: c_0,
        },
        sp(),
    );
    // Algebraic identities on unsigned ops (`x / 1`, `x % 1`, `x >> 0`, `x <= x`, `x < x`).
    let id_div = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::UDiv,
            lhs: b_var,
            rhs: c_1,
        },
        sp(),
    );
    let id_rem = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::URem,
            lhs: b_var,
            rhs: c_1,
        },
        sp(),
    );
    let id_shr = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::UShr,
            lhs: b_var,
            rhs: c_0,
        },
        sp(),
    );
    let id_le = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::ULe,
            lhs: a_var,
            rhs: a_var,
        },
        sp(),
    );
    let id_lt = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::ULt,
            lhs: a_var,
            rhs: a_var,
        },
        sp(),
    );

    let eq_q_shr = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: q,
            rhs: shr,
        },
        sp(),
    );
    let res_sym = t.symbols.intern("res");
    let res_var = t.pod.push_expr(ExprView::Var(res_sym), sp());

    let s1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: eq_q_shr,
            rhs: rem,
        },
        sp(),
    );
    let s2 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s1,
            rhs: cmp_gt,
        },
        sp(),
    );
    let s3 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s2,
            rhs: id_div,
        },
        sp(),
    );
    let s4 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s3,
            rhs: id_rem,
        },
        sp(),
    );
    let s5 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s4,
            rhs: id_shr,
        },
        sp(),
    );
    let s6 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s5,
            rhs: id_le,
        },
        sp(),
    );
    let s7 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: s6,
            rhs: id_lt,
        },
        sp(),
    );

    push_fn(
        &mut t,
        "main",
        vec![(a_sym, TypeId::U32, None), (b_sym, TypeId::U32, None)],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: res_sym,
                    ty: TypeId::I32,
                    init: s7,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Return(res_var), sp()),
        ],
    );
    let _ = (c_neg1, c_2);

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[-1, 2]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[-1, 2]).expect("O2");
    // eq_q_shr(1) + rem(1) + cmp_gt(1) + id_div(2) + id_rem(0) + id_shr(2) + id_le(1) + id_lt(0) = 8
    assert_eq!(r0, 8);
    assert_eq!(r0, r2);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}

#[test]
fn test_m2b_fs_read_to_string_and_read_bytes_ok_and_err_zero_leak() {
    let tmp_path = std::env::temp_dir().join("rux_m2b_mir_fs_test.txt");
    let missing_path = std::env::temp_dir().join("rux_m2b_mir_fs_missing_99999.txt");
    std::fs::write(&tmp_path, b"hello m2b").expect("write temp");
    let _ = std::fs::remove_file(&missing_path);

    let mut t = AstTable::default();
    register_result_enum(&mut t, "__Result_String_i32", TypeId::STRING);
    register_result_enum(&mut t, "__Result_Vec_u8_i32", TypeId::vec_of(TypeId::U8));
    let res_str_ty = TypeId::enum_type(0);
    let res_bytes_ty = TypeId::enum_type(1);

    let p_ok_sym = t.symbols.intern(tmp_path.to_str().unwrap());
    let p_err_sym = t.symbols.intern(missing_path.to_str().unwrap());
    let p_ok = t.pod.push_expr(ExprView::StrLit(p_ok_sym), sp());
    let p_err = t.pod.push_expr(ExprView::StrLit(p_err_sym), sp());

    let call_str = call(&mut t, "__rux_fs_read_to_string", &[p_ok]);
    let call_bytes = call(&mut t, "__rux_fs_read", &[p_ok]);
    let call_err = call(&mut t, "__rux_fs_read_to_string", &[p_err]);

    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let r3_sym = t.symbols.intern("r3");
    let r1_var = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r3_var = t.pod.push_expr(ExprView::Var(r3_sym), sp());
    let ok_s = t.symbols.intern("s");
    let ok_s_var = t.pod.push_expr(ExprView::Var(ok_s), sp());
    let ok_len = call(&mut t, "String::len", &[ok_s_var]);
    let err_code = t.symbols.intern("e");
    let err_code_var = t.pod.push_expr(ExprView::Var(err_code), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());

    let arm_ok = t.pod.push_match_arms(&[
        crate::core::pod_ast::MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: t.symbols.intern("Ok"),
            is_wildcard: false,
            bindings: [ok_s, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE],
            binding_count: 1,
            body: ok_len,
            span: sp(),
        },
        crate::core::pod_ast::MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: t.symbols.intern("Err"),
            is_wildcard: false,
            bindings: [crate::core::SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
    ]);
    let m_ok = t.pod.push_expr(
        ExprView::Match {
            scrutinee: r1_var,
            arm_start: arm_ok.0,
            arm_count: arm_ok.1,
        },
        sp(),
    );

    let arm_err = t.pod.push_match_arms(&[
        crate::core::pod_ast::MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: t.symbols.intern("Ok"),
            is_wildcard: false,
            bindings: [crate::core::SymbolId::NONE; 8],
            binding_count: 0,
            body: c0,
            span: sp(),
        },
        crate::core::pod_ast::MatchArm {
            enum_name: t.symbols.intern("__Result_String_i32"),
            variant_name: t.symbols.intern("Err"),
            is_wildcard: false,
            bindings: [err_code, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE],
            binding_count: 1,
            body: err_code_var,
            span: sp(),
        },
    ]);
    let m_err = t.pod.push_expr(
        ExprView::Match {
            scrutinee: r3_var,
            arm_start: arm_err.0,
            arm_count: arm_err.1,
        },
        sp(),
    );
    let total = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: m_ok,
            rhs: m_err,
        },
        sp(),
    );

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: r1_sym,
                    ty: res_str_ty,
                    init: call_str,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: r2_sym,
                    ty: res_bytes_ty,
                    init: call_bytes,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: r3_sym,
                    ty: res_str_ty,
                    init: call_err,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Return(total), sp()),
        ],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    // "hello m2b".len() == 9, Err == -1 => 8
    assert_eq!(r0, 8);
    assert_eq!(r0, r2);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_m2b_cli_argc_and_cli_arg_with_injected_args_zero_leak() {
    let mut t = AstTable::default();
    let argc_call = call(&mut t, "__rux_cli_argc", &[]);
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let arg1_call = call(&mut t, "__rux_cli_arg", &[c1]);

    let s_sym = t.symbols.intern("arg1");
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_len = call(&mut t, "String::len", &[s_var]);
    let cnt_sym = t.symbols.intern("cnt");
    let cnt_var = t.pod.push_expr(ExprView::Var(cnt_sym), sp());
    let sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: cnt_var,
            rhs: s_len,
        },
        sp(),
    );

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: cnt_sym,
                    ty: TypeId::I32,
                    init: argc_call,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: s_sym,
                    ty: TypeId::STRING,
                    init: arg1_call,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Print { value: s_var, newline: false }, sp()),
            (StmtView::Return(sum), sp()),
        ],
    );

    let cli = vec![
        "rux_bin".to_string(),
        "alpha".to_string(),
        "beta".to_string(),
    ];
    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, out0, a0) = MirVm::execute_audited_with_cli(&m0, &[], &cli).expect("O0");
    let (r2, out2, a2) = MirVm::execute_audited_with_cli(&m2, &[], &cli).expect("O2");
    assert_eq!(out0, "alpha");
    assert_eq!(out2, "alpha");
    assert_eq!(r0, 3 + 5);
    assert_eq!(r0, r2);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}

#[test]
fn test_m2b_assert_fail_sets_line_returns_101_and_cleans_raii_zero_leak() {
    let mut t = AstTable::default();
    let msg_sym = t.symbols.intern("leak_check");
    let msg_lit = t.pod.push_expr(ExprView::StrLit(msg_sym), sp());
    let str_new = call(&mut t, "String::from", &[msg_lit]);
    let s_sym = t.symbols.intern("s");
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let assert_call = call(&mut t, "__rux_assert_fail", &[c42]);
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: s_sym,
                    ty: TypeId::STRING,
                    init: str_new,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Expr(assert_call), sp()),
            (StmtView::Return(c0), sp()),
        ],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    assert_eq!(r0, 101);
    assert_eq!(r2, 101);
    assert_eq!(a0.assertion_failed, Some(42));
    assert_eq!(a2.assertion_failed, Some(42));
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}
