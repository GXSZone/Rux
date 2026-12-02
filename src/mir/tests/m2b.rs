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

#[test]
fn test_a1_mir_lower_and_vm_floats_structs_arrays_vecs_methods_o0_and_o2() {
    use crate::core::pod_ast::{StructDef, StructFieldDef};

    let mut t = AstTable::default();
    let c_two = t.cold.intern_float(2.0f64.to_bits());
    let c_nine = t.cold.intern_float(9.0f64.to_bits());
    let c_neg_half = t.cold.intern_float((-0.5f32).to_bits() as u64);

    // Struct with mixed i32 (1 slot) + f64 (2 slots) + f32 (1 slot) = 4 slots.
    let s_sym = t.symbols.intern("Sample");
    let f_id = t.symbols.intern("id");
    let f_val = t.symbols.intern("val");
    let f_w = t.symbols.intern("w");
    let sty = TypeId::struct_type(t.structs.len() as u32);
    t.structs.push(StructDef {
        name: s_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_val, ty: TypeId::F64, offset_bytes: 4, slot_index: 1, span: sp() },
            StructFieldDef { name: f_w, ty: TypeId::F32, offset_bytes: 12, slot_index: 3, span: sp() },
        ],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: true,
        span: sp(),
    });

    // Helper fn taking (tag: i32, x: f64) -> f64 (checks param_idx=1 global index)
    let p_tag = t.symbols.intern("tag");
    let p_x = t.symbols.intern("x");
    let e_tag = t.pod.push_expr(ExprView::Var(p_tag), sp());
    let e_px = t.pod.push_expr(ExprView::Var(p_x), sp());
    let e_tag_f = t.pod.push_expr(ExprView::Cast { expr: e_tag, ty: TypeId::F64 }, sp());
    let e_fn_sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_px, rhs: e_tag_f }, sp());
    push_fn(
        &mut t,
        "add_tag_f64",
        vec![(p_tag, TypeId::I32, None), (p_x, TypeId::F64, None)],
        TypeId::F64,
        vec![(StmtView::Return(e_fn_sum), sp())],
    );

    let e_l2 = t.pod.push_expr(ExprView::FloatLit { is_f64: true, pool_idx: c_two }, sp());
    let e_l9 = t.pod.push_expr(ExprView::FloatLit { is_f64: true, pool_idx: c_nine }, sp());
    let e_lf32 = t.pod.push_expr(ExprView::FloatLit { is_f64: false, pool_idx: c_neg_half }, sp());
    let e_abs32 = call(&mut t, "f32::abs", &[e_lf32]); // 0.5f32
    let e_bits32 = call(&mut t, "f32::to_bits", &[e_abs32]);
    let e_round32 = call(&mut t, "f32::from_bits", &[e_bits32]);
    let e_sqrt9 = call(&mut t, "f64::sqrt", &[e_l9]); // 3.0
    let e_c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_call = call(&mut t, "add_tag_f64", &[e_c1, e_sqrt9]); // 4.0

    let (sls, sll) = t.pod.push_expr_list(&[e_c1, e_call, e_round32]);
    let e_sinit = t.pod.push_expr(ExprView::StructInit { struct_name: s_sym, list_start: sls, list_len: sll }, sp());
    let sv = t.symbols.intern("sv");
    let e_sv = t.pod.push_expr(ExprView::Var(sv), sp());
    let e_sv_val = t.pod.push_expr(ExprView::FieldAccess { base: e_sv, field: f_val }, sp());
    let e_sv_w = t.pod.push_expr(ExprView::FieldAccess { base: e_sv, field: f_w }, sp());

    // Vec<f64> and [f64; 2]
    let v64 = t.symbols.intern("v64");
    let e_vnew = call(&mut t, "Vec::new", &[]);
    let e_v64 = t.pod.push_expr(ExprView::Var(v64), sp());
    let e_vpush = call(&mut t, "Vec::push", &[e_v64, e_sv_val]);
    let e_idx0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let e_vget0 = t.pod.push_expr(ExprView::ArrayIndex { base: v64, index: e_idx0 }, sp());

    let (als, all) = t.pod.push_expr_list(&[e_l2, e_vget0]);
    let e_alit = t.pod.push_expr(ExprView::ArrayLit { list_start: als, list_len: all }, sp());
    let arr64 = t.symbols.intern("arr64");
    let e_idx1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_aget1 = t.pod.push_expr(ExprView::ArrayIndex { base: arr64, index: e_idx1 }, sp());
    let e_neg_w = t.pod.push_expr(ExprView::UnaryNeg(e_sv_w), sp());
    let e_w64 = t.pod.push_expr(ExprView::Cast { expr: e_neg_w, ty: TypeId::F64 }, sp());
    let e_final_f = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_aget1, rhs: e_w64 }, sp()); // 4.0 + (-0.5) = 3.5
    let e_ten = t.pod.push_expr(ExprView::IntLit(10), sp());
    let e_ten_f = t.pod.push_expr(ExprView::Cast { expr: e_ten, ty: TypeId::F64 }, sp());
    let e_scaled = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: e_final_f, rhs: e_ten_f }, sp()); // 35.0
    let e_ret_i = t.pod.push_expr(ExprView::Cast { expr: e_scaled, ty: TypeId::I32 }, sp());
    let e_c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let e_neg5 = t.pod.push_expr(ExprView::UnaryNeg(e_c5), sp()); // -5
    let e_sum_ret = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_ret_i, rhs: e_neg5 }, sp()); // 30

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: sv, mutable: false, ty: sty, init: e_sinit }, sp()),
            (StmtView::Let { name: v64, mutable: true, ty: TypeId::vec_of(TypeId::F64), init: e_vnew }, sp()),
            (StmtView::Expr(e_vpush), sp()),
            (StmtView::Let { name: arr64, mutable: false, ty: TypeId::array_of(TypeId::F64, 2), init: e_alit }, sp()),
            (StmtView::Print { value: e_final_f, newline: true }, sp()),
            (StmtView::Return(e_sum_ret), sp()),
        ],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let (r0, out0, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, out2, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    assert_eq!(r0, 30);
    assert_eq!(r2, 30);
    assert_eq!(out0, "3.5\n");
    assert_eq!(out2, "3.5\n");
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}
