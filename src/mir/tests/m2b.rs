use crate::core::cold_meta::UnionDef;
use crate::core::cold_meta::{ColdReprTarget, FnColdAttr, Const64Kind};
use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, StmtView, StructDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, IsaKind, OptLevel, Span, StructFieldDef, TypeId};
use crate::mir::ir::{MirInst, MirPtrOp};
use crate::mir::opt::MirOptimizer;
use crate::mir::regalloc::LinearScanRegAlloc;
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
    let c_two = t.cold.intern_const64(Const64Kind::Float, 2.0f64.to_bits());
    let c_nine = t.cold.intern_const64(Const64Kind::Float, 9.0f64.to_bits());
    let c_neg_half = t.cold.intern_const64(Const64Kind::Float, (-0.5f32).to_bits() as u64);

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

#[test]
fn test_a2_sizeof_alignof_packed_struct_and_union_o0_and_o2() {
    let mut t = AstTable::default();
    let f_a = t.symbols.intern("a");
    let f_b = t.symbols.intern("b");
    let f_c = t.symbols.intern("c");
    let f_d = t.symbols.intern("d");
    let packed_sym = t.symbols.intern("Packed");
    let packed_idx = t.structs.len();
    t.structs.push(StructDef {
        name: packed_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_a, ty: TypeId::I8, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_b, ty: TypeId::I32, offset_bytes: 1, slot_index: 0, span: sp() },
            StructFieldDef { name: f_c, ty: TypeId::U16, offset_bytes: 5, slot_index: 1, span: sp() },
            StructFieldDef { name: f_d, ty: TypeId::U8, offset_bytes: 7, slot_index: 1, span: sp() },
        ],
        size_bytes: 8,
        align_bytes: 1,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    t.cold.set_repr(ColdReprTarget::Struct(packed_idx), ReprSpec {
            kind: ReprKind::C,
            packed: Some(1),
            align: None,
            int_repr: None,
        });
    let packed_ty = TypeId::struct_type(packed_idx as u32);

    let f_i = t.symbols.intern("i");
    let f_f = t.symbols.intern("f");
    let f_u = t.symbols.intern("u");
    let union_sym = t.symbols.intern("Pun");
    let union_idx = t.cold.unions.len();
    t.cold.push_union(UnionDef {
        name: union_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_i, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_f, ty: TypeId::F32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_u, ty: TypeId::U8, offset_bytes: 0, slot_index: 0, span: sp() },
        ],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        repr: ReprSpec::of(ReprKind::C),
        span: sp(),
    });
    let union_ty = TypeId::union_type(union_idx as u32);

    let arr_u16_3 = TypeId::array_of(TypeId::U16, 3);
    let raw_ptr_ty = TypeId::raw_ptr_of(TypeId::I32, false);

    // Compile-time SizeOf/AlignOf folding
    let sz_packed = t.pod.push_expr(ExprView::SizeOf(packed_ty), sp());
    let al_packed = t.pod.push_expr(ExprView::AlignOf(packed_ty), sp());
    let sz_union = t.pod.push_expr(ExprView::SizeOf(union_ty), sp());
    let sz_arr = t.pod.push_expr(ExprView::SizeOf(arr_u16_3), sp());
    let al_arr = t.pod.push_expr(ExprView::AlignOf(arr_u16_3), sp());
    let sz_ptr = t.pod.push_expr(ExprView::SizeOf(raw_ptr_ty), sp());

    let lit_neg5 = t.pod.push_expr(ExprView::IntLit(-5), sp());
    let lit_b = t.pod.push_expr(ExprView::IntLit(0x1234_5678), sp());
    let lit_c = t.pod.push_expr(ExprView::IntLit(0x0102), sp());
    let lit_d = t.pod.push_expr(ExprView::IntLit(250), sp());
    let (pl, pll) = t.pod.push_expr_list(&[lit_neg5, lit_b, lit_c, lit_d]);
    let p_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: packed_sym,
            list_start: pl,
            list_len: pll,
        },
        sp(),
    );

    let p_sym = t.symbols.intern("p");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let p_a = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_a }, sp());
    let p_b = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_b }, sp());
    let p_c = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_c }, sp());
    let p_d = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_d }, sp());

    let lit_neg10 = t.pod.push_expr(ExprView::IntLit(-10), sp());
    let lit_100 = t.pod.push_expr(ExprView::IntLit(100), sp());

    // UnionInit zero-init test + float/int type-punning
    let lit_255 = t.pod.push_expr(ExprView::IntLit(255), sp());
    let u_zero_init = t.pod.push_expr(
        ExprView::UnionInit {
            union_name: union_sym,
            field: f_u,
            value: lit_255,
        },
        sp(),
    );
    let u_sym = t.symbols.intern("u");
    let u_var = t.pod.push_expr(ExprView::Var(u_sym), sp());
    let u_i = t.pod.push_expr(ExprView::FieldAccess { base: u_var, field: f_i }, sp());
    let pool_2_5 = t.cold.intern_const64(Const64Kind::Float, (2.5f32).to_bits() as u64);
    let lit_2_5 = t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx: pool_2_5,
        },
        sp(),
    );
    let u_unsafe_read = t.pod.push_expr(ExprView::UnsafeBlock(u_i), sp());

    let lit_0x40200000 = t.pod.push_expr(ExprView::IntLit(0x4020_0000), sp());
    let check_pun = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: u_unsafe_read,
            rhs: lit_0x40200000,
        },
        sp(),
    );
    let pun_bonus = t.pod.push_expr(
        ExprView::If {
            cond: check_pun,
            then_expr: lit_100,
            else_expr: lit_neg10,
            has_else: true,
        },
        sp(),
    );
    let sum_meta = [sz_packed, al_packed, sz_union, sz_arr, al_arr, sz_ptr];
    let mut acc = t.pod.push_expr(ExprView::IntLit(0), sp());
    for e in sum_meta {
        acc = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc,
                rhs: e,
            },
            sp(),
        );
    }
    let b_ok = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: p_b,
            rhs: lit_b,
        },
        sp(),
    );
    let lit_1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let lit_0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let b_bonus = t.pod.push_expr(
        ExprView::If {
            cond: b_ok,
            then_expr: lit_1,
            else_expr: lit_0,
            has_else: true,
        },
        sp(),
    );
    let before_mut_sym = t.symbols.intern("before_mut");
    let before_mut_expr = {
        let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: p_a, rhs: p_d }, sp());
        let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: p_c }, sp());
        t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s2, rhs: b_bonus }, sp())
    };
    let u_first_sym = t.symbols.intern("u_first");
    let before_mut_var = t.pod.push_expr(ExprView::Var(before_mut_sym), sp());
    let u_first_var = t.pod.push_expr(ExprView::Var(u_first_sym), sp());

    let mut total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc, rhs: before_mut_var }, sp());
    total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: total, rhs: p_a }, sp());
    total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: total, rhs: p_b }, sp());
    total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: total, rhs: p_d }, sp());
    total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: total, rhs: u_first_var }, sp());
    total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: total, rhs: pun_bonus }, sp());

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: p_sym, mutable: true, ty: packed_ty, init: p_init }, sp()),
            (StmtView::Let { name: before_mut_sym, mutable: false, ty: TypeId::I32, init: before_mut_expr }, sp()),
            (StmtView::FieldAssign { base: p_sym, field: f_a, value: lit_neg10 }, sp()),
            (StmtView::FieldAssign { base: p_sym, field: f_b, value: lit_100 }, sp()),
            (StmtView::Let { name: u_sym, mutable: true, ty: union_ty, init: u_zero_init }, sp()),
            (StmtView::Let { name: u_first_sym, mutable: false, ty: TypeId::I32, init: u_unsafe_read }, sp()),
            (StmtView::FieldAssign { base: u_sym, field: f_f, value: lit_2_5 }, sp()),
            (StmtView::Return(total), sp()),
        ],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    assert!(m0.functions[0].insts.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 8, .. })));
    assert!(m0.functions[0].insts.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 6, .. })));
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    assert_eq!(r0, 1228);
    assert_eq!(r2, 1228);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}

#[test]
fn test_a2_raw_ptr_arith_deref_noninline_call_and_regalloc_o0_o2() {
    let mut t = AstTable::default();
    let f_tag = t.symbols.intern("tag");
    let f_val = t.symbols.intern("val");
    let pk_sym = t.symbols.intern("SmallPacked");
    let pk_idx = t.structs.len();
    t.structs.push(StructDef {
        name: pk_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_tag, ty: TypeId::I8, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_val, ty: TypeId::I32, offset_bytes: 1, slot_index: 0, span: sp() },
        ],
        size_bytes: 5,
        align_bytes: 1,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    t.cold.set_repr(ColdReprTarget::Struct(pk_idx), ReprSpec {
            kind: ReprKind::C,
            packed: Some(1),
            align: None,
            int_repr: None,
        });
    let pk_ty = TypeId::struct_type(pk_idx as u32);
    let mut_pk_ptr = TypeId::raw_ptr_of(pk_ty, true);
    let const_i32_ptr = TypeId::raw_ptr_of(TypeId::I32, false);

    // Non-inlined (> 36 MIR insts) unsafe helper taking two raw pointers and returning *const i32
    let p_arg = t.symbols.intern("p_arg");
    let arr_ptr_arg = t.symbols.intern("arr_ptr_arg");
    let e_parg = t.pod.push_expr(ExprView::Var(p_arg), sp());
    let e_deref_p = t.pod.push_expr(ExprView::Deref(e_parg), sp());
    let e_p_tag = t.pod.push_expr(ExprView::FieldAccess { base: e_deref_p, field: f_tag }, sp());
    let e_p_val = t.pod.push_expr(ExprView::FieldAccess { base: e_deref_p, field: f_val }, sp());
    let e_neg7 = t.pod.push_expr(ExprView::IntLit(-7), sp());
    let e_77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let e_arr_ptr = t.pod.push_expr(ExprView::Var(arr_ptr_arg), sp());
    let e_i3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let e_ret_ptr = call(&mut t, "ptr::add", &[e_arr_ptr, e_i3]);
    let mut fn_stmts = vec![
        (StmtView::RawDerefAssign { ptr_expr: e_p_tag, value: e_neg7 }, sp()),
        (StmtView::RawDerefAssign { ptr_expr: e_p_val, value: e_77 }, sp()),
    ];
    let acc_sym = t.symbols.intern("pad_acc");
    let e_0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    fn_stmts.push((StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: e_0 }, sp()));
    for k in 0..15 {
        let e_acc = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let e_k = t.pod.push_expr(ExprView::IntLit(k & 1), sp());
        let e_add = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_acc, rhs: e_k }, sp());
        fn_stmts.push((StmtView::Assign { target: acc_sym, value: e_add }, sp()));
    }
    fn_stmts.push((StmtView::Return(e_ret_ptr), sp()));
    let helper_idx = t.functions.len();
    push_fn(
        &mut t,
        "mutate_and_advance",
        vec![(p_arg, mut_pk_ptr, None), (arr_ptr_arg, const_i32_ptr, None)],
        const_i32_ptr,
        fn_stmts,
    );
    t.cold.set_fn_attr(helper_idx, FnColdAttr::Unsafe(true));

    let null_p = call(&mut t, "core::ptr::null", &[]);
    let null_is_null = call(&mut t, "ptr::is_null", &[null_p]);

    let pk_var_sym = t.symbols.intern("pk");
    let lit_9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let lit_12 = t.pod.push_expr(ExprView::IntLit(12), sp());
    let (pkl, pkll) = t.pod.push_expr_list(&[lit_9, lit_12]);
    let pk_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: pk_sym,
            list_start: pkl,
            list_len: pkll,
        },
        sp(),
    );
    let pk_var = t.pod.push_expr(ExprView::Var(pk_var_sym), sp());
    let raw_pk = t.pod.push_expr(
        ExprView::RawAddrOf {
            is_mut: true,
            target: pk_var,
        },
        sp(),
    );

    let arr_sym = t.symbols.intern("arr");
    let lit_10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let lit_20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let lit_30 = t.pod.push_expr(ExprView::IntLit(30), sp());
    let lit_40 = t.pod.push_expr(ExprView::IntLit(40), sp());
    let (al, all) = t.pod.push_expr_list(&[lit_10, lit_20, lit_30, lit_40]);
    let arr_init = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: al,
            list_len: all,
        },
        sp(),
    );
    let arr_0 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: e_0 }, sp());
    let p_arr_sym = t.symbols.intern("p_arr");
    let raw_arr0 = t.pod.push_expr(
        ExprView::RawAddrOf {
            is_mut: false,
            target: arr_0,
        },
        sp(),
    );
    let p_arr_var = t.pod.push_expr(ExprView::Var(p_arr_sym), sp());
    let nonnull_is_null = call(&mut t, "ptr::is_null", &[p_arr_var]);

    let lit_1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let lit_2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let p_arr_1 = call(&mut t, "ptr::add", &[p_arr_var, lit_1]);
    let p_addr_0 = t.pod.push_expr(ExprView::Cast { expr: p_arr_var, ty: TypeId::USIZE }, sp());
    let p_addr_1 = t.pod.push_expr(ExprView::Cast { expr: p_arr_1, ty: TypeId::USIZE }, sp());
    let stride_diff = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: p_addr_1,
            rhs: p_addr_0,
        },
        sp(),
    );
    let p_roundtrip = t.pod.push_expr(
        ExprView::Cast {
            expr: p_addr_1,
            ty: const_i32_ptr,
        },
        sp(),
    );
    let val_at_1 = t.pod.push_expr(ExprView::Deref(p_roundtrip), sp());

    let p_end_sym = t.symbols.intern("p_end");
    let call_helper = call(&mut t, "mutate_and_advance", &[raw_pk, p_arr_var]);
    let p_end_var = t.pod.push_expr(ExprView::Var(p_end_sym), sp());
    let p_end_sub1 = call(&mut t, "ptr::sub", &[p_end_var, lit_1]);
    let val_at_3 = t.pod.push_expr(ExprView::Deref(p_end_var), sp());
    let val_at_2 = t.pod.push_expr(ExprView::Deref(p_end_sub1), sp());

    let pk_tag = t.pod.push_expr(ExprView::FieldAccess { base: pk_var, field: f_tag }, sp());
    let pk_val = t.pod.push_expr(ExprView::FieldAccess { base: pk_var, field: f_val }, sp());

    let null_bonus = t.pod.push_expr(
        ExprView::If {
            cond: null_is_null,
            then_expr: lit_1,
            else_expr: e_0,
            has_else: true,
        },
        sp(),
    );
    let nonnull_bonus = t.pod.push_expr(
        ExprView::If {
            cond: nonnull_is_null,
            then_expr: e_0,
            else_expr: lit_2,
            has_else: true,
        },
        sp(),
    );

    let unsafe_terms = [
        null_bonus,
        nonnull_bonus,
        stride_diff,
        val_at_1,
        val_at_2,
        val_at_3,
        pk_tag,
        pk_val,
    ];
    let mut sum_expr = e_0;
    for term in unsafe_terms {
        sum_expr = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: sum_expr,
                rhs: term,
            },
            sp(),
        );
    }

    let (ub_ss, ub_sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: p_arr_sym, mutable: false, ty: const_i32_ptr, init: raw_arr0 }, sp()),
        (StmtView::Let { name: p_end_sym, mutable: false, ty: const_i32_ptr, init: call_helper }, sp()),
    ]);
    let inner_blk = t.pod.push_expr(
        ExprView::Block {
            stmt_start: ub_ss,
            stmt_len: ub_sl as u16,
            tail: sum_expr,
        },
        sp(),
    );
    let unsafe_res = t.pod.push_expr(ExprView::UnsafeBlock(inner_blk), sp());

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: pk_var_sym, mutable: true, ty: pk_ty, init: pk_init }, sp()),
            (StmtView::Let { name: arr_sym, mutable: true, ty: TypeId::array_i32(4), init: arr_init }, sp()),
            (StmtView::Return(unsafe_res), sp()),
        ],
    );

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    for mf in &m2.functions {
        let alloc = LinearScanRegAlloc::allocate(&mf.insts, IsaKind::X86_64);
        assert!(alloc.locations.len() + alloc.fp_locations.len() >= 1);
    }
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0");
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2");
    assert_eq!(r0, 167);
    assert_eq!(r2, 167);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
}

#[test]
fn test_a2_mir_opt_and_regalloc_preserves_ptr_float_byte_ops() {
    let raw = vec![
        MirInst::LoadImm { dst: 1, imm: -2 },
        MirInst::LoadImm { dst: 2, imm: 5 },
        MirInst::PtrOp(MirPtrOp::StackStoreBytes {
            base_slot: 0,
            byte_offset: 1,
            src: 1,
            width_bytes: 1,
        }),
        MirInst::PtrOp(MirPtrOp::StackLoadBytes {
            dst: 3,
            base_slot: 0,
            byte_offset: 1,
            width_bytes: 1,
            signed: true,
        }),
        MirInst::PtrOp(MirPtrOp::AddrOfSlot {
            ptr_slot: 2,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        }),
        MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
            dst_ptr_slot: 4,
            src_ptr_slot: 2,
        }),
        MirInst::PtrOp(MirPtrOp::OffsetBytes {
            spec_idx: 0,
            index_reg: 1,
            has_index: true,
        }),
        MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: 4,
            ptr_slot: 6,
            byte_offset: 0,
            width_bytes: 1,
            signed: true,
        }),
        MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot: 6,
            byte_offset: 1,
            src: 2,
            width_bytes: 2,
        }),
        MirInst::FloatOp(crate::mir::MirFloatOp::LoadConst {
            dst: 10,
            pool_idx: 0,
            is_f64: true,
        }),
        MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
            ptr_slot: 4,
            byte_offset: 4,
            src: 10,
            is_f64: true,
        }),
        MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
            dst: 11,
            ptr_slot: 4,
            byte_offset: 4,
            is_f64: true,
        }),
        MirInst::FloatOp(crate::mir::MirFloatOp::Cvt {
            kind: crate::mir::FloatCvtKind::F64ToI32,
            dst: 5,
            src: 11,
        }),
        MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: 6,
            ptr_slot: 4,
        }),
        MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: 8,
            addr_reg: 6,
        }),
        MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: 7,
            ptr_slot: 8,
            byte_offset: 2,
            width_bytes: 2,
            signed: false,
        }),
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 8,
            lhs: 3,
            rhs: 4,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 9,
            lhs: 8,
            rhs: 5,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 12,
            lhs: 9,
            rhs: 7,
        },
        MirInst::Ret { src: 12 },
    ];
    let ptr_offsets = vec![crate::mir::MirPtrOffsetSpec {
        dst_ptr_slot: 6,
        src_ptr_slot: 4,
        static_bytes: 3,
        elem_bytes: 1,
    }];
    let mut fconsts = vec![(10.0f64).to_bits()];
    let (opt, _) = MirOptimizer::optimize_with_pools(&raw, &mut fconsts, &mut [], &mut [], &ptr_offsets);
    assert!(opt.iter().any(|i| matches!(i, MirInst::PtrOp(MirPtrOp::StoreFloatToPtr { .. }))));
    assert!(opt.iter().any(|i| matches!(i, MirInst::PtrOp(MirPtrOp::StoreToPtrBytes { .. }))));
    let reg = LinearScanRegAlloc::allocate(&opt, IsaKind::X86_64);
    assert!(!reg.fp_locations.is_empty());
    assert!(reg.fp_vregs.len() >= 2);
    assert!(!reg.locations.is_empty());

    let make_mod = |insts: Vec<MirInst>| crate::mir::MirModule {
        functions: vec![crate::mir::MirFunction {
            name_sym: crate::core::SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 12,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: fconsts.clone(),
            insts,
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: ptr_offsets.clone(),
            opt_stats: Default::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        }],
        entry_index: 0,
        sym_to_fn: std::collections::HashMap::new(),
        name_to_fn: std::iter::once(("main".to_string(), 0)).collect(), vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    };
    let (r_raw, _) = MirVm::execute(&make_mod(raw), &[]);
    let (r_opt, _) = MirVm::execute(&make_mod(opt), &[]);
    assert_eq!(r_raw, 11);
    assert_eq!(r_opt, 11);
}
