//! Wave B2 unit tests covering tuples, closure environments, `FnAddr`,
//! `CallIndirect`, optimizer/regalloc barriers, and `MirVm` O0/O2 parity.

use crate::core::cold_meta::{Const64Kind};
use crate::core::cold_meta::{
    CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, FnPtrSig, InlineHint, TupleMeta,
};
use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::ir::{CallArgEntry, MirFunction, MirInst, MirModule, MirOptStats};
use crate::mir::{MirLowerer, MirVm};
use std::collections::HashMap;

fn sp() -> Span {
    Span::new(0, 1)
}

fn i32_lit(t: &mut AstTable, v: i32) -> ExprId {
    t.pod.push_expr(ExprView::IntLit(v), sp())
}

fn i64_lit(t: &mut AstTable, v: i64) -> ExprId {
    let pool_idx = t.cold.intern_const64(Const64Kind::Int, v as u64);
    t.pod.push_expr(
        ExprView::Int64Lit {
            is_unsigned: false,
            pool_idx,
        },
        sp(),
    )
}

fn f64_lit(t: &mut AstTable, v: f64) -> ExprId {
    let pool_idx = t.cold.intern_const64(Const64Kind::Float, v.to_bits());
    t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx,
        },
        sp(),
    )
}

fn f32_lit(t: &mut AstTable, v: f32) -> ExprId {
    let pool_idx = t.cold.intern_const64(Const64Kind::Float, v.to_bits() as u64);
    t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx,
        },
        sp(),
    )
}

fn unit_lit(t: &mut AstTable) -> ExprId {
    t.pod.push_expr(
        ExprView::TupleLit {
            list_start: 0,
            list_len: 0,
        },
        sp(),
    )
}

fn str_lit(t: &mut AstTable, s: &str) -> ExprId {
    let sym = t.symbols.intern(s);
    t.pod.push_expr(ExprView::StrLit(sym), sp())
}

fn var_expr(t: &mut AstTable, name: &str) -> ExprId {
    let sym = t.symbols.intern(name);
    t.pod.push_expr(ExprView::Var(sym), sp())
}

fn bin_expr(t: &mut AstTable, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    t.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp())
}

fn field_expr(t: &mut AstTable, base: ExprId, field: &str) -> ExprId {
    let fsym = t.symbols.intern(field);
    t.pod.push_expr(ExprView::FieldAccess { base, field: fsym }, sp())
}

fn tuple_lit(t: &mut AstTable, elems: &[ExprId]) -> ExprId {
    let (list_start, list_len) = t.pod.push_expr_list(elems);
    t.pod.push_expr(
        ExprView::TupleLit {
            list_start,
            list_len,
        },
        sp(),
    )
}

fn call_expr(t: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
    let sym = t.symbols.intern(callee);
    let (list_start, arg_count) = t.pod.push_expr_list(args);
    t.pod.push_expr(
        ExprView::Call {
            callee: sym,
            list_start,
            arg_count,
        },
        sp(),
    )
}

fn fn_ptr_call(t: &mut AstTable, fn_expr: ExprId, args: &[ExprId]) -> ExprId {
    let (list_start, arg_count) = t.pod.push_expr_list(args);
    t.pod.push_expr(
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        },
        sp(),
    )
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(&str, TypeId, Option<BorrowKind>)>,
    return_ty: TypeId,
    stmts: Vec<(StmtView, Span)>,
) {
    let (stmt_start, stmt_len) = t.pod.push_stmts(&stmts);
    let fn_idx = t.functions.len();
    let p_borrows: Vec<_> = params.iter().map(|p| p.2).collect();
    let p_muts: Vec<_> = params
        .iter()
        .map(|p| p.2 == Some(BorrowKind::Mutable))
        .collect();
    let p_pairs: Vec<_> = params
        .into_iter()
        .map(|(nm, ty, _)| (t.symbols.intern(nm), ty))
        .collect();
    t.functions.push(FunctionDef {
        name: t.symbols.intern(name),
        name_span: sp(),
        params: p_pairs,
        return_ty,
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

fn run_o0_o2_checked(t: &AstTable, expected: i32) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(t, opt);
        let (ret, _stdout, audit) =
            MirVm::execute_audited(&mir, &[]).expect("MirVm execution should succeed");
        assert_eq!(ret, expected, "unexpected return value at {:?}", opt);
        assert_eq!(
            audit.live_allocs, 0,
            "heap leak detected at {:?}: {:?}",
            opt, audit
        );
        assert_eq!(
            audit.double_frees, 0,
            "double free detected at {:?}: {:?}",
            opt, audit
        );
        assert_eq!(
            audit.use_after_frees, 0,
            "use after free detected at {:?}: {:?}",
            opt, audit
        );
    }
}

fn make_mir_fn(
    name: &str,
    sym: SymbolId,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: sym,
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees,
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool,
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: InlineHint::default(),
        is_cold: false,
        c_abi_sig_idx: None,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    }
}

#[test]
fn test_b2_tuple_layout_copy_zst_nested_and_drop_o0_o2_parity() {
    let mut t = AstTable::default();
    let inner_tup_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::U8, TypeId::I32],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: true,
        span: sp(),
    });
    let nested_tup_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::UNIT, inner_tup_ty, TypeId::I64],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: true,
        span: sp(),
    });
    let drop_tup_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::STRING, TypeId::I32],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: false,
        span: sp(),
    });

    // Helper: sum_nested(((), (u8, i32), i64)) -> i32
    let p_expr = var_expr(&mut t, "t");
    let f_inner = field_expr(&mut t, p_expr, "_1");
    let f_u8 = field_expr(&mut t, f_inner, "_0");
    let f_u8_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: f_u8,
            ty: TypeId::I32,
        },
        sp(),
    );
    let f_inner2 = field_expr(&mut t, p_expr, "_1");
    let f_i32 = field_expr(&mut t, f_inner2, "_1");
    let f_i64 = field_expr(&mut t, p_expr, "_2");
    let f_i64_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: f_i64,
            ty: TypeId::I32,
        },
        sp(),
    );
    let sum1 = bin_expr(&mut t, BinaryOp::Add, f_u8_i32, f_i32);
    let sum2 = bin_expr(&mut t, BinaryOp::Add, sum1, f_i64_i32);
    push_fn(
        &mut t,
        "sum_nested",
        vec![("t", nested_tup_ty, None)],
        TypeId::I32,
        vec![(StmtView::Return(sum2), sp())],
    );

    // Helper: make_drop_tuple(n: i32) -> (String, i32)
    let hello = str_lit(&mut t, "hello");
    let s_from = call_expr(&mut t, "String::from", &[hello]);
    let n_var = var_expr(&mut t, "n");
    let dt = tuple_lit(&mut t, &[s_from, n_var]);
    push_fn(
        &mut t,
        "make_drop_tuple",
        vec![("n", TypeId::I32, None)],
        drop_tup_ty,
        vec![(StmtView::Return(dt), sp())],
    );

    // main: build nested Copy tuple + drop tuple, extract second field so String is auto-dropped
    let u_lit = unit_lit(&mut t);
    let a7 = i32_lit(&mut t, 7);
    let a_lit = t.pod.push_expr(
        ExprView::Cast {
            expr: a7,
            ty: TypeId::U8,
        },
        sp(),
    );
    let b_lit = i32_lit(&mut t, 20);
    let inner_e = tuple_lit(&mut t, &[a_lit, b_lit]);
    let c_lit = i64_lit(&mut t, 15);
    let outer_e = tuple_lit(&mut t, &[u_lit, inner_e, c_lit]);

    let outer_sym = t.symbols.intern("outer");
    let outer_ref = var_expr(&mut t, "outer");
    let nested_call = call_expr(&mut t, "sum_nested", &[outer_ref]);
    let ncall_sym = t.symbols.intern("s1");

    let mk_arg = i32_lit(&mut t, 5);
    let mk_call = call_expr(&mut t, "make_drop_tuple", &[mk_arg]);
    let d_sym = t.symbols.intern("dt");
    let d_ref = var_expr(&mut t, "dt");
    let d_num = field_expr(&mut t, d_ref, "_1");

    let s1_ref = var_expr(&mut t, "s1");
    let total = bin_expr(&mut t, BinaryOp::Add, s1_ref, d_num);

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: outer_sym,
                    ty: nested_tup_ty,
                    init: outer_e,
                    mutable: true,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: ncall_sym,
                    ty: TypeId::I32,
                    init: nested_call,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: d_sym,
                    ty: drop_tup_ty,
                    init: mk_call,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Return(total), sp()),
        ],
    );

    run_o0_o2_checked(&t, 47);
}

#[test]
fn test_b2_closure_env_init_and_zero_capture_fn_ptr_coercion_o0_o2() {
    let mut t = AstTable::default();
    let env_name = t.symbols.intern("__ClosureEnv_0");
    let f_owned = t.symbols.intern("cap_str");
    let f_val = t.symbols.intern("cap_val");
    let env_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: env_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f_owned,
                ty: TypeId::STRING,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f_val,
                ty: TypeId::I32,
                offset_bytes: 16,
                slot_index: 4,
                span: sp(),
            },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    let env_struct_ty = TypeId::struct_type(env_sidx as u32);

    // Function: __closure_call_0(env: &__ClosureEnv_0, x: i32) -> i32
    let env_ref = var_expr(&mut t, "env");
    let cap_str_e = field_expr(&mut t, env_ref, "cap_str");
    let slen = call_expr(&mut t, "String::len", &[cap_str_e]);
    let cap_val_e = field_expr(&mut t, env_ref, "cap_val");
    let x_e = var_expr(&mut t, "x");
    let a1 = bin_expr(&mut t, BinaryOp::Add, slen, cap_val_e);
    let a2 = bin_expr(&mut t, BinaryOp::Add, a1, x_e);
    push_fn(
        &mut t,
        "__closure_call_0",
        vec![
            ("env", env_struct_ty, Some(BorrowKind::Shared)),
            ("x", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![(StmtView::Return(a2), sp())],
    );

    let (c0_idx, c0_ty) = t.cold.push_closure(ClosureMeta {
        closure_idx: 0,
        env_struct_idx: Some(env_sidx),
        env_struct_name: env_name,
        fn_kind: ClosureFnKind::Fn,
        is_move: true,
        is_copy: false,
        param_names: vec![t.symbols.intern("x")],
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        captures: vec![
            ClosureCaptureSpec {
                name: f_owned,
                ty: TypeId::STRING,
                mode: CaptureMode::ByMove,
                field_idx: 0,
                span: sp(),
            },
            ClosureCaptureSpec {
                name: f_val,
                ty: TypeId::I32,
                mode: CaptureMode::ByMove,
                field_idx: 1,
                span: sp(),
            },
        ],
        call_fn_name: t.symbols.intern("__closure_call_0"),
        call_mut_fn_name: SymbolId::NONE,
        call_once_fn_name: SymbolId::NONE,
        fn_ptr_adapter_name: SymbolId::NONE,
        span: sp(),
    });

    // Zero-capture closure -> fn(i32) -> i32 adapter
    let x_p = var_expr(&mut t, "x");
    let k10 = i32_lit(&mut t, 10);
    let mul = bin_expr(&mut t, BinaryOp::Mul, x_p, k10);
    push_fn(
        &mut t,
        "__closure_fnptr_1",
        vec![("x", TypeId::I32, None)],
        TypeId::I32,
        vec![(StmtView::Return(mul), sp())],
    );
    let fn_i32_i32_ty = t.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_unsafe: false,
        hrtb_lifetimes: vec![],
        span: sp(),
    });
    let (c1_idx, _c1_ty) = t.cold.push_closure(ClosureMeta {
        closure_idx: 1,
        env_struct_idx: None,
        env_struct_name: SymbolId::NONE,
        fn_kind: ClosureFnKind::Fn,
        is_move: false,
        is_copy: true,
        param_names: vec![t.symbols.intern("x")],
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        captures: vec![],
        call_fn_name: SymbolId::NONE,
        call_mut_fn_name: SymbolId::NONE,
        call_once_fn_name: SymbolId::NONE,
        fn_ptr_adapter_name: t.symbols.intern("__closure_fnptr_1"),
        span: sp(),
    });

    let msg_lit = str_lit(&mut t, "abcd"); // len = 4
    let msg_str = call_expr(&mut t, "String::from", &[msg_lit]);
    let cval = i32_lit(&mut t, 11);
    let (env_ls, env_ll) = t.pod.push_expr_list(&[msg_str, cval]);
    let env_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: env_name,
            list_start: env_ls,
            list_len: env_ll,
        },
        sp(),
    );
    let clo0_expr = t.pod.push_expr(
        ExprView::Closure {
            closure_idx: c0_idx,
            env_init,
            is_move: true,
        },
        sp(),
    );
    let clo1_raw = t.pod.push_expr(
        ExprView::Closure {
            closure_idx: c1_idx,
            env_init: ExprId::NONE,
            is_move: false,
        },
        sp(),
    );
    let clo1_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: clo1_raw,
            ty: fn_i32_i32_ty,
        },
        sp(),
    );

    let sym_c0 = t.symbols.intern("c0");
    let sym_fp = t.symbols.intern("fp");
    let c0_ref = var_expr(&mut t, "c0");
    let call0_arg = i32_lit(&mut t, 5); // 4 + 11 + 5 = 20
    let call0 = call_expr(&mut t, "__closure_call_0", &[c0_ref, call0_arg]);
    let fp_ref = var_expr(&mut t, "fp");
    let call1_arg = i32_lit(&mut t, 3); // 3 * 10 = 30
    let call1 = fn_ptr_call(&mut t, fp_ref, &[call1_arg]);
    let sum = bin_expr(&mut t, BinaryOp::Add, call0, call1); // 20 + 30 = 50

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: sym_c0,
                    ty: c0_ty,
                    init: clo0_expr,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: sym_fp,
                    ty: fn_i32_i32_ty,
                    init: clo1_cast,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Return(sum), sp()),
        ],
    );

    run_o0_o2_checked(&t, 50);
}

#[test]
fn test_b2_named_fn_ptr_multi_arg_fp_i64_and_sret_o0_o2_parity() {
    let mut t = AstTable::default();
    let pair_tup_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::I64],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: true,
        span: sp(),
    });
    let mixed_sig_ty = t.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![
            TypeId::I32,
            TypeId::I64,
            TypeId::F64,
            TypeId::F32,
            pair_tup_ty,
        ],
        return_ty: TypeId::F64,
        is_unsafe: false,
        hrtb_lifetimes: vec![],
        span: sp(),
    });
    let sret_sig_ty = t.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![TypeId::I32, TypeId::I64],
        return_ty: pair_tup_ty,
        is_unsafe: false,
        hrtb_lifetimes: vec![],
        span: sp(),
    });

    // compute_mix(a: i32, b: i64, c: f64, d: f32, p: (i32, i64)) -> f64
    let a_e = var_expr(&mut t, "a");
    let a_f = t.pod.push_expr(
        ExprView::Cast {
            expr: a_e,
            ty: TypeId::F64,
        },
        sp(),
    );
    let b_e = var_expr(&mut t, "b");
    let b_f = t.pod.push_expr(
        ExprView::Cast {
            expr: b_e,
            ty: TypeId::F64,
        },
        sp(),
    );
    let c_e = var_expr(&mut t, "c");
    let d_e = var_expr(&mut t, "d");
    let d_f = t.pod.push_expr(
        ExprView::Cast {
            expr: d_e,
            ty: TypeId::F64,
        },
        sp(),
    );
    let p_e = var_expr(&mut t, "p");
    let p0 = field_expr(&mut t, p_e, "_0");
    let p0_f = t.pod.push_expr(
        ExprView::Cast {
            expr: p0,
            ty: TypeId::F64,
        },
        sp(),
    );
    let p1 = field_expr(&mut t, p_e, "_1");
    let p1_f = t.pod.push_expr(
        ExprView::Cast {
            expr: p1,
            ty: TypeId::F64,
        },
        sp(),
    );
    let s1 = bin_expr(&mut t, BinaryOp::Add, a_f, b_f);
    let s2 = bin_expr(&mut t, BinaryOp::Add, s1, c_e);
    let s3 = bin_expr(&mut t, BinaryOp::Add, s2, d_f);
    let s4 = bin_expr(&mut t, BinaryOp::Add, s3, p0_f);
    let s5 = bin_expr(&mut t, BinaryOp::Add, s4, p1_f);
    push_fn(
        &mut t,
        "compute_mix",
        vec![
            ("a", TypeId::I32, None),
            ("b", TypeId::I64, None),
            ("c", TypeId::F64, None),
            ("d", TypeId::F32, None),
            ("p", pair_tup_ty, None),
        ],
        TypeId::F64,
        vec![(StmtView::Return(s5), sp())],
    );

    // make_pair(x: i32, y: i64) -> (i32, i64)
    let x_e = var_expr(&mut t, "x");
    let y_e = var_expr(&mut t, "y");
    let ret_pair = tuple_lit(&mut t, &[x_e, y_e]);
    push_fn(
        &mut t,
        "make_pair",
        vec![("x", TypeId::I32, None), ("y", TypeId::I64, None)],
        pair_tup_ty,
        vec![(StmtView::Return(ret_pair), sp())],
    );

    // apply_through_holder(cb: fn(...), mk: fn(...)) -> i32
    let holder_tup_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![mixed_sig_ty, sret_sig_ty],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: true,
        span: sp(),
    });
    let cb_arg = var_expr(&mut t, "cb");
    let mk_arg = var_expr(&mut t, "mk");
    let h_lit = tuple_lit(&mut t, &[cb_arg, mk_arg]);
    let h_sym = t.symbols.intern("holder");
    let h_ref1 = var_expr(&mut t, "holder");
    let mk_from_tup = field_expr(&mut t, h_ref1, "_1");
    let p_x = i32_lit(&mut t, 7);
    let p_y = i64_lit(&mut t, 8);
    let built_pair = fn_ptr_call(&mut t, mk_from_tup, &[p_x, p_y]);

    let h_ref2 = var_expr(&mut t, "holder");
    let cb_from_tup = field_expr(&mut t, h_ref2, "_0");
    let arg_a = i32_lit(&mut t, 10);
    let arg_b = i64_lit(&mut t, 20);
    let arg_c = f64_lit(&mut t, 3.5);
    let arg_d = f32_lit(&mut t, 1.5);
    let fp_res = fn_ptr_call(&mut t, cb_from_tup, &[arg_a, arg_b, arg_c, arg_d, built_pair]);
    let int_res = t.pod.push_expr(
        ExprView::Cast {
            expr: fp_res,
            ty: TypeId::I32,
        },
        sp(),
    ); // 10 + 20 + 3.5 + 1.5 + 7 + 8 = 50
    push_fn(
        &mut t,
        "apply_through_holder",
        vec![("cb", mixed_sig_ty, None), ("mk", sret_sig_ty, None)],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: h_sym,
                    ty: holder_tup_ty,
                    init: h_lit,
                    mutable: false,
                },
                sp(),
            ),
            (StmtView::Return(int_res), sp()),
        ],
    );

    let fn_mix_val = var_expr(&mut t, "compute_mix");
    let fn_mk_val = var_expr(&mut t, "make_pair");
    let app_call = call_expr(&mut t, "apply_through_holder", &[fn_mix_val, fn_mk_val]);
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![(StmtView::Return(app_call), sp())],
    );

    run_o0_o2_checked(&t, 50);
}

#[test]
fn test_b2_mir_vm_tagged_fn_handle_callee_table_and_null_guard() {
    let double_fn = make_mir_fn(
        "helper::double",
        SymbolId(1),
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadParam {
                dst: 0,
                param_idx: 0,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 1,
                lhs: 0,
                rhs: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );

    let main_fn = make_mir_fn(
        "main",
        SymbolId(2),
        2,
        vec!["helper::double".to_string()],
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
        vec![
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::LoadImm { dst: 0, imm: 21 },
            MirInst::CallIndirect {
                dst: 1,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("helper::double".to_string(), 0);
    name_to_fn.insert("main".to_string(), 1);
    let mut sym_to_fn = HashMap::new();
    sym_to_fn.insert(SymbolId(1), 0);
    sym_to_fn.insert(SymbolId(2), 1);

    let module = MirModule { functions: vec![double_fn, main_fn], entry_index: 1, sym_to_fn, name_to_fn, vtables: Vec::new(), extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None };
    let (ret, _, audit) = MirVm::execute_audited(&module, &[]).expect("valid handle");
    assert_eq!(ret, 42);
    assert_eq!(audit.live_allocs, 0);

    // Calling through an uninitialized (untagged) fn pointer slot must record a null deref.
    let bad_main = make_mir_fn(
        "main",
        SymbolId(2),
        2,
        vec!["helper::double".to_string()],
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
        vec![
            MirInst::LoadImm { dst: 0, imm: 21 },
            MirInst::CallIndirect {
                dst: 1,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );
    let mut bad_names = HashMap::new();
    bad_names.insert("main".to_string(), 0);
    let mut bad_syms = HashMap::new();
    bad_syms.insert(SymbolId(2), 0);
    let bad_module = MirModule { functions: vec![bad_main], entry_index: 0, sym_to_fn: bad_syms, name_to_fn: bad_names, vtables: Vec::new(), extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None };
    let err = MirVm::execute_audited(&bad_module, &[]).expect_err("untagged fn ptr must fail");
    assert!(
        err.contains("null pointer dereference"),
        "unexpected error: {}",
        err
    );
}

#[test]
fn test_b2_closure_byref_no_double_free_loop_call_indirect_and_tuple_assign() {
    let mut t = AstTable::default();
    let env_name = t.symbols.intern("__ClosureEnv_mix");
    let f_ref = t.symbols.intern("borrowed_s");
    let f_own = t.symbols.intern("owned_s");
    let env_sidx = t.structs.len();
    t.structs.push(StructDef {
        name: env_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f_ref,
                ty: TypeId::STR,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f_own,
                ty: TypeId::STRING,
                offset_bytes: 16,
                slot_index: 4,
                span: sp(),
            },
        ],
        size_bytes: 32,
        align_bytes: 4,
        total_slots: 8,
        is_copy: false,
        span: sp(),
    });
    let env_struct_ty = TypeId::struct_type(env_sidx as u32);
    let (c_idx, c_ty) = t.cold.push_closure(ClosureMeta {
        closure_idx: 0,
        env_struct_idx: Some(env_sidx),
        env_struct_name: env_name,
        fn_kind: ClosureFnKind::Fn,
        is_move: false,
        is_copy: false,
        param_names: vec![],
        param_types: vec![],
        return_ty: TypeId::I32,
        captures: vec![
            ClosureCaptureSpec {
                name: f_ref,
                ty: TypeId::STR,
                mode: CaptureMode::ByRef,
                field_idx: 0,
                span: sp(),
            },
            ClosureCaptureSpec {
                name: f_own,
                ty: TypeId::STRING,
                mode: CaptureMode::ByMove,
                field_idx: 1,
                span: sp(),
            },
        ],
        call_fn_name: t.symbols.intern("__closure_mix_call"),
        call_mut_fn_name: SymbolId::NONE,
        call_once_fn_name: SymbolId::NONE,
        fn_ptr_adapter_name: SymbolId::NONE,
        span: sp(),
    });

    // __closure_mix_call(env: &__ClosureEnv_mix) -> i32
    let env_r = var_expr(&mut t, "env");
    let b_s = field_expr(&mut t, env_r, "borrowed_s");
    let o_s = field_expr(&mut t, env_r, "owned_s");
    let l1 = call_expr(&mut t, "String::len", &[b_s]);
    let l2 = call_expr(&mut t, "String::len", &[o_s]);
    let lsum = bin_expr(&mut t, BinaryOp::Add, l1, l2);
    push_fn(
        &mut t,
        "__closure_mix_call",
        vec![("env", env_struct_ty, Some(BorrowKind::Shared))],
        TypeId::I32,
        vec![(StmtView::Return(lsum), sp())],
    );

    // step_fn(x: i32) -> i32 { return x + 3; }
    let xp = var_expr(&mut t, "x");
    let three = i32_lit(&mut t, 3);
    let x_plus_3 = bin_expr(&mut t, BinaryOp::Add, xp, three);
    push_fn(
        &mut t,
        "step_fn",
        vec![("x", TypeId::I32, None)],
        TypeId::I32,
        vec![(StmtView::Return(x_plus_3), sp())],
    );

    let step_sig_ty = t.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_unsafe: false,
        hrtb_lifetimes: vec![],
        span: sp(),
    });

    // Tuple (i32, ()) to exercise FieldAssign on value + ZST
    let pair_zst_ty = t.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::UNIT],
        elem_offsets: vec![],
        size_bytes: 0,
        align_bytes: 0,
        is_copy: true,
        span: sp(),
    });

    let outer_lit = str_lit(&mut t, "outer"); // len 5
    let outer_str = call_expr(&mut t, "String::from", &[outer_lit]);
    let outer_sym = t.symbols.intern("outer_s");

    let inner_lit = str_lit(&mut t, "abc"); // len 3
    let inner_str = call_expr(&mut t, "String::from", &[inner_lit]);
    let bor_outer = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: outer_sym,
        },
        sp(),
    );
    let (els, ell) = t.pod.push_expr_list(&[bor_outer, inner_str]);
    let env_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: env_name,
            list_start: els,
            list_len: ell,
        },
        sp(),
    );
    let clo_expr = t.pod.push_expr(
        ExprView::Closure {
            closure_idx: c_idx,
            env_init,
            is_move: false,
        },
        sp(),
    );
    let clo_sym = t.symbols.intern("clo");
    let clo_var = var_expr(&mut t, "clo");
    let clo_val_call = call_expr(&mut t, "__closure_mix_call", &[clo_var]); // 5 + 3 = 8

    let fn_sym = t.symbols.intern("f");
    let step_ref = var_expr(&mut t, "step_fn");
    let acc_sym = t.symbols.intern("acc");
    let acc_init = i32_lit(&mut t, 0);
    let i_sym = t.symbols.intern("i");
    let i_init = i32_lit(&mut t, 0);

    // Loop body: acc = acc + f(i); i = i + 1;
    let i_cond_v = var_expr(&mut t, "i");
    let lim4 = i32_lit(&mut t, 4);
    let cond = bin_expr(&mut t, BinaryOp::Lt, i_cond_v, lim4);
    let f_call_arg = var_expr(&mut t, "i");
    let f_var = var_expr(&mut t, "f");
    let f_res = fn_ptr_call(&mut t, f_var, &[f_call_arg]);
    let acc_v = var_expr(&mut t, "acc");
    let new_acc = bin_expr(&mut t, BinaryOp::Add, acc_v, f_res);
    let i_v = var_expr(&mut t, "i");
    let one = i32_lit(&mut t, 1);
    let new_i = bin_expr(&mut t, BinaryOp::Add, i_v, one);
    let (body_start, body_len) = t.pod.push_stmts(&[
        (
            StmtView::Assign {
                target: acc_sym,
                value: new_acc,
            },
            sp(),
        ),
        (
            StmtView::Assign {
                target: i_sym,
                value: new_i,
            },
            sp(),
        ),
    ]);
    // Sum for i in 0..4 of (i + 3) = 3 + 4 + 5 + 6 = 18

    let tup_sym = t.symbols.intern("pz");
    let t_v0 = i32_lit(&mut t, 1);
    let t_vz = unit_lit(&mut t);
    let tup_init = tuple_lit(&mut t, &[t_v0, t_vz]);
    let upd_val = i32_lit(&mut t, 14);
    let upd_zst = unit_lit(&mut t);
    let f0_sym = t.symbols.intern("_0");
    let f1_sym = t.symbols.intern("_1");
    let pz_var = var_expr(&mut t, "pz");
    let pz_0 = field_expr(&mut t, pz_var, "_0");
    let acc_final = var_expr(&mut t, "acc");
    let sum1 = bin_expr(&mut t, BinaryOp::Add, clo_val_call, acc_final); // 8 + 18 = 26
    let grand = bin_expr(&mut t, BinaryOp::Add, sum1, pz_0); // 26 + 14 = 40

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: outer_sym,
                    ty: TypeId::STRING,
                    init: outer_str,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: clo_sym,
                    ty: c_ty,
                    init: clo_expr,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: fn_sym,
                    ty: step_sig_ty,
                    init: step_ref,
                    mutable: false,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: acc_sym,
                    ty: TypeId::I32,
                    init: acc_init,
                    mutable: true,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: i_sym,
                    ty: TypeId::I32,
                    init: i_init,
                    mutable: true,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond,
                    body_start,
                    body_len: body_len as u32,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: tup_sym,
                    ty: pair_zst_ty,
                    init: tup_init,
                    mutable: true,
                },
                sp(),
            ),
            (
                StmtView::FieldAssign {
                    base: tup_sym,
                    field: f0_sym,
                    value: upd_val,
                },
                sp(),
            ),
            (
                StmtView::FieldAssign {
                    base: tup_sym,
                    field: f1_sym,
                    value: upd_zst,
                },
                sp(),
            ),
            (StmtView::Return(grand), sp()),
        ],
    );

    run_o0_o2_checked(&t, 40);
}
