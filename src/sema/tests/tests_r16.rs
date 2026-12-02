use super::*;
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BorrowKind, Span, SymbolId, TypeId};

fn add_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    ret: TypeId,
    stmts: Vec<(StmtView, Span)>,
) -> usize {
    let sp = Span::new(0, 1);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    let fn_sym = table.symbols.intern(name);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: sp,
        params,
        return_ty: ret,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp,
    });
    idx
}

fn push_result_enum(table: &mut AstTable, name: &str, ok_ty: TypeId, err_ty: TypeId) -> TypeId {
    let sp = Span::new(0, 1);
    let esym = table.symbols.intern(name);
    let ok_s = table.symbols.intern("Ok");
    let err_s = table.symbols.intern("Err");
    let idx = table.enums.len();
    table.enums.push(EnumDef {
        name: esym,
        name_span: sp,
        variants: vec![
            EnumVariantDef {
                name: err_s,
                name_span: sp,
                discriminant: 0,
                payload_types: vec![err_ty],
                span: sp,
            },
            EnumVariantDef {
                name: ok_s,
                name_span: sp,
                discriminant: 1,
                payload_types: vec![ok_ty],
                span: sp,
            },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    TypeId::enum_type(idx as u32)
}

fn push_tuple2_struct(
    table: &mut AstTable,
    name: &str,
    ty_a: TypeId,
    slots_a: u32,
    ty_b: TypeId,
    slots_b: u32,
    is_copy: bool,
) -> TypeId {
    let sp = Span::new(0, 1);
    let sname = table.symbols.intern(name);
    let f0 = table.symbols.intern("_0");
    let f1 = table.symbols.intern("_1");
    let total = (slots_a + slots_b).max(1);
    let idx = table.structs.len();
    table.structs.push(StructDef {
        name: sname,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: f0,
                ty: ty_a,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: f1,
                ty: ty_b,
                offset_bytes: slots_a * 4,
                slot_index: slots_a,
                span: sp,
            },
        ],
        size_bytes: total * 4,
        align_bytes: 4,
        total_slots: total,
        is_copy,
        span: sp,
    });
    TypeId::struct_type(idx as u32)
}

#[test]
fn test_r16_bug1_nested_tuple_and_struct_deref_try_unwrap_match_e0507() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let res_ty = push_result_enum(&mut t, "__Result_String_Str", TypeId::STRING, TypeId::STR);
    let res_sym = t.symbols.intern("__Result_String_Str");
    let ok_s = t.symbols.intern("Ok");
    let err_s = t.symbols.intern("Err");

    let inner_tup_ty = push_tuple2_struct(&mut t, "__Tuple2_i32_Res", TypeId::I32, 1, res_ty, 5, false);
    let outer_tup_ty =
        push_tuple2_struct(&mut t, "__Tuple2_Inner_i32", inner_tup_ty, 6, TypeId::I32, 1, false);
    let lv3_tup_ty =
        push_tuple2_struct(&mut t, "__Tuple2_Outer_i32", outer_tup_ty, 7, TypeId::I32, 1, false);

    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let inner_tup_s = t.symbols.intern("__Tuple2_i32_Res");
    let outer_tup_s = t.symbols.intern("__Tuple2_Inner_i32");
    let lv3_tup_s = t.symbols.intern("__Tuple2_Outer_i32");

    // User structs: Outer { inner: Inner { r: &Result<String, &str> }, tag: i32 }
    let inner_st_s = t.symbols.intern("Inner");
    let outer_st_s = t.symbols.intern("Outer");
    let r_fld_s = t.symbols.intern("r");
    let inner_fld_s = t.symbols.intern("inner");
    let tag_fld_s = t.symbols.intern("tag");
    let inner_st_idx = t.structs.len();
    t.structs.push(StructDef {
        name: inner_st_s,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: r_fld_s,
            ty: res_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    t.set_struct_field_borrows(inner_st_idx, vec![Some(BorrowKind::Shared)]);
    let inner_st_ty = TypeId::struct_type(inner_st_idx as u32);
    let outer_st_idx = t.structs.len();
    t.structs.push(StructDef {
        name: outer_st_s,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: inner_fld_s,
                ty: inner_st_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: tag_fld_s,
                ty: TypeId::I32,
                offset_bytes: 20,
                slot_index: 5,
                span: sp,
            },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let outer_st_ty = TypeId::struct_type(outer_st_idx as u32);

    let r_sym = t.symbols.intern("r");
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp);
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let three = t.pod.push_expr(ExprView::IntLit(3), sp);

    // 1-step nested tuple: let t1 = ((1, r), 2); (*t1.0.1)?;
    let t1_s = t.symbols.intern("t1");
    let inner_lit = {
        let (ls, ll) = t.pod.push_expr_list(&[one, r_var]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: inner_tup_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let t1_init = {
        let (ls, ll) = t.pod.push_expr_list(&[inner_lit, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_tup_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let t1_0_1 = {
        let v = t.pod.push_expr(ExprView::Var(t1_s), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: v, field: f0 }, sp);
        t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp)
    };
    let d1 = t.pod.push_expr(ExprView::Deref(t1_0_1), sp);
    let try_t1 = t.pod.push_expr(ExprView::Try(d1), sp);

    // 2-step nested tuple: let in2 = (1, r); let t2 = (in2, 2); (*t2.0.1)?; and match *t2.0.1
    let in2_s = t.symbols.intern("in2");
    let t2_s = t.symbols.intern("t2");
    let in2_var = t.pod.push_expr(ExprView::Var(in2_s), sp);
    let t2_init = {
        let (ls, ll) = t.pod.push_expr_list(&[in2_var, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_tup_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let t2_0_1 = {
        let v = t.pod.push_expr(ExprView::Var(t2_s), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: v, field: f0 }, sp);
        t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp)
    };
    let deref_t2 = t.pod.push_expr(ExprView::Deref(t2_0_1), sp);
    let try_t2 = t.pod.push_expr(ExprView::Try(deref_t2), sp);
    let bind_s = t.symbols.intern("s_bind");
    let bind_var = t.pod.push_expr(ExprView::Var(bind_s), sp);
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let mut b_arr = [SymbolId::NONE; 8];
    b_arr[0] = bind_s;
    let arms = [
        MatchArm {
            enum_name: res_sym,
            variant_name: ok_s,
            is_wildcard: false,
            bindings: b_arr,
            binding_count: 1,
            body: bind_var,
            span: sp,
        },
        MatchArm {
            enum_name: res_sym,
            variant_name: err_s,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: zero,
            span: sp,
        },
    ];
    let (mas, mac) = t.pod.push_match_arms(&arms);
    let match_t2 = t.pod.push_expr(
        ExprView::Match {
            scrutinee: deref_t2,
            arm_start: mas,
            arm_count: mac,
        },
        sp,
    );

    // 3-level nested tuple: let t3 = (t2, 3); (*t3.0.0.1)?;
    let t3_s = t.symbols.intern("t3");
    let t2_var = t.pod.push_expr(ExprView::Var(t2_s), sp);
    let t3_init = {
        let (ls, ll) = t.pod.push_expr_list(&[t2_var, three]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: lv3_tup_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let t3_0_0_1 = {
        let v = t.pod.push_expr(ExprView::Var(t3_s), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: v, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f0 }, sp);
        t.pod.push_expr(ExprView::FieldAccess { base: b, field: f1 }, sp)
    };
    let d3 = t.pod.push_expr(ExprView::Deref(t3_0_0_1), sp);
    let try_t3 = t.pod.push_expr(ExprView::Try(d3), sp);

    // Nested struct: let o = Outer { inner: Inner { r }, tag: 1 }; (*o.inner.r)?;
    let o_s = t.symbols.intern("o");
    let inner_st_init = {
        let (ls, ll) = t.pod.push_expr_list(&[r_var]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: inner_st_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let outer_st_init = {
        let (ls, ll) = t.pod.push_expr_list(&[inner_st_init, one]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_st_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let o_inner_r = {
        let v = t.pod.push_expr(ExprView::Var(o_s), sp);
        let a = t.pod.push_expr(
            ExprView::FieldAccess {
                base: v,
                field: inner_fld_s,
            },
            sp,
        );
        t.pod.push_expr(
            ExprView::FieldAccess {
                base: a,
                field: r_fld_s,
            },
            sp,
        )
    };
    let do_r = t.pod.push_expr(ExprView::Deref(o_inner_r), sp);
    let try_o = t.pod.push_expr(ExprView::Try(do_r), sp);

    // Extracted sub-tuple alias: let sub = t2.0; (*sub.1)?;
    let sub_s = t.symbols.intern("sub");
    let t2_0 = {
        let v = t.pod.push_expr(ExprView::Var(t2_s), sp);
        t.pod.push_expr(ExprView::FieldAccess { base: v, field: f0 }, sp)
    };
    let sub_1 = {
        let v = t.pod.push_expr(ExprView::Var(sub_s), sp);
        t.pod.push_expr(ExprView::FieldAccess { base: v, field: f1 }, sp)
    };
    let d_sub = t.pod.push_expr(ExprView::Deref(sub_1), sp);
    let try_sub = t.pod.push_expr(ExprView::Try(d_sub), sp);

    let f0_idx = add_fn(
        &mut t,
        "test_nested_refs",
        vec![(r_sym, res_ty)],
        res_ty,
        vec![
            (StmtView::Let { name: t1_s, mutable: false, ty: outer_tup_ty, init: t1_init }, sp),
            (StmtView::Expr(try_t1), sp),
            (StmtView::Let { name: in2_s, mutable: false, ty: inner_tup_ty, init: inner_lit }, sp),
            (StmtView::Let { name: t2_s, mutable: false, ty: outer_tup_ty, init: t2_init }, sp),
            (StmtView::Expr(try_t2), sp),
            (StmtView::Expr(match_t2), sp),
            (StmtView::Let { name: t3_s, mutable: false, ty: lv3_tup_ty, init: t3_init }, sp),
            (StmtView::Expr(try_t3), sp),
            (StmtView::Let { name: o_s, mutable: false, ty: outer_st_ty, init: outer_st_init }, sp),
            (StmtView::Expr(try_o), sp),
            (StmtView::Let { name: sub_s, mutable: false, ty: TypeId::UNKNOWN, init: t2_0 }, sp),
            (StmtView::Return(try_sub), sp),
        ],
    );
    t.set_fn_param_borrows(f0_idx, vec![Some(BorrowKind::Shared)]);

    // Parameter-passed Outer (no local StructInit): must still emit E0507 via struct_field_borrows
    let op_s = t.symbols.intern("op");
    let op_inner_r = {
        let v = t.pod.push_expr(ExprView::Var(op_s), sp);
        let a = t.pod.push_expr(
            ExprView::FieldAccess {
                base: v,
                field: inner_fld_s,
            },
            sp,
        );
        t.pod.push_expr(
            ExprView::FieldAccess {
                base: a,
                field: r_fld_s,
            },
            sp,
        )
    };
    let d_op = t.pod.push_expr(ExprView::Deref(op_inner_r), sp);
    let try_op = t.pod.push_expr(ExprView::Try(d_op), sp);
    add_fn(
        &mut t,
        "test_param_outer",
        vec![(op_s, outer_st_ty)],
        res_ty,
        vec![(StmtView::Return(try_op), sp)],
    );

    let rep = SemaAnalyzer::analyze(&t);
    let e0507_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    assert_eq!(e0507_cnt, 7, "expected 7 E0507 errors, got {:?}", rep.diagnostics);
}

#[test]
fn test_r16_bug2_nested_tuple_and_struct_shared_mut_e0596_and_mut_controls() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let vec_str_ty = TypeId::vec_of(TypeId::STRING);

    let inner_v_ty =
        push_tuple2_struct(&mut t, "__Tuple2_i32_VecStr", TypeId::I32, 1, vec_str_ty, 4, false);
    let outer_v_ty =
        push_tuple2_struct(&mut t, "__Tuple2_InnerV_i32", inner_v_ty, 5, TypeId::I32, 1, false);
    let inner_s_ty =
        push_tuple2_struct(&mut t, "__Tuple2_i32_StrOwned", TypeId::I32, 1, TypeId::STRING, 4, false);
    let outer_s_ty =
        push_tuple2_struct(&mut t, "__Tuple2_InnerS_i32", inner_s_ty, 5, TypeId::I32, 1, false);

    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let inner_v_st = t.symbols.intern("__Tuple2_i32_VecStr");
    let outer_v_st = t.symbols.intern("__Tuple2_InnerV_i32");
    let inner_s_st = t.symbols.intern("__Tuple2_i32_StrOwned");
    let outer_s_st = t.symbols.intern("__Tuple2_InnerS_i32");

    // User struct OuterV { inner: InnerV { v: &Vec<String> } }
    let iv_s = t.symbols.intern("InnerV");
    let ov_s = t.symbols.intern("OuterV");
    let v_fld = t.symbols.intern("v");
    let in_fld = t.symbols.intern("inner");
    let iv_idx = t.structs.len();
    t.structs.push(StructDef {
        name: iv_s,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: v_fld,
            ty: vec_str_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    t.set_struct_field_borrows(iv_idx, vec![Some(BorrowKind::Shared)]);
    let iv_ty = TypeId::struct_type(iv_idx as u32);
    let ov_idx = t.structs.len();
    t.structs.push(StructDef {
        name: ov_s,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: in_fld,
            ty: iv_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    let ov_ty = TypeId::struct_type(ov_idx as u32);

    let v_sym = t.symbols.intern("v");
    let s_sym = t.symbols.intern("s");
    let v_new = t.pod.push_expr(
        ExprView::Call {
            callee: t.symbols.intern("Vec::new"),
            list_start: 0,
            arg_count: 0,
        },
        sp,
    );
    let s_new = t.pod.push_expr(
        ExprView::Call {
            callee: t.symbols.intern("String::new"),
            list_start: 0,
            arg_count: 0,
        },
        sp,
    );
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let z = t.pod.push_expr(ExprView::IntLit(0), sp);
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let v_bor = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: v_sym,
        },
        sp,
    );
    let s_bor = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp,
    );

    // 1) let mut tv = ((1, &v), 2); tv.0.1[0].push_str("!");
    let tv_sym = t.symbols.intern("tv");
    let tv_init = {
        let in_e = {
            let (ls, ll) = t.pod.push_expr_list(&[one, v_bor]);
            t.pod.push_expr(
                ExprView::StructInit {
                    struct_name: inner_v_st,
                    list_start: ls,
                    list_len: ll,
                },
                sp,
            )
        };
        let (ls, ll) = t.pod.push_expr_list(&[in_e, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_v_st,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let tv_0_1_idx = {
        let vv = t.pod.push_expr(ExprView::Var(tv_sym), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: vv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        t.pod.push_expr(ExprView::SliceIndex { base: b, index: z }, sp)
    };
    let call_tv = {
        let (ls, ac) = t.pod.push_expr_list(&[tv_0_1_idx, bang]);
        t.pod.push_expr(
            ExprView::Call {
                callee: t.symbols.intern("String::push_str"),
                list_start: ls,
                arg_count: ac,
            },
            sp,
        )
    };

    // 2) let mut ov = OuterV { inner: InnerV { v: &v } }; ov.inner.v[0].push_str("!");
    let ov_var = t.symbols.intern("ov");
    let ov_init = {
        let in_e = {
            let (ls, ll) = t.pod.push_expr_list(&[v_bor]);
            t.pod.push_expr(
                ExprView::StructInit {
                    struct_name: iv_s,
                    list_start: ls,
                    list_len: ll,
                },
                sp,
            )
        };
        let (ls, ll) = t.pod.push_expr_list(&[in_e]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: ov_s,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let ov_idx_e = {
        let vv = t.pod.push_expr(ExprView::Var(ov_var), sp);
        let a = t.pod.push_expr(
            ExprView::FieldAccess {
                base: vv,
                field: in_fld,
            },
            sp,
        );
        let b = t.pod.push_expr(
            ExprView::FieldAccess {
                base: a,
                field: v_fld,
            },
            sp,
        );
        t.pod.push_expr(ExprView::SliceIndex { base: b, index: z }, sp)
    };
    let call_ov = {
        let (ls, ac) = t.pod.push_expr_list(&[ov_idx_e, bang]);
        t.pod.push_expr(
            ExprView::Call {
                callee: t.symbols.intern("String::push_str"),
                list_start: ls,
                arg_count: ac,
            },
            sp,
        )
    };

    // 3) let mut ts = ((1, &s), 2); (*ts.0.1).push_str("!");
    let ts_sym = t.symbols.intern("ts");
    let ts_init = {
        let in_e = {
            let (ls, ll) = t.pod.push_expr_list(&[one, s_bor]);
            t.pod.push_expr(
                ExprView::StructInit {
                    struct_name: inner_s_st,
                    list_start: ls,
                    list_len: ll,
                },
                sp,
            )
        };
        let (ls, ll) = t.pod.push_expr_list(&[in_e, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_s_st,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let deref_ts = {
        let vv = t.pod.push_expr(ExprView::Var(ts_sym), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: vv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        t.pod.push_expr(ExprView::Deref(b), sp)
    };
    let call_ts = {
        let (ls, ac) = t.pod.push_expr_list(&[deref_ts, bang]);
        t.pod.push_expr(
            ExprView::Call {
                callee: t.symbols.intern("String::push_str"),
                list_start: ls,
                arg_count: ac,
            },
            sp,
        )
    };

    add_fn(
        &mut t,
        "bad_nested_shared_mut",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: v_sym, mutable: false, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_new }, sp),
            (StmtView::Let { name: tv_sym, mutable: true, ty: outer_v_ty, init: tv_init }, sp),
            (StmtView::Expr(call_tv), sp),
            (StmtView::Let { name: ov_var, mutable: true, ty: ov_ty, init: ov_init }, sp),
            (StmtView::Expr(call_ov), sp),
            (StmtView::Let { name: ts_sym, mutable: true, ty: outer_s_ty, init: ts_init }, sp),
            (StmtView::Expr(call_ts), sp),
        ],
    );

    // Positive control: let mut vm = Vec::new(); let mut tm = ((1, &mut vm), 2); tm.0.1[0].push_str("!");
    let vm_sym = t.symbols.intern("vm");
    let tm_sym = t.symbols.intern("tm");
    let vm_mut_bor = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target: vm_sym,
        },
        sp,
    );
    let tm_init = {
        let in_e = {
            let (ls, ll) = t.pod.push_expr_list(&[one, vm_mut_bor]);
            t.pod.push_expr(
                ExprView::StructInit {
                    struct_name: inner_v_st,
                    list_start: ls,
                    list_len: ll,
                },
                sp,
            )
        };
        let (ls, ll) = t.pod.push_expr_list(&[in_e, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_v_st,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let tm_0_1_idx = {
        let vv = t.pod.push_expr(ExprView::Var(tm_sym), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: vv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        t.pod.push_expr(ExprView::SliceIndex { base: b, index: z }, sp)
    };
    let call_tm = {
        let (ls, ac) = t.pod.push_expr_list(&[tm_0_1_idx, bang]);
        t.pod.push_expr(
            ExprView::Call {
                callee: t.symbols.intern("String::push_str"),
                list_start: ls,
                arg_count: ac,
            },
            sp,
        )
    };
    add_fn(
        &mut t,
        "good_nested_mut",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: vm_sym, mutable: true, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: tm_sym, mutable: true, ty: outer_v_ty, init: tm_init }, sp),
            (StmtView::Expr(call_tm), sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&t);
    let e0596_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0596").count();
    assert_eq!(e0596_cnt, 3, "expected 3 E0596 errors, got {:?}", rep.diagnostics);
}


fn push_tuple2_bor_struct(
    table: &mut AstTable,
    name: &str,
    ty_a: TypeId,
    bor_a: Option<BorrowKind>,
    ty_b: TypeId,
    bor_b: Option<BorrowKind>,
) -> (TypeId, SymbolId) {
    let sp = Span::new(0, 1);
    let sym = table.symbols.intern(name);
    let f0 = table.symbols.intern("_0");
    let f1 = table.symbols.intern("_1");
    let idx = table.structs.len();
    table.structs.push(StructDef {
        name: sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: ty_a, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: ty_b, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 12,
        align_bytes: 4,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    if bor_a.is_some() || bor_b.is_some() {
        table.set_struct_field_borrows(idx, vec![bor_a, bor_b]);
    }
    (TypeId::struct_type(idx as u32), sym)
}

#[test]
fn test_r18_sema_move_inherits_nested_field_ref_kinds() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let res_ty = push_result_enum(&mut t, "__Result_String_Str", TypeId::STRING, TypeId::STR);
    let (in_ty, in_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_i32_Res", TypeId::I32, None, res_ty, None);
    let (out_ty, out_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_In_i32", in_ty, None, TypeId::I32, None);

    let r_sym = t.symbols.intern("r");
    let t1_sym = t.symbols.intern("t1");
    let t2_sym = t.symbols.intern("t2");
    let s_sym = t.symbols.intern("s");
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp);
    let in_init = {
        let (ls, ll) = t.pod.push_expr_list(&[one, r_var]);
        t.pod.push_expr(ExprView::StructInit { struct_name: in_st, list_start: ls, list_len: ll }, sp)
    };
    let t1_init = {
        let (ls, ll) = t.pod.push_expr_list(&[in_init, two]);
        t.pod.push_expr(ExprView::StructInit { struct_name: out_st, list_start: ls, list_len: ll }, sp)
    };
    let deref_t2_0_1 = {
        let tv = t.pod.push_expr(ExprView::Var(t2_sym), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        t.pod.push_expr(ExprView::Deref(b), sp)
    };
    let try_e = t.pod.push_expr(ExprView::Try(deref_t2_0_1), sp);
    let fidx = add_fn(
        &mut t,
        "bad_move_try",
        vec![(r_sym, res_ty)],
        res_ty,
        vec![
            (StmtView::Let { name: t1_sym, mutable: false, ty: out_ty, init: t1_init }, sp),
            (StmtView::Move { source: t1_sym, dest: t2_sym }, sp),
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: try_e }, sp),
        ],
    );
    t.set_fn_param_borrows(fidx, vec![Some(BorrowKind::Shared)]);
    let rep = SemaAnalyzer::analyze(&t);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0507"), "expected E0507, got {:?}", rep.diagnostics);
}

#[test]
fn test_r18_sema_if_match_block_init_nested_field_borrows() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let res_ty = push_result_enum(&mut t, "__Result_String_Str", TypeId::STRING, TypeId::STR);
    let vec_str_ty = TypeId::vec_of(TypeId::STRING);
    let (in_r_ty, in_r_st) = push_tuple2_bor_struct(&mut t, "__T_i32_Res", TypeId::I32, None, res_ty, None);
    let (out_r_ty, out_r_st) = push_tuple2_bor_struct(&mut t, "__T_InR_i32", in_r_ty, None, TypeId::I32, None);
    let (in_v_ty, in_v_st) = push_tuple2_bor_struct(&mut t, "__T_i32_Vec", TypeId::I32, None, vec_str_ty, None);
    let (out_v_ty, out_v_st) = push_tuple2_bor_struct(&mut t, "__T_InV_i32", in_v_ty, None, TypeId::I32, None);

    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let cond = t.pod.push_expr(ExprView::BoolLit(true), sp);
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let res_sym = t.symbols.intern("res");
    let v_sym = t.symbols.intern("v");
    let res_new = {
        let s = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("a")), sp);
        let (ls, ac) = t.pod.push_expr_list(&[s]);
        t.pod.push_expr(ExprView::EnumInit { enum_name: t.symbols.intern("__Result_String_Str"), variant: t.symbols.intern("Ok"), list_start: ls, payload_len: ac as u8 }, sp)
    };
    let v_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let res_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: res_sym }, sp);
    let v_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v_sym }, sp);

    let mk_tup = |tbl: &mut AstTable, in_st: SymbolId, out_st: SymbolId, val: ExprId| {
        let (ls1, ll1) = tbl.pod.push_expr_list(&[one, val]);
        let inner = tbl.pod.push_expr(ExprView::StructInit { struct_name: in_st, list_start: ls1, list_len: ll1 }, sp);
        let (ls2, ll2) = tbl.pod.push_expr_list(&[inner, two]);
        tbl.pod.push_expr(ExprView::StructInit { struct_name: out_st, list_start: ls2, list_len: ll2 }, sp)
    };

    // 1) If + Match + Block-in-Match for Try -> 3 x E0507
    let tr_if = mk_tup(&mut t, in_r_st, out_r_st, res_bor);
    let tr_if_e = t.pod.push_expr(ExprView::If { cond, then_expr: tr_if, else_expr: tr_if, has_else: true }, sp);
    let tr_m_arm = mk_tup(&mut t, in_r_st, out_r_st, res_bor);
    let (mas, mal) = t.pod.push_match_arms(&[MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: true, body: tr_m_arm, span: sp }]);
    let tr_m_e = t.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: mas, arm_count: mal }, sp);
    let tmp_sym = t.symbols.intern("tmp");
    let tr_blk_lit = mk_tup(&mut t, in_r_st, out_r_st, res_bor);
    let (bs, bl) = t.pod.push_stmts(&[(StmtView::Let { name: tmp_sym, mutable: false, ty: out_r_ty, init: tr_blk_lit }, sp)]);
    let tmp_v = t.pod.push_expr(ExprView::Var(tmp_sym), sp);
    let blk_e = t.pod.push_expr(ExprView::Block { stmt_start: bs, stmt_len: bl as u16, tail: tmp_v }, sp);
    let (bms, bml) = t.pod.push_match_arms(&[MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: true, body: blk_e, span: sp }]);
    let tr_bm_e = t.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: bms, arm_count: bml }, sp);

    for (idx, init_e) in [tr_if_e, tr_m_e, tr_bm_e].into_iter().enumerate() {
        let tsym = t.symbols.intern(&format!("tr_{}", idx));
        let out_v = t.symbols.intern(&format!("so_{}", idx));
        let tv = t.pod.push_expr(ExprView::Var(tsym), sp);
        let fa0 = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let fa1 = t.pod.push_expr(ExprView::FieldAccess { base: fa0, field: f1 }, sp);
        let dr = t.pod.push_expr(ExprView::Deref(fa1), sp);
        let te = t.pod.push_expr(ExprView::Try(dr), sp);
        add_fn(
            &mut t,
            &format!("fn_bug1_try_{}", idx),
            Vec::new(),
            res_ty,
            vec![
                (StmtView::Let { name: res_sym, mutable: false, ty: res_ty, init: res_new }, sp),
                (StmtView::Let { name: tsym, mutable: false, ty: out_r_ty, init: init_e }, sp),
                (StmtView::Let { name: out_v, mutable: false, ty: TypeId::STRING, init: te }, sp),
            ],
        );
    }

    // 2) If + Match + Block-in-Match for shared Vec mut -> 3 x E0596
    let tv_if = mk_tup(&mut t, in_v_st, out_v_st, v_bor);
    let tv_if_e = t.pod.push_expr(ExprView::If { cond, then_expr: tv_if, else_expr: tv_if, has_else: true }, sp);
    let tv_m_arm = mk_tup(&mut t, in_v_st, out_v_st, v_bor);
    let (vmas, vmal) = t.pod.push_match_arms(&[MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: true, body: tv_m_arm, span: sp }]);
    let tv_m_e = t.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: vmas, arm_count: vmal }, sp);
    let vtmp_sym = t.symbols.intern("vtmp");
    let tv_blk_lit = mk_tup(&mut t, in_v_st, out_v_st, v_bor);
    let (vbs, vbl) = t.pod.push_stmts(&[(StmtView::Let { name: vtmp_sym, mutable: false, ty: out_v_ty, init: tv_blk_lit }, sp)]);
    let vtmp_v = t.pod.push_expr(ExprView::Var(vtmp_sym), sp);
    let vblk_e = t.pod.push_expr(ExprView::Block { stmt_start: vbs, stmt_len: vbl as u16, tail: vtmp_v }, sp);
    let (vbms, vbml) = t.pod.push_match_arms(&[MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: true, body: vblk_e, span: sp }]);
    let tv_bm_e = t.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: vbms, arm_count: vbml }, sp);

    for (idx, init_e) in [tv_if_e, tv_m_e, tv_bm_e].into_iter().enumerate() {
        let tsym = t.symbols.intern(&format!("tv_{}", idx));
        let tv = t.pod.push_expr(ExprView::Var(tsym), sp);
        let fa0 = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let fa1 = t.pod.push_expr(ExprView::FieldAccess { base: fa0, field: f1 }, sp);
        let sl = t.pod.push_expr(ExprView::SliceIndex { base: fa1, index: zero }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[sl, bang]);
        let push_c = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp);
        add_fn(
            &mut t,
            &format!("fn_bug1_vec_{}", idx),
            Vec::new(),
            TypeId::UNIT,
            vec![
                (StmtView::Let { name: v_sym, mutable: false, ty: vec_str_ty, init: v_new }, sp),
                (StmtView::Let { name: tsym, mutable: true, ty: out_v_ty, init: init_e }, sp),
                (StmtView::Expr(push_c), sp),
            ],
        );
    }

    let rep = SemaAnalyzer::analyze(&t);
    let e0507_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    let e0596_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0596").count();
    assert_eq!(e0507_cnt, 3, "expected 3 E0507, got {:?}", rep.diagnostics);
    assert_eq!(e0596_cnt, 3, "expected 3 E0596, got {:?}", rep.diagnostics);
}

#[test]
fn test_r18_sema_tuple_param_ret_holder_assign_and_array_nested_borrows() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let fp = t.symbols.intern("p");
    let res_ty = push_result_enum(&mut t, "__Result_String_Str", TypeId::STRING, TypeId::STR);
    let vec_str_ty = TypeId::vec_of(TypeId::STRING);

    let (in_r_ty, _) = push_tuple2_bor_struct(&mut t, "__Tuple2_i32_Ref_Res", TypeId::I32, None, res_ty, Some(BorrowKind::Shared));
    let (out_r_ty, _) = push_tuple2_bor_struct(&mut t, "__Tuple2_InR_i32", in_r_ty, None, TypeId::I32, None);
    let (in_v_shared_ty, in_v_shared_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_i32_Ref_Vec", TypeId::I32, None, vec_str_ty, Some(BorrowKind::Shared));
    let (out_v_shared_ty, out_v_shared_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_InVS_i32", in_v_shared_ty, None, TypeId::I32, None);
    let (in_v_mut_ty, in_v_mut_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_i32_MutRef_Vec", TypeId::I32, None, vec_str_ty, Some(BorrowKind::Mutable));
    let (out_v_mut_ty, out_v_mut_st) = push_tuple2_bor_struct(&mut t, "__Tuple2_InVM_i32", in_v_mut_ty, None, TypeId::I32, None);

    let holder_idx = t.structs.len();
    let holder_sym = t.symbols.intern("Holder");
    t.structs.push(StructDef {
        name: holder_sym,
        name_span: sp,
        fields: vec![StructFieldDef { name: fp, ty: in_v_shared_ty, offset_bytes: 0, slot_index: 0, span: sp }],
        size_bytes: 12,
        align_bytes: 4,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    let holder_ty = TypeId::struct_type(holder_idx as u32);

    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let p_t = t.symbols.intern("t");
    let p_h = t.symbols.intern("h");
    let s_out = t.symbols.intern("s_out");

    // R17-BUG2.1: fn helper(t: ((i32, &Result<String, &str>), i32)) -> E0507
    let try_param = {
        let tv = t.pod.push_expr(ExprView::Var(p_t), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let dr = t.pod.push_expr(ExprView::Deref(b), sp);
        t.pod.push_expr(ExprView::Try(dr), sp)
    };
    add_fn(&mut t, "helper_param", vec![(p_t, out_r_ty)], res_ty, vec![(StmtView::Let { name: s_out, mutable: false, ty: TypeId::STRING, init: try_param }, sp)]);

    // R17-BUG2.2: fn make_tup() -> ((i32, &Result<String, &str>), i32); let t = make_tup(); (*t.0.1)? -> E0507
    let mk_sym = t.symbols.intern("make_tup");
    add_fn(&mut t, "make_tup", Vec::new(), out_r_ty, Vec::new());
    let call_mk = t.pod.push_expr(ExprView::Call { callee: mk_sym, list_start: 0, arg_count: 0 }, sp);
    let ret_t = t.symbols.intern("ret_t");
    let try_ret = {
        let tv = t.pod.push_expr(ExprView::Var(ret_t), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let dr = t.pod.push_expr(ExprView::Deref(b), sp);
        t.pod.push_expr(ExprView::Try(dr), sp)
    };
    add_fn(
        &mut t,
        "use_make_tup",
        Vec::new(),
        res_ty,
        vec![
            (StmtView::Let { name: ret_t, mutable: false, ty: out_r_ty, init: call_mk }, sp),
            (StmtView::Let { name: s_out, mutable: false, ty: TypeId::STRING, init: try_ret }, sp),
        ],
    );

    // R17-BUG2.3: fn mutate_t(mut t: ((i32, &Vec<String>), i32)) { t.0.1[0].push_str("!"); } -> E0596
    let push_t_0_1 = {
        let tv = t.pod.push_expr(ExprView::Var(p_t), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let sl = t.pod.push_expr(ExprView::SliceIndex { base: b, index: zero }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[sl, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let mut_t_idx = add_fn(&mut t, "mutate_t", vec![(p_t, out_v_shared_ty)], TypeId::UNIT, vec![(StmtView::Expr(push_t_0_1), sp)]);
    t.set_fn_param_muts(mut_t_idx, vec![true]);

    // R17-BUG2.4: struct Holder { p: (i32, &Vec<String>) } fn mutate_h(mut h: Holder) { h.p.1[0].push_str("!"); } -> E0596
    let push_h_p_1 = {
        let hv = t.pod.push_expr(ExprView::Var(p_h), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: hv, field: fp }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let sl = t.pod.push_expr(ExprView::SliceIndex { base: b, index: zero }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[sl, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    let mut_h_idx = add_fn(&mut t, "mutate_h", vec![(p_h, holder_ty)], TypeId::UNIT, vec![(StmtView::Expr(push_h_p_1), sp)]);
    t.set_fn_param_muts(mut_h_idx, vec![true]);

    // R17-BUG3: Assign & FieldAssign refresh from &mut to & -> 2 x E0596
    let v1 = t.symbols.intern("v1");
    let v2 = t.symbols.intern("v2");
    let v_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let v1_mut_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v1 }, sp);
    let v2_shr_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2 }, sp);
    let mk_pair = |tbl: &mut AstTable, in_st: SymbolId, out_st: SymbolId, bor: ExprId| {
        let (ls1, ll1) = tbl.pod.push_expr_list(&[one, bor]);
        let inner = tbl.pod.push_expr(ExprView::StructInit { struct_name: in_st, list_start: ls1, list_len: ll1 }, sp);
        let (ls2, ll2) = tbl.pod.push_expr_list(&[inner, two]);
        let outer = tbl.pod.push_expr(ExprView::StructInit { struct_name: out_st, list_start: ls2, list_len: ll2 }, sp);
        (inner, outer)
    };
    let (_, mut_init) = mk_pair(&mut t, in_v_mut_st, out_v_mut_st, v1_mut_bor);
    let (shr_inner, shr_outer) = mk_pair(&mut t, in_v_shared_st, out_v_shared_st, v2_shr_bor);
    add_fn(
        &mut t,
        "reassign_var_shared",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: v1, mutable: true, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: v2, mutable: false, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: p_t, mutable: true, ty: out_v_mut_ty, init: mut_init }, sp),
            (StmtView::Assign { target: p_t, value: shr_outer }, sp),
            (StmtView::Expr(push_t_0_1), sp),
        ],
    );
    add_fn(
        &mut t,
        "reassign_field_shared",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: v1, mutable: true, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: v2, mutable: false, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: p_t, mutable: true, ty: out_v_mut_ty, init: mut_init }, sp),
            (StmtView::FieldAssign { base: p_t, field: f0, value: shr_inner }, sp),
            (StmtView::Expr(push_t_0_1), sp),
        ],
    );

    // R17-BUG4: arr = [((1, &v2), 2)]; arr[0].0.1[0].push_str("!") -> E0596
    let arr_sym = t.symbols.intern("arr");
    let arr_init = {
        let (ls, ll) = t.pod.push_expr_list(&[shr_outer]);
        t.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ll }, sp)
    };
    let arr_push = {
        let av = t.pod.push_expr(ExprView::Var(arr_sym), sp);
        let idx = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: zero }, sp);
        let _ = av;
        let a = t.pod.push_expr(ExprView::FieldAccess { base: idx, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let sl = t.pod.push_expr(ExprView::SliceIndex { base: b, index: zero }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[sl, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: ls, arg_count: ac }, sp)
    };
    add_fn(
        &mut t,
        "arr_nested_shared",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: v2, mutable: false, ty: vec_str_ty, init: v_new }, sp),
            (StmtView::Let { name: arr_sym, mutable: true, ty: TypeId::array_of(out_v_shared_ty, 1), init: arr_init }, sp),
            (StmtView::Expr(arr_push), sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&t);
    let e0507_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    let e0596_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0596").count();
    assert_eq!(e0507_cnt, 2, "expected 2 E0507, got {:?}", rep.diagnostics);
    assert_eq!(e0596_cnt, 5, "expected 5 E0596, got {:?}", rep.diagnostics);
}

#[test]
fn test_r19_sema_r18_new1_and_bug1_2_3_guards() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let in_ty = push_tuple2_struct(&mut t, "__Tuple2_i32_VecStr", TypeId::I32, 1, TypeId::vec_of(TypeId::STRING), 4, false);
    let out_ty = push_tuple2_struct(&mut t, "__Tuple2_In_i32", in_ty, 5, TypeId::I32, 1, false);
    let in_name = t.symbols.intern("__Tuple2_i32_VecStr");
    let out_name = t.symbols.intern("__Tuple2_In_i32");
    let vec_str = TypeId::vec_of(TypeId::STRING);
    let ref_vec = TypeId::ref_of_elem(vec_str, BorrowKind::Shared);
    let arr_ref_ty = TypeId::array_of(ref_vec, 1);
    let vec_ref_ty = TypeId::vec_of(ref_vec);
    let opt_sym = t.symbols.intern("__Option_RefRes");
    let res_ty = push_result_enum(&mut t, "__Result_String_Str", TypeId::STRING, TypeId::STR);
    let ref_res_ty = TypeId::ref_of_elem(res_ty, BorrowKind::Shared);
    let some_s = t.symbols.intern("Some");
    let none_s = t.symbols.intern("None");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym, name_span: sp, span: sp, max_payload_slots: 5, total_slots: 6,
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp, discriminant: 0, payload_types: Vec::new(), span: sp },
            EnumVariantDef { name: some_s, name_span: sp, discriminant: 1, payload_types: vec![ref_res_ty], span: sp },
        ],
    });
    let opt_ref_res_ty = TypeId::enum_type(opt_idx as u32);
    let res_ref_vec_ty = push_result_enum(&mut t, "__Result_RefVec_i32", ref_vec, TypeId::I32);

    let (v1, v2, p_t, arr, cond) = (
        t.symbols.intern("v1"), t.symbols.intern("v2"), t.symbols.intern("t"),
        t.symbols.intern("arr"), t.symbols.intern("cond"),
    );
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let v_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let v1_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v1 }, sp);
    let v2_shr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2 }, sp);
    let mk_outer = |tbl: &mut AstTable, v_e: ExprId| {
        let (l1, n1) = tbl.pod.push_expr_list(&[one, v_e]);
        let inner = tbl.pod.push_expr(ExprView::StructInit { struct_name: in_name, list_start: l1, list_len: n1 }, sp);
        let (l2, n2) = tbl.pod.push_expr_list(&[inner, two]);
        tbl.pod.push_expr(ExprView::StructInit { struct_name: out_name, list_start: l2, list_len: n2 }, sp)
    };
    let mut_out = mk_outer(&mut t, v1_mut);
    let shr_out = mk_outer(&mut t, v2_shr);
    let mut_arr = { let (l, n) = t.pod.push_expr_list(&[mut_out]); t.pod.push_expr(ExprView::ArrayLit { list_start: l, list_len: n }, sp) };
    let shr_in = { let (l, n) = t.pod.push_expr_list(&[one, v2_shr]); t.pod.push_expr(ExprView::StructInit { struct_name: in_name, list_start: l, list_len: n }, sp) };
    let push_t = {
        let tv = t.pod.push_expr(ExprView::Var(p_t), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let s = t.pod.push_expr(ExprView::SliceIndex { base: b, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[s, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let push_arr = {
        let idx = t.pod.push_expr(ExprView::ArrayIndex { base: arr, index: zero }, sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: idx, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let s = t.pod.push_expr(ExprView::SliceIndex { base: b, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[s, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let cond_v = t.pod.push_expr(ExprView::Var(cond), sp);
    // R18-NEW-1 Part A: IfStmt mixing Shared and Mutable branches -> E0596
    let (if_ss, _) = t.pod.push_stmts(&[
        (StmtView::Assign { target: p_t, value: shr_out }, sp),
        (StmtView::Assign { target: p_t, value: mut_out }, sp),
    ]);
    add_fn(&mut t, "new1_ifstmt", vec![(cond, TypeId::BOOL)], TypeId::UNIT, vec![
        (StmtView::Let { name: v1, mutable: true, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: v2, mutable: false, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: p_t, mutable: true, ty: out_ty, init: mut_out }, sp),
        (StmtView::IfStmt { cond: cond_v, then_start: if_ss, then_len: 1, else_len: 1 }, sp),
        (StmtView::Expr(push_t), sp),
    ]);
    // R18-BUG1: IndexAssign refreshing array_elem_field_ref_kinds -> E0596
    add_fn(&mut t, "bug1_idx_assign", Vec::new(), TypeId::UNIT, vec![
        (StmtView::Let { name: v1, mutable: true, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: v2, mutable: false, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: arr, mutable: true, ty: TypeId::array_of(out_ty, 1), init: mut_arr }, sp),
        (StmtView::IndexAssign { base: arr, index: zero, value: shr_out }, sp),
        (StmtView::Expr(push_arr), sp),
    ]);
    // R18-BUG3: step_block_env stepping IfStmt and FieldAssign inside match arm -> E0596
    let tmp_s = t.symbols.intern("tmp");
    let then_fa_s = t.pod.push_stmts(&[(StmtView::FieldAssign { base: tmp_s, field: f0, value: shr_in }, sp)]).0;
    let (m_as, m_al) = t.pod.push_stmts(&[
        (StmtView::Let { name: tmp_s, mutable: true, ty: out_ty, init: mut_out }, sp),
        (StmtView::IfStmt { cond: cond_v, then_start: then_fa_s, then_len: 1, else_len: 0 }, sp),
    ]);
    let tmp_v = t.pod.push_expr(ExprView::Var(tmp_s), sp);
    let blk_e = t.pod.push_expr(ExprView::Block { stmt_start: m_as, stmt_len: m_al as u16, tail: tmp_v }, sp);
    let (mas, mac) = t.pod.push_match_arms(&[MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: blk_e, span: sp }]);
    let m_e = t.pod.push_expr(ExprView::Match { scrutinee: one, arm_start: mas, arm_count: mac }, sp);
    add_fn(&mut t, "bug3_if_in_match", vec![(cond, TypeId::BOOL)], TypeId::UNIT, vec![
        (StmtView::Let { name: v1, mutable: true, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: v2, mutable: false, ty: vec_str, init: v_new }, sp),
        (StmtView::Let { name: p_t, mutable: true, ty: out_ty, init: m_e }, sp),
        (StmtView::Expr(push_t), sp),
    ]);
    // R18-BUG2: [&Vec; 1], Vec<&Vec>, Option<&Result>, Result<&Vec, i32>
    let arr_p = t.symbols.intern("ap");
    let vr_p = t.symbols.intern("vp");
    let opt_p = t.symbols.intern("op");
    let res_p = t.symbols.intern("rp");
    let ap_push = {
        let i1 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_p, index: zero }, sp);
        let i2 = t.pod.push_expr(ExprView::SliceIndex { base: i1, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[i2, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let vp_push = {
        let i1 = t.pod.push_expr(ExprView::ArrayIndex { base: vr_p, index: zero }, sp);
        let i2 = t.pod.push_expr(ExprView::SliceIndex { base: i1, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[i2, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let op_v = t.symbols.intern("orv");
    let op_v_e = t.pod.push_expr(ExprView::Var(op_v), sp);
    let op_d = t.pod.push_expr(ExprView::Deref(op_v_e), sp);
    let op_try = t.pod.push_expr(ExprView::Try(op_d), sp);
    let mut b_op = [SymbolId::NONE; 8]; b_op[0] = op_v;
    let (oas, oac) = t.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_s, is_wildcard: false, bindings: b_op, binding_count: 1, body: op_try, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_s, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: bang, span: sp },
    ]);
    let opt_p_e = t.pod.push_expr(ExprView::Var(opt_p), sp);
    let m_op = t.pod.push_expr(ExprView::Match { scrutinee: opt_p_e, arm_start: oas, arm_count: oac }, sp);
    let rp_v = t.symbols.intern("rvb");
    let mut b_rp = [SymbolId::NONE; 8]; b_rp[0] = rp_v;
    let rp_push = {
        let idx = t.pod.push_expr(ExprView::ArrayIndex { base: rp_v, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[idx, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let res_ok_s = t.symbols.intern("Ok");
    let res_err_s = t.symbols.intern("Err");
    let res_e_s = t.symbols.intern("__Result_RefVec_i32");
    let (ras, rac) = t.pod.push_match_arms(&[
        MatchArm { enum_name: res_e_s, variant_name: res_ok_s, is_wildcard: false, bindings: b_rp, binding_count: 1, body: rp_push, span: sp },
        MatchArm { enum_name: res_e_s, variant_name: res_err_s, is_wildcard: true, bindings: [SymbolId::NONE; 8], binding_count: 0, body: zero, span: sp },
    ]);
    let res_p_e = t.pod.push_expr(ExprView::Var(res_p), sp);
    let m_rp = t.pod.push_expr(ExprView::Match { scrutinee: res_p_e, arm_start: ras, arm_count: rac }, sp);
    let fn_ap = add_fn(&mut t, "bug2_arr", vec![(arr_p, arr_ref_ty)], TypeId::UNIT, vec![(StmtView::Expr(ap_push), sp)]);
    t.set_fn_param_muts(fn_ap, vec![true]);
    let fn_vp = add_fn(&mut t, "bug2_vr", vec![(vr_p, vec_ref_ty)], TypeId::UNIT, vec![(StmtView::Expr(vp_push), sp)]);
    t.set_fn_param_muts(fn_vp, vec![true]);
    add_fn(&mut t, "bug2_opt", vec![(opt_p, opt_ref_res_ty)], TypeId::UNIT, vec![(StmtView::Expr(m_op), sp)]);
    add_fn(&mut t, "bug2_res", vec![(res_p, res_ref_vec_ty)], TypeId::UNIT, vec![(StmtView::Expr(m_rp), sp)]);

    let rep = SemaAnalyzer::analyze(&t);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0308").count(), 0, "unexpected E0308: {:?}", rep.diagnostics);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0507").count(), 1, "expected 1 E0507: {:?}", rep.diagnostics);
    assert_eq!(rep.diagnostics.iter().filter(|d| d.code == "E0596").count(), 6, "expected 6 E0596: {:?}", rep.diagnostics);
}

#[test]
fn test_r20_sema_ref_elem_readonly_guards_and_mut_escape_rejection() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let ref_shr_vec = TypeId::ref_of_elem(TypeId::vec_of(TypeId::STRING), BorrowKind::Shared);
    let map_ty = TypeId::map_of(TypeId::I32, ref_shr_vec);

    // Function 1: valid readonly HashMap<i32, &Vec<String>> indexing `m[&1].len()`
    let m_sym = t.symbols.intern("m");
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let one_ref = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: m_sym }, sp);
    let _ = one_ref;
    let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp);
    let (mi_ls, mi_ac) = t.pod.push_expr_list(&[m_var, one]);
    let hm_idx = t.pod.push_expr(
        ExprView::Call {
            callee: t.symbols.intern("HashMap::index"),
            list_start: mi_ls,
            arg_count: mi_ac,
        },
        sp,
    );
    let (vlen_ls, vlen_ac) = t.pod.push_expr_list(&[hm_idx]);
    let hm_len = t.pod.push_expr(
        ExprView::Call {
            callee: t.symbols.intern("Vec::len"),
            list_start: vlen_ls,
            arg_count: vlen_ac,
        },
        sp,
    );
    let ok_idx = add_fn(&mut t, "read_hm", vec![(m_sym, map_ty)], TypeId::I32, vec![(StmtView::Return(hm_len), sp)]);
    t.set_fn_param_borrows(ok_idx, vec![Some(BorrowKind::Shared)]);
    let rep_ok = SemaAnalyzer::analyze(&t);
    assert!(rep_ok.is_ok(), "expected clean sema for readonly HashMap::index, got {:?}", rep_ok.diagnostics);

    // Function 2: mutating `&Vec<String>` element via `HashMap::index` => E0596, deref move => E0507
    let mut t_neg = AstTable::default();
    let m2 = t_neg.symbols.intern("m");
    let mv = t_neg.pod.push_expr(ExprView::Var(m2), sp);
    let one2 = t_neg.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls2, ac2) = t_neg.pod.push_expr_list(&[mv, one2]);
    let idx2 = t_neg.pod.push_expr(
        ExprView::Call {
            callee: t_neg.symbols.intern("HashMap::index"),
            list_start: ls2,
            arg_count: ac2,
        },
        sp,
    );
    let lit_a = t_neg.pod.push_expr(ExprView::StrLit(t_neg.symbols.intern("a")), sp);
    let (pls, pac) = t_neg.pod.push_expr_list(&[idx2, lit_a]);
    let push_call = t_neg.pod.push_expr(
        ExprView::Call {
            callee: t_neg.symbols.intern("Vec::push"),
            list_start: pls,
            arg_count: pac,
        },
        sp,
    );
    let deref_idx = t_neg.pod.push_expr(ExprView::Deref(idx2), sp);
    let moved_sym = t_neg.symbols.intern("_moved");
    let fn_m = add_fn(
        &mut t_neg,
        "bad_hm",
        vec![(m2, map_ty)],
        TypeId::UNIT,
        vec![
            (StmtView::Expr(push_call), sp),
            (StmtView::Let { name: moved_sym, mutable: false, ty: TypeId::UNKNOWN, init: deref_idx }, sp),
        ],
    );
    t_neg.set_fn_param_borrows(fn_m, vec![Some(BorrowKind::Mutable)]);

    // Function 3: returning `&mut local` => E0515
    let x_sym = t_neg.symbols.intern("x");
    let x_mut = t_neg.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x_sym }, sp);
    add_fn(
        &mut t_neg,
        "dangle",
        vec![],
        TypeId::MUT_REF_I32,
        vec![
            (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: one2 }, sp),
            (StmtView::Return(x_mut), sp),
        ],
    );

    // Function 4: storing inner `&mut local` into outer variable => E0597
    let outer_sym = t_neg.symbols.intern("outer");
    let r_sym = t_neg.symbols.intern("r");
    let inner_sym = t_neg.symbols.intern("inner");
    let outer_mut = t_neg.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: outer_sym }, sp);
    let inner_mut = t_neg.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: inner_sym }, sp);
    let true_e = t_neg.pod.push_expr(ExprView::BoolLit(true), sp);
    let (then_s, then_l) = t_neg.pod.push_stmts(&[
        (StmtView::Let { name: inner_sym, mutable: true, ty: TypeId::I32, init: one2 }, sp),
        (StmtView::Assign { target: r_sym, value: inner_mut }, sp),
    ]);
    add_fn(
        &mut t_neg,
        "bad_store",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: outer_sym, mutable: true, ty: TypeId::I32, init: one2 }, sp),
            (StmtView::Let { name: r_sym, mutable: true, ty: TypeId::MUT_REF_I32, init: outer_mut }, sp),
            (StmtView::IfStmt { cond: true_e, then_start: then_s, then_len: then_l as u16, else_len: 0 }, sp),
        ],
    );

    let rep_neg = SemaAnalyzer::analyze(&t_neg);
    assert!(rep_neg.diagnostics.iter().any(|d| d.code == "E0596"), "expected E0596: {:?}", rep_neg.diagnostics);
    assert!(rep_neg.diagnostics.iter().any(|d| d.code == "E0507"), "expected E0507: {:?}", rep_neg.diagnostics);
    assert!(rep_neg.diagnostics.iter().any(|d| d.code == "E0515"), "expected E0515: {:?}", rep_neg.diagnostics);
    assert!(rep_neg.diagnostics.iter().any(|d| d.code == "E0597"), "expected E0597: {:?}", rep_neg.diagnostics);
}

#[test]
fn test_r21_bug3_mut_alias_escape_and_false_positive_guards() {
    use crate::core::pod_ast::{ExprView, MatchArm};
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);

    // 1) Return chained local &mut alias -> E0515
    let x1 = t.symbols.intern("x1");
    let r1 = t.symbols.intern("r1");
    let r2 = t.symbols.intern("r2");
    let bx1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x1 }, sp);
    let r1_e = t.pod.push_expr(ExprView::Var(r1), sp);
    let r2_e = t.pod.push_expr(ExprView::Var(r2), sp);
    let f1 = add_fn(
        &mut t,
        "ret_chained",
        vec![],
        TypeId::MUT_REF_I32,
        vec![
            (StmtView::Let { name: x1, mutable: true, ty: TypeId::I32, init: one }, sp),
            (StmtView::Let { name: r1, mutable: false, ty: TypeId::MUT_REF_I32, init: bx1 }, sp),
            (StmtView::Let { name: r2, mutable: false, ty: TypeId::MUT_REF_I32, init: r1_e }, sp),
            (StmtView::Return(r2_e), sp),
        ],
    );
    t.set_fn_ret_borrow(f1, Some(BorrowKind::Mutable));

    // 2) Inner alias stored into outer ref -> E0597
    let ox = t.symbols.intern("ox");
    let or = t.symbols.intern("or");
    let iy = t.symbols.intern("iy");
    let ry = t.symbols.intern("ry");
    let box_e = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: ox }, sp);
    let biy_e = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: iy }, sp);
    let ry_e = t.pod.push_expr(ExprView::Var(ry), sp);
    let cond_t = t.pod.push_expr(ExprView::BoolLit(true), sp);
    let (ts, tl) = t.pod.push_stmts(&[
        (StmtView::Let { name: iy, mutable: true, ty: TypeId::I32, init: one }, sp),
        (StmtView::Let { name: ry, mutable: false, ty: TypeId::MUT_REF_I32, init: biy_e }, sp),
        (StmtView::Assign { target: or, value: ry_e }, sp),
    ]);
    add_fn(
        &mut t,
        "store_inner_alias",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: ox, mutable: true, ty: TypeId::I32, init: one }, sp),
            (StmtView::Let { name: or, mutable: true, ty: TypeId::MUT_REF_I32, init: box_e }, sp),
            (StmtView::IfStmt { cond: cond_t, then_start: ts, then_len: tl as u16, else_len: 0 }, sp),
        ],
    );

    // 3) Match ref mut arm from inner Option stored into outer ref -> E0597
    let opt_ty = push_result_enum(&mut t, "Option", TypeId::I32, TypeId::I32);
    let opt_sym = t.symbols.intern("opt");
    let mv_sym = t.symbols.intern("mv");
    let r_out = t.symbols.intern("r_out");
    let ox2 = t.symbols.intern("ox2");
    let box2 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: ox2 }, sp);
    let opt_e = t.pod.push_expr(ExprView::Var(opt_sym), sp);
    let mv_e = t.pod.push_expr(ExprView::Var(mv_sym), sp);
    let ok_s = t.symbols.intern("Ok");
    let opt_name = t.symbols.intern("Option");
    let (els, eac) = t.pod.push_expr_list(&[one]);
    let opt_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_name, variant: ok_s, list_start: els, payload_len: eac as u8 },
        sp,
    );
    let arm_body_stmt = t.pod.push_stmts(&[(StmtView::Assign { target: r_out, value: mv_e }, sp)]);
    let arm_blk = t.pod.push_expr(
        ExprView::Block { stmt_start: arm_body_stmt.0, stmt_len: arm_body_stmt.1 as u16, tail: ExprId::NONE },
        sp,
    );
    let (as_s, as_l) = t.pod.push_match_arms_with_muts_and_refs(
        &[MatchArm {
            enum_name: opt_name,
            variant_name: ok_s,
            is_wildcard: false,
            bindings: [mv_sym, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE],
            binding_count: 1,
            body: arm_blk,
            span: sp,
        }],
        &[1],
        &[1],
    );
    let m_expr = t.pod.push_expr(ExprView::Match { scrutinee: opt_e, arm_start: as_s, arm_count: as_l }, sp);
    let (ms2, ml2) = t.pod.push_stmts(&[
        (StmtView::Let { name: opt_sym, mutable: true, ty: opt_ty, init: opt_init }, sp),
        (StmtView::Expr(m_expr), sp),
    ]);
    add_fn(
        &mut t,
        "match_ref_mut_escape",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: ox2, mutable: true, ty: TypeId::I32, init: one }, sp),
            (StmtView::Let { name: r_out, mutable: true, ty: TypeId::MUT_REF_I32, init: box2 }, sp),
            (StmtView::IfStmt { cond: cond_t, then_start: ms2, then_len: ml2 as u16, else_len: 0 }, sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&t);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0515"), "expected E0515: {:?}", rep.diagnostics);
    assert!(
        rep.diagnostics.iter().filter(|d| d.code == "E0597").count() >= 2,
        "expected >=2 E0597: {:?}",
        rep.diagnostics
    );

    // 4) False-positive guard: param passthrough + same-scope Vec<&mut i32> push + outer into inner
    let mut t_ok = AstTable::default();
    let p = t_ok.symbols.intern("p");
    let rp = t_ok.symbols.intern("rp");
    let p_e = t_ok.pod.push_expr(ExprView::Var(p), sp);
    let rp_e = t_ok.pod.push_expr(ExprView::Var(rp), sp);
    let fp = add_fn(
        &mut t_ok,
        "param_pass",
        vec![(p, TypeId::MUT_REF_I32)],
        TypeId::MUT_REF_I32,
        vec![
            (StmtView::Let { name: rp, mutable: false, ty: TypeId::MUT_REF_I32, init: p_e }, sp),
            (StmtView::Return(rp_e), sp),
        ],
    );
    t_ok.set_fn_param_borrows(fp, vec![Some(BorrowKind::Mutable)]);
    t_ok.set_fn_ret_borrow(fp, Some(BorrowKind::Mutable));
    let rep_ok = SemaAnalyzer::analyze(&t_ok);
    assert!(rep_ok.is_ok(), "unexpected false positive: {:?}", rep_ok.diagnostics);
}

#[test]
fn test_r21_bug4_container_ref_vars_and_dup_mut_handle() {
    use crate::core::pod_ast::ExprView;
    let sp = Span::new(0, 1);

    // Positive: Vec<&String> and post-block Vec<&mut i32> reuse
    let mut t_ok = AstTable::default();
    let s = t_ok.symbols.intern("s");
    let rs = t_ok.symbols.intern("rs");
    let vs = t_ok.symbols.intern("vs");
    let sl = t_ok.pod.push_expr(ExprView::StrLit(t_ok.symbols.intern("hi")), sp);
    let (sls, sac) = t_ok.pod.push_expr_list(&[sl]);
    let s_init = t_ok.pod.push_expr(ExprView::Call { callee: t_ok.symbols.intern("String::from"), list_start: sls, arg_count: sac }, sp);
    let rs_init = t_ok.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s }, sp);
    let (nls, nac) = t_ok.pod.push_expr_list(&[]);
    let vs_init = t_ok.pod.push_expr(ExprView::Call { callee: t_ok.symbols.intern("Vec::new"), list_start: nls, arg_count: nac }, sp);
    let vs_e = t_ok.pod.push_expr(ExprView::Var(vs), sp);
    let rs_e = t_ok.pod.push_expr(ExprView::Var(rs), sp);
    let (pls, pac) = t_ok.pod.push_expr_list(&[vs_e, rs_e]);
    let push1 = t_ok.pod.push_expr(ExprView::Call { callee: t_ok.symbols.intern("Vec::push"), list_start: pls, arg_count: pac }, sp);
    let ref_str = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Shared);
    add_fn(
        &mut t_ok,
        "ok_ref_push",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: s, mutable: false, ty: TypeId::STRING, init: s_init }, sp),
            (StmtView::Let { name: rs, mutable: false, ty: ref_str, init: rs_init }, sp),
            (StmtView::Let { name: vs, mutable: true, ty: TypeId::vec_of(ref_str), init: vs_init }, sp),
            (StmtView::Expr(push1), sp),
            (StmtView::Expr(push1), sp),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&t_ok);
    assert!(rep_ok.is_ok(), "unexpected bug4 false positive: {:?}", rep_ok.diagnostics);

    // Negative: duplicate mut handle push -> E0499
    let mut t_neg = AstTable::default();
    let a = t_neg.symbols.intern("a");
    let ra = t_neg.symbols.intern("ra");
    let vr = t_neg.symbols.intern("vr");
    let one = t_neg.pod.push_expr(ExprView::IntLit(1), sp);
    let ra_init = t_neg.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a }, sp);
    let (nls2, nac2) = t_neg.pod.push_expr_list(&[]);
    let vr_init = t_neg.pod.push_expr(ExprView::Call { callee: t_neg.symbols.intern("Vec::new"), list_start: nls2, arg_count: nac2 }, sp);
    let vr_e = t_neg.pod.push_expr(ExprView::Var(vr), sp);
    let ra_e = t_neg.pod.push_expr(ExprView::Var(ra), sp);
    let (pls2, pac2) = t_neg.pod.push_expr_list(&[vr_e, ra_e]);
    let push2 = t_neg.pod.push_expr(ExprView::Call { callee: t_neg.symbols.intern("Vec::push"), list_start: pls2, arg_count: pac2 }, sp);
    add_fn(
        &mut t_neg,
        "dup_mut",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: a, mutable: true, ty: TypeId::I32, init: one }, sp),
            (StmtView::Let { name: ra, mutable: false, ty: TypeId::MUT_REF_I32, init: ra_init }, sp),
            (StmtView::Let { name: vr, mutable: true, ty: TypeId::vec_of(TypeId::MUT_REF_I32), init: vr_init }, sp),
            (StmtView::Expr(push2), sp),
            (StmtView::Expr(push2), sp),
        ],
    );
    let rep_neg = SemaAnalyzer::analyze(&t_neg);
    assert!(
        rep_neg.diagnostics.iter().any(|d| d.code == "E0499"),
        "expected E0499 for duplicate mut push, got {:?}",
        rep_neg.diagnostics
    );
}

#[test]
fn test_r21_rev1_16_param_mut_sret_guard() {
    use crate::core::pod_ast::ExprView;
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let mut params = Vec::new();
    let p0 = t.symbols.intern("p0");
    params.push((p0, TypeId::MUT_REF_I32));
    for i in 1..16 {
        params.push((t.symbols.intern(&format!("p{i}")), TypeId::I32));
    }
    let p0_e = t.pod.push_expr(ExprView::Var(p0), sp);
    let f = add_fn(
        &mut t,
        "too_many_mut_sret",
        params,
        TypeId::I32,
        vec![(StmtView::Return(p0_e), sp)],
    );
    let mut borrows = vec![Some(BorrowKind::Mutable)];
    borrows.extend(std::iter::repeat(None).take(15));
    t.set_fn_param_borrows(f, borrows);
    t.set_fn_ret_borrow(f, Some(BorrowKind::Mutable));
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0401"),
        "expected E0401 for 16-param mut sret fn, got {:?}",
        rep.diagnostics
    );
}

#[test]
fn test_r22_rev1_field_path_index_deref_write_e0597_and_valid() {
    let sp = Span::new(0, 1);
    // 1) Tuple holding &mut outer_r -> block { *h.0 = &mut b } -> E0597
    let mut t1 = AstTable::default();
    let tup_ty = push_tuple2_struct(&mut t1, "__TupRefI32", TypeId::MUT_REF_I32, 1, TypeId::I32, 1, false);
    t1.set_struct_field_borrows(0, vec![Some(BorrowKind::Mutable), None]);
    let a = t1.symbols.intern("a");
    let outer_r = t1.symbols.intern("outer_r");
    let b = t1.symbols.intern("b");
    let h = t1.symbols.intern("h");
    let f0 = t1.symbols.intern("_0");
    let tup_name = t1.symbols.intern("__TupRefI32");
    let one = t1.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t1.pod.push_expr(ExprView::IntLit(2), sp);
    let ba = t1.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a }, sp);
    let bb = t1.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: b }, sp);
    let bo = t1.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: outer_r }, sp);
    let (hs, hl) = t1.pod.push_expr_list(&[bo, one]);
    let h_init = t1.pod.push_expr(ExprView::StructInit { struct_name: tup_name, list_start: hs, list_len: hl }, sp);
    let h_e = t1.pod.push_expr(ExprView::Var(h), sp);
    let h0 = t1.pod.push_expr(ExprView::FieldAccess { base: h_e, field: f0 }, sp);
    let deref_h0 = t1.pod.push_expr(ExprView::Deref(h0), sp);
    let (bs, bl) = t1.pod.push_stmts(&[
        (StmtView::Let { name: b, mutable: true, ty: TypeId::I32, init: two }, sp),
        (StmtView::Let { name: h, mutable: true, ty: tup_ty, init: h_init }, sp),
        (StmtView::PathFieldAssign { target_expr: deref_h0, value: bb }, sp),
    ]);
    let blk = t1.pod.push_expr(ExprView::Block { stmt_start: bs, stmt_len: bl as u16, tail: ExprId::NONE }, sp);
    add_fn(&mut t1, "main", vec![], TypeId::UNIT, vec![
        (StmtView::Let { name: a, mutable: true, ty: TypeId::I32, init: one }, sp),
        (StmtView::Let { name: outer_r, mutable: true, ty: TypeId::MUT_REF_I32, init: ba }, sp),
        (StmtView::Expr(blk), sp),
    ]);
    let r1 = SemaAnalyzer::analyze(&t1);
    assert!(r1.diagnostics.iter().any(|d| d.code == "E0597"), "tuple *h.0 exploit should emit E0597: {:?}", r1.diagnostics);

    // 2) FieldAssign & IndexAssign through &mut handle -> E0597
    let mut t2 = AstTable::default();
    let on = t2.symbols.intern("Outer");
    let pf = t2.symbols.intern("p");
    t2.structs.push(StructDef {
        name: on, name_span: sp,
        fields: vec![StructFieldDef { name: pf, ty: TypeId::MUT_REF_I32, offset_bytes: 0, slot_index: 0, span: sp }],
        size_bytes: 8, align_bytes: 8, total_slots: 1, is_copy: false, span: sp,
    });
    t2.set_struct_field_borrows(0, vec![Some(BorrowKind::Mutable)]);
    let o_ty = TypeId::struct_type(0);
    let mo_ty = TypeId::ref_of_elem(o_ty, BorrowKind::Mutable);
    let a2 = t2.symbols.intern("a");
    let out2 = t2.symbols.intern("outer");
    let b2 = t2.symbols.intern("b");
    let h2 = t2.symbols.intern("h");
    let o1 = t2.pod.push_expr(ExprView::IntLit(1), sp);
    let o2 = t2.pod.push_expr(ExprView::IntLit(2), sp);
    let ba2 = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a2 }, sp);
    let bb2 = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: b2 }, sp);
    let (os, ol) = t2.pod.push_expr_list(&[ba2]);
    let o_init = t2.pod.push_expr(ExprView::StructInit { struct_name: on, list_start: os, list_len: ol }, sp);
    let bo2 = t2.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: out2 }, sp);
    let (bs2, bl2) = t2.pod.push_stmts(&[
        (StmtView::Let { name: b2, mutable: true, ty: TypeId::I32, init: o2 }, sp),
        (StmtView::Let { name: h2, mutable: true, ty: mo_ty, init: bo2 }, sp),
        (StmtView::FieldAssign { base: h2, field: pf, value: bb2 }, sp),
    ]);
    let blk2 = t2.pod.push_expr(ExprView::Block { stmt_start: bs2, stmt_len: bl2 as u16, tail: ExprId::NONE }, sp);
    add_fn(&mut t2, "main", vec![], TypeId::UNIT, vec![
        (StmtView::Let { name: a2, mutable: true, ty: TypeId::I32, init: o1 }, sp),
        (StmtView::Let { name: out2, mutable: true, ty: o_ty, init: o_init }, sp),
        (StmtView::Expr(blk2), sp),
    ]);
    let r2 = SemaAnalyzer::analyze(&t2);
    assert!(r2.diagnostics.iter().any(|d| d.code == "E0597"), "h.p FieldAssign should emit E0597: {:?}", r2.diagnostics);

    let mut t3 = AstTable::default();
    let arr_ty = TypeId::array_of(TypeId::MUT_REF_I32, 1);
    let marr_ty = TypeId::ref_of_elem(arr_ty, BorrowKind::Mutable);
    let a3 = t3.symbols.intern("a");
    let out3 = t3.symbols.intern("outer");
    let b3 = t3.symbols.intern("b");
    let h3 = t3.symbols.intern("h");
    let i0 = t3.pod.push_expr(ExprView::IntLit(0), sp);
    let v1 = t3.pod.push_expr(ExprView::IntLit(1), sp);
    let ba3 = t3.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a3 }, sp);
    let bb3 = t3.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: b3 }, sp);
    let (as3, al3) = t3.pod.push_expr_list(&[ba3]);
    let arr_init = t3.pod.push_expr(ExprView::ArrayLit { list_start: as3, list_len: al3 }, sp);
    let bo3 = t3.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: out3 }, sp);
    let (bs3, bl3) = t3.pod.push_stmts(&[
        (StmtView::Let { name: b3, mutable: true, ty: TypeId::I32, init: v1 }, sp),
        (StmtView::Let { name: h3, mutable: true, ty: marr_ty, init: bo3 }, sp),
        (StmtView::IndexAssign { base: h3, index: i0, value: bb3 }, sp),
    ]);
    let blk3 = t3.pod.push_expr(ExprView::Block { stmt_start: bs3, stmt_len: bl3 as u16, tail: ExprId::NONE }, sp);
    add_fn(&mut t3, "main", vec![], TypeId::UNIT, vec![
        (StmtView::Let { name: a3, mutable: true, ty: TypeId::I32, init: v1 }, sp),
        (StmtView::Let { name: out3, mutable: true, ty: arr_ty, init: arr_init }, sp),
        (StmtView::Expr(blk3), sp),
    ]);
    let r3 = SemaAnalyzer::analyze(&t3);
    assert!(r3.diagnostics.iter().any(|d| d.code == "E0597"), "h[0] IndexAssign should emit E0597: {:?}", r3.diagnostics);

    // 3) Same-depth tuple deref write must succeed cleanly
    let mut t_ok = AstTable::default();
    let tup_ok = push_tuple2_struct(&mut t_ok, "__TupOk", TypeId::MUT_REF_I32, 1, TypeId::I32, 1, false);
    t_ok.set_struct_field_borrows(0, vec![Some(BorrowKind::Mutable), None]);
    let a4 = t_ok.symbols.intern("a");
    let or4 = t_ok.symbols.intern("outer_r");
    let b4 = t_ok.symbols.intern("b");
    let h4 = t_ok.symbols.intern("h");
    let f0_4 = t_ok.symbols.intern("_0");
    let tn4 = t_ok.symbols.intern("__TupOk");
    let k1 = t_ok.pod.push_expr(ExprView::IntLit(1), sp);
    let ba4 = t_ok.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a4 }, sp);
    let bb4 = t_ok.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: b4 }, sp);
    let bo4 = t_ok.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: or4 }, sp);
    let (hs4, hl4) = t_ok.pod.push_expr_list(&[bo4, k1]);
    let h_init4 = t_ok.pod.push_expr(ExprView::StructInit { struct_name: tn4, list_start: hs4, list_len: hl4 }, sp);
    let h4_e = t_ok.pod.push_expr(ExprView::Var(h4), sp);
    let h4_0 = t_ok.pod.push_expr(ExprView::FieldAccess { base: h4_e, field: f0_4 }, sp);
    let dh4_0 = t_ok.pod.push_expr(ExprView::Deref(h4_0), sp);
    add_fn(&mut t_ok, "main", vec![], TypeId::UNIT, vec![
        (StmtView::Let { name: a4, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: or4, mutable: true, ty: TypeId::MUT_REF_I32, init: ba4 }, sp),
        (StmtView::Let { name: b4, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: h4, mutable: true, ty: tup_ok, init: h_init4 }, sp),
        (StmtView::PathFieldAssign { target_expr: dh4_0, value: bb4 }, sp),
    ]);
    let rok = SemaAnalyzer::analyze(&t_ok);
    assert!(rok.is_ok(), "same-depth *h.0 should succeed: {:?}", rok.diagnostics);
}

#[test]
fn test_r22_rev2_field_and_index_scalar_no_false_e0515() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let hold_n = t.symbols.intern("Hold");
    let pf = t.symbols.intern("p");
    let vf = t.symbols.intern("v");
    t.structs.push(StructDef {
        name: hold_n, name_span: sp,
        fields: vec![
            StructFieldDef { name: pf, ty: TypeId::MUT_REF_I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: vf, ty: TypeId::I32, offset_bytes: 8, slot_index: 1, span: sp },
        ],
        size_bytes: 16, align_bytes: 8, total_slots: 2, is_copy: false, span: sp,
    });
    t.set_struct_field_borrows(0, vec![Some(BorrowKind::Mutable), None]);
    let hold_ty = TypeId::struct_type(0);
    let tup_ty = push_tuple2_struct(&mut t, "__Tup42", TypeId::I32, 1, TypeId::MUT_REF_I32, 1, false);
    t.set_struct_field_borrows(1, vec![None, Some(BorrowKind::Mutable)]);
    let tup_n = t.symbols.intern("__Tup42");
    let f0 = t.symbols.intern("_0");

    let x = t.symbols.intern("x");
    let h = t.symbols.intern("h");
    let t_sym = t.symbols.intern("t");
    let out = t.symbols.intern("out");
    let k1 = t.pod.push_expr(ExprView::IntLit(1), sp);
    let k42 = t.pod.push_expr(ExprView::IntLit(42), sp);
    let k0 = t.pod.push_expr(ExprView::IntLit(0), sp);
    let bx = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x }, sp);
    let (hs, hl) = t.pod.push_expr_list(&[bx, k42]);
    let h_init = t.pod.push_expr(ExprView::StructInit { struct_name: hold_n, list_start: hs, list_len: hl }, sp);
    let h_e = t.pod.push_expr(ExprView::Var(h), sp);
    let hv = t.pod.push_expr(ExprView::FieldAccess { base: h_e, field: vf }, sp);
    add_fn(&mut t, "ok_struct", vec![], TypeId::I32, vec![
        (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: h, mutable: false, ty: hold_ty, init: h_init }, sp),
        (StmtView::Return(hv), sp),
    ]);
    let (ts, tl) = t.pod.push_expr_list(&[k42, bx]);
    let t_init = t.pod.push_expr(ExprView::StructInit { struct_name: tup_n, list_start: ts, list_len: tl }, sp);
    let t_e = t.pod.push_expr(ExprView::Var(t_sym), sp);
    let t0 = t.pod.push_expr(ExprView::FieldAccess { base: t_e, field: f0 }, sp);
    add_fn(&mut t, "ok_tup", vec![], TypeId::I32, vec![
        (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: t_sym, mutable: false, ty: tup_ty, init: t_init }, sp),
        (StmtView::Return(t0), sp),
    ]);
    let (bs, bl) = t.pod.push_stmts(&[
        (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: h, mutable: false, ty: hold_ty, init: h_init }, sp),
        (StmtView::Assign { target: out, value: hv }, sp),
    ]);
    let blk = t.pod.push_expr(ExprView::Block { stmt_start: bs, stmt_len: bl as u16, tail: ExprId::NONE }, sp);
    let out_e = t.pod.push_expr(ExprView::Var(out), sp);
    add_fn(&mut t, "ok_outer_store", vec![], TypeId::I32, vec![
        (StmtView::Let { name: out, mutable: true, ty: TypeId::I32, init: k0 }, sp),
        (StmtView::Expr(blk), sp),
        (StmtView::Return(out_e), sp),
    ]);
    let rep_ok = SemaAnalyzer::analyze(&t);
    assert!(rep_ok.is_ok(), "scalar field on ref struct/tuple must not emit E0515/E0597: {:?}", rep_ok.diagnostics);

    // Negative: returning h.p still triggers E0515
    let hp = t.pod.push_expr(ExprView::FieldAccess { base: h_e, field: pf }, sp);
    let bf = add_fn(&mut t, "bad_ref", vec![], TypeId::MUT_REF_I32, vec![
        (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: k1 }, sp),
        (StmtView::Let { name: h, mutable: false, ty: hold_ty, init: h_init }, sp),
        (StmtView::Return(hp), sp),
    ]);
    t.set_fn_ret_borrow(bf, Some(BorrowKind::Mutable));
    let rep_bad = SemaAnalyzer::analyze(&t);
    assert!(rep_bad.diagnostics.iter().any(|d| d.code == "E0515"), "expected E0515 for h.p: {:?}", rep_bad.diagnostics);
}

#[test]
fn test_r22_new5_unresolved_clone_and_self_call_rejected_e0425() {
    use crate::core::pod_ast::ImportDecl;
    let sp = Span::new(0, 1);
    for callee_name in ["String::clone", "Self::missing"] {
        let mut t = AstTable::default();
        let (ls, lc) = t.pod.push_expr_list(&[]);
        let call = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern(callee_name), list_start: ls, arg_count: lc }, sp);
        add_fn(&mut t, "main", vec![], TypeId::UNIT, vec![(StmtView::Expr(call), sp)]);
        let rep = SemaAnalyzer::analyze(&t);
        assert!(rep.diagnostics.iter().any(|d| d.code == "E0425"), "{callee_name}: expected E0425, got {:?}", rep.diagnostics);
    }

    // With external imports, String::clone and local Struct::clone are STILL rejected, while unknown ext Self::* is allowed
    let mut t_imp = AstTable::default();
    let vm_mod = t_imp.symbols.intern("vm");
    let rpn_item = t_imp.symbols.intern("RpnVm");
    t_imp.imports.push(ImportDecl { module_name: vm_mod, item_name: Some(rpn_item), span: sp });
    let lb_n = t_imp.symbols.intern("LocalBox");
    let vf = t_imp.symbols.intern("v");
    t_imp.structs.push(StructDef {
        name: lb_n, name_span: sp,
        fields: vec![StructFieldDef { name: vf, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp }],
        size_bytes: 4, align_bytes: 4, total_slots: 1, is_copy: true, span: sp,
    });
    let (ls, lc) = t_imp.pod.push_expr_list(&[]);
    let c1 = t_imp.pod.push_expr(ExprView::Call { callee: t_imp.symbols.intern("String::clone"), list_start: ls, arg_count: lc }, sp);
    let c2 = t_imp.pod.push_expr(ExprView::Call { callee: t_imp.symbols.intern("LocalBox::clone"), list_start: ls, arg_count: lc }, sp);
    add_fn(&mut t_imp, "main", vec![], TypeId::UNIT, vec![(StmtView::Expr(c1), sp), (StmtView::Expr(c2), sp)]);
    let rep_imp = SemaAnalyzer::analyze(&t_imp);
    assert_eq!(rep_imp.diagnostics.iter().filter(|d| d.code == "E0425").count(), 2, "expected 2 E0425: {:?}", rep_imp.diagnostics);

    let mut t_ext_ok = AstTable::default();
    let vm2 = t_ext_ok.symbols.intern("vm");
    let rpn2 = t_ext_ok.symbols.intern("RpnVm");
    t_ext_ok.imports.push(ImportDecl { module_name: vm2, item_name: Some(rpn2), span: sp });
    let (ls2, lc2) = t_ext_ok.pod.push_expr_list(&[]);
    let c_ok = t_ext_ok.pod.push_expr(ExprView::Call { callee: t_ext_ok.symbols.intern("Self::eval_bytecode"), list_start: ls2, arg_count: lc2 }, sp);
    add_fn(&mut t_ext_ok, "main", vec![], TypeId::UNIT, vec![(StmtView::Expr(c_ok), sp)]);
    let rep_ext_ok = SemaAnalyzer::analyze(&t_ext_ok);
    assert!(rep_ext_ok.is_ok(), "external import Self:: method call should pass: {:?}", rep_ext_ok.diagnostics);
}