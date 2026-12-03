use super::super::{
    add_fn_ret as add_fn, push_result_enum, push_tuple2_struct, AstTable, BorrowKind, ExprId,
    ExprView, MatchArm, SemaAnalyzer, Span, StmtView, StructDef, StructFieldDef, SymbolId, TypeId,
};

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
