use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BorrowKind, OptLevel, Span, TypeId};
use crate::mir::{MirLowerer, MirVm};

#[test]
fn test_r16_mir_nested_tuple_borrowed_string_readonly_zero_leak_and_no_double_free() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let in_name = t.symbols.intern("__Tuple2_i32_String");
    let out_name = t.symbols.intern("__Tuple2_Inner_i32");

    let in_idx = t.structs.len();
    t.structs.push(StructDef {
        name: in_name,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let in_ty = TypeId::struct_type(in_idx as u32);
    let out_idx = t.structs.len();
    t.structs.push(StructDef {
        name: out_name,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: in_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let out_ty = TypeId::struct_type(out_idx as u32);

    let s_sym = t.symbols.intern("s");
    let r_sym = t.symbols.intern("r");
    let inner_sym = t.symbols.intern("inner");
    let tup_sym = t.symbols.intern("tup");

    let hello = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello_rux")), sp);
    let s_init = {
        let (ls, ac) = t.pod.push_expr_list(&[hello]);
        t.pod.push_expr(
            ExprView::Call {
                callee: t.symbols.intern("String::from"),
                list_start: ls,
                arg_count: ac,
            },
            sp,
        )
    };
    let r_init = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_sym,
        },
        sp,
    );
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp);
    let in_init = {
        let (ls, ll) = t.pod.push_expr_list(&[one, r_var]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: in_name,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let in_var = t.pod.push_expr(ExprView::Var(inner_sym), sp);
    let tup_init = {
        let (ls, ll) = t.pod.push_expr_list(&[in_var, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: out_name,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let tup_0_1 = {
        let tv = t.pod.push_expr(ExprView::Var(tup_sym), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp)
    };
    let d_tup = t.pod.push_expr(ExprView::Deref(tup_0_1), sp);
    let len_e = t.pod.push_expr(ExprView::SliceLen(d_tup), sp);

    let (ss, sl) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::STRING, init: r_init }, sp),
        (StmtView::Let { name: inner_sym, mutable: false, ty: in_ty, init: in_init }, sp),
        (StmtView::Let { name: tup_sym, mutable: false, ty: out_ty, init: tup_init }, sp),
        (StmtView::Return(len_e), sp),
    ]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp,
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp,
    });

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _out, audit) = MirVm::execute_audited(&mir, &[]).expect("MirVm must execute cleanly without double-free");
        assert_eq!(ret, 9);
        assert_eq!(audit.live_bytes, 0, "live_bytes must be 0");
        assert_eq!(audit.total_allocs, audit.total_frees, "allocs == frees");
    }
}

#[test]
fn test_r16_mir_copy_nested_tuple_try_zero_leak() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let res_sym = t.symbols.intern("__Result_i32_Str");
    let ok_s = t.symbols.intern("Ok");
    let err_s = t.symbols.intern("Err");
    let res_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: res_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_s, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STR], span: sp },
            EnumVariantDef { name: ok_s, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let res_ty = TypeId::enum_type(res_idx as u32);
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let in_name = t.symbols.intern("__Tuple2_i32_ResCopy");
    let out_name = t.symbols.intern("__Tuple2_InnerCopy_i32");
    let in_idx = t.structs.len();
    t.structs.push(StructDef {
        name: in_name,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: res_ty, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: true,
        span: sp,
    });
    let in_ty = TypeId::struct_type(in_idx as u32);
    let out_idx = t.structs.len();
    t.structs.push(StructDef {
        name: out_name,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: in_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 24, slot_index: 6, span: sp },
        ],
        size_bytes: 28,
        align_bytes: 4,
        total_slots: 7,
        is_copy: true,
        span: sp,
    });
    let out_ty = TypeId::struct_type(out_idx as u32);

    let res_v = t.symbols.intern("res");
    let r_v = t.symbols.intern("r");
    let tup_v = t.symbols.intern("tup");
    let x_v = t.symbols.intern("x");
    let v42 = t.pod.push_expr(ExprView::IntLit(42), sp);
    let ok_init = {
        let (ls, ac) = t.pod.push_expr_list(&[v42]);
        t.pod.push_expr(
            ExprView::EnumInit {
                enum_name: res_sym,
                variant: ok_s,
                list_start: ls,
                payload_len: ac as u8,
            },
            sp,
        )
    };
    let r_bor = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: res_v,
        },
        sp,
    );
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let r_expr = t.pod.push_expr(ExprView::Var(r_v), sp);
    let in_init = {
        let (ls, ll) = t.pod.push_expr_list(&[one, r_expr]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: in_name,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let tup_init = {
        let (ls, ll) = t.pod.push_expr_list(&[in_init, two]);
        t.pod.push_expr(
            ExprView::StructInit {
                struct_name: out_name,
                list_start: ls,
                list_len: ll,
            },
            sp,
        )
    };
    let tup_0_1 = {
        let tv = t.pod.push_expr(ExprView::Var(tup_v), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv, field: f0 }, sp);
        t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp)
    };
    let d_tup = t.pod.push_expr(ExprView::Deref(tup_0_1), sp);
    let try_e = t.pod.push_expr(ExprView::Try(d_tup), sp);
    let x_e = t.pod.push_expr(ExprView::Var(x_v), sp);
    let ok_ret = {
        let (ls, ac) = t.pod.push_expr_list(&[x_e]);
        t.pod.push_expr(
            ExprView::EnumInit {
                enum_name: res_sym,
                variant: ok_s,
                list_start: ls,
                payload_len: ac as u8,
            },
            sp,
        )
    };

    let helper_sym = t.symbols.intern("run_helper");
    let (hs, hl) = t.pod.push_stmts(&[
        (StmtView::Let { name: res_v, mutable: false, ty: res_ty, init: ok_init }, sp),
        (StmtView::Let { name: r_v, mutable: false, ty: res_ty, init: r_bor }, sp),
        (StmtView::Let { name: tup_v, mutable: false, ty: out_ty, init: tup_init }, sp),
        (StmtView::Let { name: x_v, mutable: false, ty: TypeId::I32, init: try_e }, sp),
        (StmtView::Return(ok_ret), sp),
    ]);
    t.functions.push(FunctionDef {
        name: helper_sym,
        name_span: sp,
        params: Vec::new(),
        return_ty: res_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: hs,
        stmt_len: hl,
        span: sp,
    });

    let call_helper = t.pod.push_expr(
        ExprView::Call {
            callee: helper_sym,
            list_start: 0,
            arg_count: 0,
        },
        sp,
    );
    let out_var = t.symbols.intern("out_res");
    let out_e = t.pod.push_expr(ExprView::Var(out_var), sp);
    let try_main = t.pod.push_expr(ExprView::Try(out_e), sp);
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: out_var, mutable: false, ty: res_ty, init: call_helper }, sp),
        (StmtView::Return(try_main), sp),
    ]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp,
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp,
    });

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _out, audit) = MirVm::execute_audited(&mir, &[]).expect("Copy nested tuple ? must succeed");
        assert_eq!(ret, 42);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.total_allocs, audit.total_frees);
    }
}


#[test]
fn test_r18_mir_stmt_move_and_nested_offset0_own_field_zero_leak() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let fs = t.symbols.intern("s");
    let fown = t.symbols.intern("own");
    let finner = t.symbols.intern("inner");
    let ftag = t.symbols.intern("tag");

    // 1. Tuple for StmtView::Move test (R17-NEW-1)
    let tin_sym = t.symbols.intern("__Tuple2_i32_String");
    let tout_sym = t.symbols.intern("__Tuple2_Tin_i32");
    let tin_idx = t.structs.len();
    t.structs.push(StructDef {
        name: tin_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let tin_ty = TypeId::struct_type(tin_idx as u32);
    let tout_idx = t.structs.len();
    t.structs.push(StructDef {
        name: tout_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f0, ty: tin_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let tout_ty = TypeId::struct_type(tout_idx as u32);

    // 2. Inner { s: &String, own: String } & Outer { inner: Inner, tag: i32 } (R17-NEW-2)
    let inner_sym = t.symbols.intern("Inner");
    let inner_idx = t.structs.len();
    t.structs.push(StructDef {
        name: inner_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: fs, ty: TypeId::STRING, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: fown, ty: TypeId::STRING, offset_bytes: 16, slot_index: 4, span: sp },
        ],
        size_bytes: 32,
        align_bytes: 4,
        total_slots: 8,
        is_copy: false,
        span: sp,
    });
    t.set_struct_field_borrows(inner_idx, vec![Some(BorrowKind::Shared), None]);
    let inner_ty = TypeId::struct_type(inner_idx as u32);

    let outer_sym = t.symbols.intern("Outer");
    let outer_idx = t.structs.len();
    t.structs.push(StructDef {
        name: outer_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: finner, ty: inner_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: ftag, ty: TypeId::I32, offset_bytes: 32, slot_index: 8, span: sp },
        ],
        size_bytes: 36,
        align_bytes: 4,
        total_slots: 9,
        is_copy: false,
        span: sp,
    });
    let outer_ty = TypeId::struct_type(outer_idx as u32);

    // Helper fn show(o: Outer) -> i32 { o.tag + (o.inner.own.len() as i32) }
    let o_var = t.symbols.intern("o");
    let show_sym = t.symbols.intern("show");
    let show_ret = {
        let ov1 = t.pod.push_expr(ExprView::Var(o_var), sp);
        let tag_e = t.pod.push_expr(ExprView::FieldAccess { base: ov1, field: ftag }, sp);
        let ov2 = t.pod.push_expr(ExprView::Var(o_var), sp);
        let in_e = t.pod.push_expr(ExprView::FieldAccess { base: ov2, field: finner }, sp);
        let own_e = t.pod.push_expr(ExprView::FieldAccess { base: in_e, field: fown }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[own_e]);
        let len_e = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: ls, arg_count: ac }, sp);
        t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: tag_e, rhs: len_e }, sp)
    };
    let (sh_s, sh_l) = t.pod.push_stmts(&[(StmtView::Return(show_ret), sp)]);
    t.functions.push(FunctionDef {
        name: show_sym,
        name_span: sp,
        params: vec![(o_var, outer_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: sh_s,
        stmt_len: sh_l,
        span: sp,
    });

    // Helper fn read_tup(tp: ((i32, &String), i32)) -> i32 { tp.1 + tp.0.1.len() }
    let tp_var = t.symbols.intern("tp");
    let rt_sym = t.symbols.intern("read_tup");
    let rt_ret = {
        let tv1 = t.pod.push_expr(ExprView::Var(tp_var), sp);
        let t1_e = t.pod.push_expr(ExprView::FieldAccess { base: tv1, field: f1 }, sp);
        let tv2 = t.pod.push_expr(ExprView::Var(tp_var), sp);
        let a = t.pod.push_expr(ExprView::FieldAccess { base: tv2, field: f0 }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f1 }, sp);
        let (ls, ac) = t.pod.push_expr_list(&[b]);
        let len_e = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: ls, arg_count: ac }, sp);
        t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: t1_e, rhs: len_e }, sp)
    };
    let (rt_s, rt_l) = t.pod.push_stmts(&[(StmtView::Return(rt_ret), sp)]);
    t.functions.push(FunctionDef {
        name: rt_sym,
        name_span: sp,
        params: vec![(tp_var, tout_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: rt_s,
        stmt_len: rt_l,
        span: sp,
    });
    let tin_bor_idx = tin_idx;
    t.set_struct_field_borrows(tin_bor_idx, vec![None, Some(BorrowKind::Shared)]);

    let s_var = t.symbols.intern("s");
    let t1_var = t.symbols.intern("t1");
    let t2_var = t.symbols.intern("t2");
    let o_loc_var = t.symbols.intern("o_loc");
    let r1_var = t.symbols.intern("r1");
    let r2_var = t.symbols.intern("r2");

    let mk_str = |tbl: &mut AstTable, txt: &str| {
        let lit = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(txt)), sp);
        let (ls, ac) = tbl.pod.push_expr_list(&[lit]);
        tbl.pod.push_expr(ExprView::Call { callee: tbl.symbols.intern("String::from"), list_start: ls, arg_count: ac }, sp)
    };
    let s_init = mk_str(&mut t, "abc");
    let s_bor = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s_var }, sp);
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let seven = t.pod.push_expr(ExprView::IntLit(7), sp);
    let t1_init = {
        let (ls1, ll1) = t.pod.push_expr_list(&[one, s_bor]);
        let in_e = t.pod.push_expr(ExprView::StructInit { struct_name: tin_sym, list_start: ls1, list_len: ll1 }, sp);
        let (ls2, ll2) = t.pod.push_expr_list(&[in_e, two]);
        t.pod.push_expr(ExprView::StructInit { struct_name: tout_sym, list_start: ls2, list_len: ll2 }, sp)
    };
    let mk_outer = |tbl: &mut AstTable| {
        let own_s = mk_str(tbl, "owned");
        let (ls1, ll1) = tbl.pod.push_expr_list(&[s_bor, own_s]);
        let in_e = tbl.pod.push_expr(ExprView::StructInit { struct_name: inner_sym, list_start: ls1, list_len: ll1 }, sp);
        let (ls2, ll2) = tbl.pod.push_expr_list(&[in_e, seven]);
        tbl.pod.push_expr(ExprView::StructInit { struct_name: outer_sym, list_start: ls2, list_len: ll2 }, sp)
    };
    let o_loc_init = mk_outer(&mut t);
    let o_call_init = mk_outer(&mut t);
    let call_show = {
        let ov = t.pod.push_expr(ExprView::Var(o_var), sp);
        let (ls, ac) = t.pod.push_expr_list(&[ov]);
        t.pod.push_expr(ExprView::Call { callee: show_sym, list_start: ls, arg_count: ac }, sp)
    };
    let call_rt = {
        let tv = t.pod.push_expr(ExprView::Var(t2_var), sp);
        let (ls, ac) = t.pod.push_expr_list(&[tv]);
        t.pod.push_expr(ExprView::Call { callee: rt_sym, list_start: ls, arg_count: ac }, sp)
    };
    let total_ret = {
        let r1v = t.pod.push_expr(ExprView::Var(r1_var), sp);
        let r2v = t.pod.push_expr(ExprView::Var(r2_var), sp);
        let loc_tag = {
            let olv = t.pod.push_expr(ExprView::Var(o_loc_var), sp);
            t.pod.push_expr(ExprView::FieldAccess { base: olv, field: ftag }, sp)
        };
        let sum1 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: r1v, rhs: r2v }, sp);
        t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: sum1, rhs: loc_tag }, sp)
    };

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: s_var, mutable: false, ty: TypeId::STRING, init: s_init }, sp),
        (StmtView::Let { name: t1_var, mutable: false, ty: tout_ty, init: t1_init }, sp),
        (StmtView::Move { source: t1_var, dest: t2_var }, sp),
        (StmtView::Let { name: o_loc_var, mutable: false, ty: outer_ty, init: o_loc_init }, sp),
        (StmtView::Let { name: o_var, mutable: false, ty: outer_ty, init: o_call_init }, sp),
        (StmtView::Let { name: r1_var, mutable: false, ty: TypeId::I32, init: call_show }, sp),
        (StmtView::Let { name: r2_var, mutable: false, ty: TypeId::I32, init: call_rt }, sp),
        (StmtView::Return(total_ret), sp),
    ]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp,
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp,
    });

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _out, audit) = MirVm::execute_audited(&mir, &[]).expect("R18 MIR audited must succeed");
        assert_eq!(ret, (7 + 5) + (2 + 3) + 7);
        assert_eq!(audit.live_bytes, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.total_allocs, audit.total_frees);
    }
}

#[test]
fn test_r19_mir_array_mut_borrow_writeback_len_and_drop_zero_leak() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let (f0, f1) = (t.symbols.intern("_0"), t.symbols.intern("_1"));
    let vec_str = TypeId::vec_of(TypeId::STRING);
    let ref_mut_vec = TypeId::ref_of_elem(vec_str, BorrowKind::Mutable);
    let ref_shr_vec = TypeId::ref_of_elem(vec_str, BorrowKind::Shared);
    let in_name = t.symbols.intern("__Tuple2_i32_MutVecStr");
    let out_name = t.symbols.intern("__Tuple2_In_i32");
    let in_idx = t.structs.len();
    t.structs.push(StructDef {
        name: in_name, name_span: sp, span: sp, size_bytes: 20, align_bytes: 4, total_slots: 5, is_copy: false,
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: ref_mut_vec, offset_bytes: 4, slot_index: 1, span: sp },
        ],
    });
    let in_ty = TypeId::struct_type(in_idx as u32);
    let out_idx = t.structs.len();
    t.structs.push(StructDef {
        name: out_name, name_span: sp, span: sp, size_bytes: 24, align_bytes: 4, total_slots: 6, is_copy: false,
        fields: vec![
            StructFieldDef { name: f0, ty: in_ty, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
    });
    let out_ty = TypeId::struct_type(out_idx as u32);

    let (v1, v2, arr1, arr2, arr3, idx_sym) = (
        t.symbols.intern("v1"), t.symbols.intern("v2"),
        t.symbols.intern("arr1"), t.symbols.intern("arr2"),
        t.symbols.intern("arr3"), t.symbols.intern("i"),
    );
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let mk_s = |tbl: &mut AstTable, lit: &str| {
        let sl = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit)), sp);
        let (l, c) = tbl.pod.push_expr_list(&[sl]);
        tbl.pod.push_expr(ExprView::Call { callee: tbl.symbols.intern("String::from"), list_start: l, arg_count: c }, sp)
    };
    let s_hi = mk_s(&mut t, "hi");
    let s_yo = mk_s(&mut t, "yo");
    let s_new = mk_s(&mut t, "ok");
    let s_add = mk_s(&mut t, "add");
    let bang = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("!")), sp);
    let vec_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let v1_var = t.pod.push_expr(ExprView::Var(v1), sp);
    let v2_var = t.pod.push_expr(ExprView::Var(v2), sp);
    let v1_push0 = { let (l, c) = t.pod.push_expr_list(&[v1_var, s_hi]); t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: l, arg_count: c }, sp) };
    let v2_push0 = { let (l, c) = t.pod.push_expr_list(&[v2_var, s_yo]); t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: l, arg_count: c }, sp) };

    // arr1 = [&mut v1]; arr1[0][0].push_str("!"); arr1[0].push("add"); arr1[0] = &mut v2;
    let v1_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v1 }, sp);
    let v2_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v2 }, sp);
    let arr1_init = { let (l, n) = t.pod.push_expr_list(&[v1_mut]); t.pod.push_expr(ExprView::ArrayLit { list_start: l, list_len: n }, sp) };
    let arr1_push_str = {
        let a = t.pod.push_expr(ExprView::ArrayIndex { base: arr1, index: zero }, sp);
        let b = t.pod.push_expr(ExprView::SliceIndex { base: a, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[b, bang]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::push_str"), list_start: l, arg_count: c }, sp)
    };
    let arr1_push_vec = {
        let a = t.pod.push_expr(ExprView::ArrayIndex { base: arr1, index: zero }, sp);
        let (l, c) = t.pod.push_expr_list(&[a, s_add]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: l, arg_count: c }, sp)
    };

    // arr2 = [((1, &mut v1), 2)]; arr2[0].0.1.push("ok"); arr2[i].0.1.len() (R18-BUG4)
    let arr2_init = {
        let (l1, n1) = t.pod.push_expr_list(&[one, v1_mut]);
        let inn = t.pod.push_expr(ExprView::StructInit { struct_name: in_name, list_start: l1, list_len: n1 }, sp);
        let (l2, n2) = t.pod.push_expr_list(&[inn, two]);
        let out = t.pod.push_expr(ExprView::StructInit { struct_name: out_name, list_start: l2, list_len: n2 }, sp);
        let (la, na) = t.pod.push_expr_list(&[out]);
        t.pod.push_expr(ExprView::ArrayLit { list_start: la, list_len: na }, sp)
    };
    let arr2_push_vec = {
        let a = t.pod.push_expr(ExprView::ArrayIndex { base: arr2, index: zero }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f0 }, sp);
        let c = t.pod.push_expr(ExprView::FieldAccess { base: b, field: f1 }, sp);
        let (l, n) = t.pod.push_expr_list(&[c, s_new]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: l, arg_count: n }, sp)
    };
    let arr2_len = {
        let iv = t.pod.push_expr(ExprView::Var(idx_sym), sp);
        let arr2_v = t.pod.push_expr(ExprView::Var(arr2), sp);
        let a = t.pod.push_expr(ExprView::SliceIndex { base: arr2_v, index: iv }, sp);
        let b = t.pod.push_expr(ExprView::FieldAccess { base: a, field: f0 }, sp);
        let c = t.pod.push_expr(ExprView::FieldAccess { base: b, field: f1 }, sp);
        let (l, n) = t.pod.push_expr_list(&[c]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::len"), list_start: l, arg_count: n }, sp)
    };

    // arr3 = [&v2] (R18-BUG2 no double-free)
    let v2_shr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2 }, sp);
    let arr3_init = { let (l, n) = t.pod.push_expr_list(&[v2_shr]); t.pod.push_expr(ExprView::ArrayLit { list_start: l, list_len: n }, sp) };

    let v1_len = { let (l, n) = t.pod.push_expr_list(&[v1_var]); t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::len"), list_start: l, arg_count: n }, sp) };
    let v1_0_len = {
        let e0 = t.pod.push_expr(ExprView::ArrayIndex { base: v1, index: zero }, sp);
        let (l, n) = t.pod.push_expr_list(&[e0]);
        t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: l, arg_count: n }, sp)
    };
    let sum1 = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: v1_len, rhs: arr2_len }, sp);
    let ret_expr = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: sum1, rhs: v1_0_len }, sp);

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: v1, mutable: true, ty: vec_str, init: vec_new }, sp),
        (StmtView::Let { name: v2, mutable: true, ty: vec_str, init: vec_new }, sp),
        (StmtView::Expr(v1_push0), sp),
        (StmtView::Expr(v2_push0), sp),
        (StmtView::Let { name: idx_sym, mutable: false, ty: TypeId::I32, init: zero }, sp),
        (StmtView::Let { name: arr1, mutable: true, ty: TypeId::array_of(ref_mut_vec, 1), init: arr1_init }, sp),
        (StmtView::Expr(arr1_push_str), sp),
        (StmtView::Expr(arr1_push_vec), sp),
        (StmtView::IndexAssign { base: arr1, index: zero, value: v2_mut }, sp),
        (StmtView::Let { name: arr2, mutable: true, ty: TypeId::array_of(out_ty, 1), init: arr2_init }, sp),
        (StmtView::Expr(arr2_push_vec), sp),
        (StmtView::Let { name: arr3, mutable: false, ty: TypeId::array_of(ref_shr_vec, 1), init: arr3_init }, sp),
        (StmtView::Return(ret_expr), sp),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"), name_span: sp, params: Vec::new(), return_ty: TypeId::I32,
        is_generic: false, receiver_struct: None, receiver_borrow: None, self_read_mask: 0, self_write_mask: 0,
        stmt_start: ms, stmt_len: ml, span: sp,
    });

    // v1.len() = 3 ("hi!", "add", "ok"), arr2[i].0.1.len() = 3, v1[0].len() = 3 => 3 + 3 + 3 = 9
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _out, audit) = MirVm::execute_audited(&mir, &[]).expect("R19 MIR audited must succeed");
        assert_eq!(ret, 9, "expected 3+3+3=9 at {:?}", opt);
        assert_eq!(audit.live_allocs, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.live_bytes, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.double_frees, 0, "double-free at {:?}: {:?}", opt, audit);
        assert_eq!(audit.use_after_frees, 0, "uaf at {:?}: {:?}", opt, audit);
    }
}

#[test]
fn test_r20_mir_ptr_indirect_and_shared_ref_collections_zero_leak() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let ref_mut_i32 = TypeId::ref_of_elem(TypeId::I32, BorrowKind::Mutable);
    let ref_shr_str = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Shared);
    let arr_mut_i32 = TypeId::array_of(ref_mut_i32, 2);
    let vec_mut_i32 = TypeId::vec_of(ref_mut_i32);
    let vec_shr_str = TypeId::vec_of(ref_shr_str);
    let map_i32_str = TypeId::map_of(TypeId::I32, ref_shr_str);

    let some_s = t.symbols.intern("Some");
    let none_s = t.symbols.intern("None");
    let opt_sym = t.symbols.intern("Option");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp, discriminant: 0, payload_types: Vec::new(), span: sp },
            EnumVariantDef { name: some_s, name_span: sp, discriminant: 1, payload_types: vec![ref_shr_str], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });
    let opt_str_ty = TypeId::enum_type(opt_idx as u32);

    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let s1_sym = t.symbols.intern("s1");
    let s2_sym = t.symbols.intern("s2");
    let idx_sym = t.symbols.intern("idx");
    let arr_sym = t.symbols.intern("arr");
    let vm_sym = t.symbols.intern("vm");
    let vs_sym = t.symbols.intern("vs");
    let mp_sym = t.symbols.intern("mp");
    let opt_v = t.symbols.intern("opt_s");
    let rs_sym = t.symbols.intern("rs");

    let one = t.pod.push_expr(ExprView::IntLit(1), sp);
    let two = t.pod.push_expr(ExprView::IntLit(2), sp);
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp);
    let ten = t.pod.push_expr(ExprView::IntLit(10), sp);
    let hundred = t.pod.push_expr(ExprView::IntLit(100), sp);

    let alpha = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp);
    let beta = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("beta")), sp);
    let (ls_a, ac_a) = t.pod.push_expr_list(&[alpha]);
    let s1_init = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::from"), list_start: ls_a, arg_count: ac_a }, sp);
    let (ls_b, ac_b) = t.pod.push_expr_list(&[beta]);
    let s2_init = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::from"), list_start: ls_b, arg_count: ac_b }, sp);

    let a_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a_sym }, sp);
    let b_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: b_sym }, sp);
    let s1_shr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s1_sym }, sp);
    let s2_shr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: s2_sym }, sp);

    let (arr_ls, arr_len) = t.pod.push_expr_list(&[a_mut, b_mut]);
    let arr_init = t.pod.push_expr(ExprView::ArrayLit { list_start: arr_ls, list_len: arr_len }, sp);

    let vec_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::new"), list_start: 0, arg_count: 0 }, sp);
    let map_new = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("HashMap::new"), list_start: 0, arg_count: 0 }, sp);

    let vm_v = t.pod.push_expr(ExprView::Var(vm_sym), sp);
    let (vm_pls, vm_pac) = t.pod.push_expr_list(&[vm_v, a_mut]);
    let vm_push = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: vm_pls, arg_count: vm_pac }, sp);

    let vs_v = t.pod.push_expr(ExprView::Var(vs_sym), sp);
    let (vs_p1s, vs_p1c) = t.pod.push_expr_list(&[vs_v, s1_shr]);
    let vs_push1 = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: vs_p1s, arg_count: vs_p1c }, sp);
    let (vs_p2s, vs_p2c) = t.pod.push_expr_list(&[vs_v, s2_shr]);
    let vs_push2 = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("Vec::push"), list_start: vs_p2s, arg_count: vs_p2c }, sp);

    let mp_v = t.pod.push_expr(ExprView::Var(mp_sym), sp);
    let (mp_is, mp_ic) = t.pod.push_expr_list(&[mp_v, one, s2_shr]);
    let mp_ins = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("HashMap::insert"), list_start: mp_is, arg_count: mp_ic }, sp);

    let idx_v = t.pod.push_expr(ExprView::Var(idx_sym), sp);
    let arr_idx = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: idx_v }, sp);
    let arr_deref = t.pod.push_expr(ExprView::Deref(arr_idx), sp);
    let arr_plus = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: arr_deref, rhs: ten }, sp);

    let vm_idx0 = t.pod.push_expr(ExprView::ArrayIndex { base: vm_sym, index: zero }, sp);
    let vm_deref = t.pod.push_expr(ExprView::Deref(vm_idx0), sp);
    let vm_plus = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: vm_deref, rhs: hundred }, sp);

    let (some_ls, _) = t.pod.push_expr_list(&[s1_shr]);
    let opt_init = t.pod.push_expr(ExprView::EnumInit { enum_name: opt_sym, variant: some_s, list_start: some_ls, payload_len: 1 }, sp);
    let rs_v = t.pod.push_expr(ExprView::Var(rs_sym), sp);
    let (rlen_ls, rlen_ac) = t.pod.push_expr_list(&[rs_v]);
    let rs_len = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: rlen_ls, arg_count: rlen_ac }, sp);
    let (as1, al1) = t.pod.push_match_arms(&[
        crate::core::pod_ast::MatchArm { enum_name: opt_sym, variant_name: some_s, bindings: [rs_sym, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE, crate::core::SymbolId::NONE], binding_count: 1, is_wildcard: false, body: rs_len, span: sp },
        crate::core::pod_ast::MatchArm { enum_name: opt_sym, variant_name: none_s, bindings: [crate::core::SymbolId::NONE; 8], binding_count: 0, is_wildcard: true, body: zero, span: sp },
    ]);
    let opt_scrut = t.pod.push_expr(ExprView::Var(opt_v), sp);
    let opt_match = t.pod.push_expr(ExprView::Match { scrutinee: opt_scrut, arm_start: as1, arm_count: al1 }, sp);

    let vs1 = t.pod.push_expr(ExprView::ArrayIndex { base: vs_sym, index: one }, sp);
    let (vlen_ls, vlen_ac) = t.pod.push_expr_list(&[vs1]);
    let vs1_len = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: vlen_ls, arg_count: vlen_ac }, sp);
    let (mi_ls, mi_ac) = t.pod.push_expr_list(&[mp_v, one]);
    let mp_idx = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("HashMap::index"), list_start: mi_ls, arg_count: mi_ac }, sp);
    let (mlen_ls, mlen_ac) = t.pod.push_expr_list(&[mp_idx]);
    let mp_len = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("String::len"), list_start: mlen_ls, arg_count: mlen_ac }, sp);

    let a_v = t.pod.push_expr(ExprView::Var(a_sym), sp);
    let b_v = t.pod.push_expr(ExprView::Var(b_sym), sp);
    let s_ab = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: a_v, rhs: b_v }, sp);
    let s_vs = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: s_ab, rhs: vs1_len }, sp);
    let s_mp = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: s_vs, rhs: mp_len }, sp);
    let ret_expr = t.pod.push_expr(ExprView::Binary { op: crate::core::BinaryOp::Add, lhs: s_mp, rhs: opt_match }, sp);

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: a_sym, mutable: true, ty: TypeId::I32, init: one }, sp),
        (StmtView::Let { name: b_sym, mutable: true, ty: TypeId::I32, init: two }, sp),
        (StmtView::Let { name: s1_sym, mutable: false, ty: TypeId::STRING, init: s1_init }, sp),
        (StmtView::Let { name: s2_sym, mutable: false, ty: TypeId::STRING, init: s2_init }, sp),
        (StmtView::Let { name: idx_sym, mutable: false, ty: TypeId::I32, init: one }, sp),
        (StmtView::Let { name: arr_sym, mutable: true, ty: arr_mut_i32, init: arr_init }, sp),
        (StmtView::Let { name: vm_sym, mutable: true, ty: vec_mut_i32, init: vec_new }, sp),
        (StmtView::Expr(vm_push), sp),
        (StmtView::IndexAssign { base: arr_sym, index: zero, value: b_mut }, sp),
        (StmtView::PathFieldAssign { target_expr: arr_deref, value: arr_plus }, sp),
        (StmtView::PathFieldAssign { target_expr: vm_deref, value: vm_plus }, sp),
        (StmtView::Let { name: vs_sym, mutable: true, ty: vec_shr_str, init: vec_new }, sp),
        (StmtView::Expr(vs_push1), sp),
        (StmtView::Expr(vs_push2), sp),
        (StmtView::Let { name: mp_sym, mutable: true, ty: map_i32_str, init: map_new }, sp),
        (StmtView::Expr(mp_ins), sp),
        (StmtView::Let { name: opt_v, mutable: false, ty: opt_str_ty, init: opt_init }, sp),
        (StmtView::Return(ret_expr), sp),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"), name_span: sp, params: Vec::new(), return_ty: TypeId::I32,
        is_generic: false, receiver_struct: None, receiver_borrow: None, self_read_mask: 0, self_write_mask: 0,
        stmt_start: ms, stmt_len: ml, span: sp,
    });

    // a=1+100=101, b=2+10=12, vs[1].len()=4, mp[1].len()=4, opt_s.len()=5 => 126
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).expect("R20 MIR audited failed");
        assert_eq!(ret, 126, "unexpected result at {:?}", opt);
        assert_eq!(audit.live_allocs, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.live_bytes, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.double_frees, 0, "double-free at {:?}: {:?}", opt, audit);
        assert_eq!(audit.use_after_frees, 0, "uaf at {:?}: {:?}", opt, audit);
    }
}