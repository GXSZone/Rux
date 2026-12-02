use super::{
    add_fn_ret as add_fn, push_result_enum, push_tuple2_struct, AstTable, BorrowKind, EnumDef,
    EnumVariantDef, ExprId, ExprView, MatchArm, SemaAnalyzer, Span, StmtView, StructDef,
    StructFieldDef, SymbolId, TypeId,
};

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