use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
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
    ret_borrow: Option<BorrowKind>,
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
    t.set_fn_ret_borrow(fn_idx, ret_borrow);
}

fn run_mir_o0_o2(t: &AstTable, expected_ret: i32) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&mir, &[])
            .unwrap_or_else(|e| panic!("MirVm({opt:?}) failed: {e}"));
        assert_eq!(ret, expected_ret, "MirVm({opt:?}) return mismatch");
        assert_eq!(audit.live_allocs, 0, "MirVm({opt:?}) leak: {audit:?}");
        assert_eq!(audit.live_bytes, 0, "MirVm({opt:?}) byte leak: {audit:?}");
        assert_eq!(audit.double_frees, 0, "MirVm({opt:?}) df: {audit:?}");
        assert_eq!(audit.use_after_frees, 0, "MirVm({opt:?}) uaf: {audit:?}");
    }
}

#[test]
fn test_r21_mir_bug1_deref_assign_agg_local_and_noninline_o0_o2() {
    let mut t = AstTable::default();
    let vec_str = TypeId::vec_of(TypeId::STRING);
    let mut_vec_str = TypeId::ref_of_elem(vec_str, BorrowKind::Mutable);
    let vr_sym = t.symbols.intern("vr");
    let depth_sym = t.symbols.intern("depth");
    let nv_sym = t.symbols.intern("nv");
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let one = t.pod.push_expr(ExprView::IntLit(1), sp());
    let vr_e = t.pod.push_expr(ExprView::Var(vr_sym), sp());
    let d_e = t.pod.push_expr(ExprView::Var(depth_sym), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Gt, lhs: d_e, rhs: zero }, sp());
    let d_sub = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_e, rhs: one }, sp());
    let rec_call = call(&mut t, "overwrite_ni", &[vr_e, d_sub]);
    let (ts, tl) = t.pod.push_stmts(&[
        (StmtView::Expr(rec_call), sp()),
        (StmtView::Return(ExprId::NONE), sp()),
    ]);
    let s1_l = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("ni_a")), sp());
    let s1 = call(&mut t, "String::from", &[s1_l]);
    let s2_l = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("ni_b")), sp());
    let s2 = call(&mut t, "String::from", &[s2_l]);
    let nv_init = call(&mut t, "Vec::new", &[]);
    let nv_e = t.pod.push_expr(ExprView::Var(nv_sym), sp());
    let p1 = call(&mut t, "Vec::push", &[nv_e, s1]);
    let p2 = call(&mut t, "Vec::push", &[nv_e, s2]);
    push_fn(
        &mut t,
        "overwrite_ni",
        vec![(vr_sym, mut_vec_str, Some(BorrowKind::Mutable)), (depth_sym, TypeId::I32, None)],
        TypeId::UNIT,
        None,
        vec![
            (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
            (StmtView::Let { name: nv_sym, mutable: true, ty: vec_str, init: nv_init }, sp()),
            (StmtView::Expr(p1), sp()),
            (StmtView::Expr(p2), sp()),
            (StmtView::DerefAssign { target: vr_sym, value: nv_e }, sp()),
        ],
    );

    let a_sym = t.symbols.intern("a");
    let r_sym = t.symbols.intern("r");
    let a_new = call(&mut t, "Vec::new", &[]);
    let a_e = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let old_l = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("old")), sp());
    let old_s = call(&mut t, "String::from", &[old_l]);
    let push_old = call(&mut t, "Vec::push", &[a_e, old_s]);
    let r_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a_sym }, sp());
    let two = t.pod.push_expr(ExprView::IntLit(2), sp());
    let r_e = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let call_ni = call(&mut t, "overwrite_ni", &[r_e, two]);
    let len1_sym = t.symbols.intern("len1");
    let a_len = call(&mut t, "Vec::len", &[a_e]);
    let len1_e = t.pod.push_expr(ExprView::Var(len1_sym), sp());
    let old2_l = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("loc")), sp());
    let old2_s = call(&mut t, "String::from", &[old2_l]);
    let loc_nv = t.symbols.intern("loc_nv");
    let loc_init = call(&mut t, "Vec::new", &[]);
    let loc_e = t.pod.push_expr(ExprView::Var(loc_nv), sp());
    let push_loc = call(&mut t, "Vec::push", &[loc_e, old2_s]);
    let a_len2 = call(&mut t, "Vec::len", &[a_e]);
    let ten = t.pod.push_expr(ExprView::IntLit(10), sp());
    let hi = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: len1_e, rhs: ten }, sp());
    let ans = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: hi, rhs: a_len2 }, sp());
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        vec![
            (StmtView::Let { name: a_sym, mutable: true, ty: vec_str, init: a_new }, sp()),
            (StmtView::Expr(push_old), sp()),
            (StmtView::Let { name: r_sym, mutable: false, ty: mut_vec_str, init: r_init }, sp()),
            (StmtView::Expr(call_ni), sp()),
            (StmtView::Let { name: len1_sym, mutable: false, ty: TypeId::I32, init: a_len }, sp()),
            (StmtView::Let { name: loc_nv, mutable: true, ty: vec_str, init: loc_init }, sp()),
            (StmtView::Expr(push_loc), sp()),
            (StmtView::DerefAssign { target: r_sym, value: loc_e }, sp()),
            (StmtView::Return(ans), sp()),
        ],
    );
    run_mir_o0_o2(&t, 21);
}

#[test]
fn test_r21_mir_rev1_noninline_mut_sret_scalar_and_vec() {
    let mut t = AstTable::default();
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let d_sym = t.symbols.intern("d");
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let one = t.pod.push_expr(ExprView::IntLit(1), sp());
    let a_e = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let b_e = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let d_e = t.pod.push_expr(ExprView::Var(d_sym), sp());
    let cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Gt, lhs: d_e, rhs: zero }, sp());
    let d_sub = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: d_e, rhs: one }, sp());
    let rec = call(&mut t, "pick_i32", &[b_e, a_e, d_sub]);
    let (ts, tl) = t.pod.push_stmts(&[(StmtView::Return(rec), sp())]);
    push_fn(
        &mut t,
        "pick_i32",
        vec![
            (a_sym, TypeId::MUT_REF_I32, Some(BorrowKind::Mutable)),
            (b_sym, TypeId::MUT_REF_I32, Some(BorrowKind::Mutable)),
            (d_sym, TypeId::I32, None),
        ],
        TypeId::I32,
        Some(BorrowKind::Mutable),
        vec![
            (StmtView::IfStmt { cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp()),
            (StmtView::Return(a_e), sp()),
        ],
    );

    let x_sym = t.symbols.intern("x");
    let y_sym = t.symbols.intern("y");
    let rx_sym = t.symbols.intern("rx");
    let v10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let v20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let v99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let bx = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x_sym }, sp());
    let by = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: y_sym }, sp());
    let pcall = call(&mut t, "pick_i32", &[bx, by, one]);
    let x_e = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let y_e = t.pod.push_expr(ExprView::Var(y_sym), sp());
    let sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: x_e, rhs: y_e }, sp());
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        vec![
            (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: v10 }, sp()),
            (StmtView::Let { name: y_sym, mutable: true, ty: TypeId::I32, init: v20 }, sp()),
            (StmtView::Let { name: rx_sym, mutable: true, ty: TypeId::MUT_REF_I32, init: pcall }, sp()),
            (StmtView::DerefAssign { target: rx_sym, value: v99 }, sp()),
            (StmtView::Return(sum), sp()),
        ],
    );
    run_mir_o0_o2(&t, 109);
}

#[test]
fn test_r21_mir_rev3_and_reg1_local_rebind_and_mixed_tuple() {
    let mut t = AstTable::default();
    let x_sym = t.symbols.intern("x");
    let y_sym = t.symbols.intern("y");
    let r_sym = t.symbols.intern("r");
    let ten = t.pod.push_expr(ExprView::IntLit(10), sp());
    let twenty = t.pod.push_expr(ExprView::IntLit(20), sp());
    let v55 = t.pod.push_expr(ExprView::IntLit(55), sp());
    let v99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let bx = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x_sym }, sp());
    let by = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: y_sym }, sp());
    let x_e = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let y_e = t.pod.push_expr(ExprView::Var(y_sym), sp());

    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let tmut_name = t.symbols.intern("__Tuple2_MutRef_i32_i32");
    let tshr_name = t.symbols.intern("__Tuple2_Ref_i32_i32");
    t.structs.push(StructDef {
        name: tmut_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::MUT_REF_I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 8, slot_index: 2, span: sp() },
        ],
        size_bytes: 12,
        align_bytes: 4,
        total_slots: 3,
        is_copy: true,
        span: sp(),
    });
    t.structs.push(StructDef {
        name: tshr_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::REF_I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    let tmut_ty = TypeId::struct_type(0);
    let pair_sym = t.symbols.intern("pair");
    let (ls1, ac1) = t.pod.push_expr_list(&[bx, ten]);
    let p_init = t.pod.push_expr(ExprView::StructInit { struct_name: tmut_name, list_start: ls1, list_len: ac1 }, sp());
    let sx = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: x_sym }, sp());
    let (ls2, ac2) = t.pod.push_expr_list(&[sx, twenty]);
    let p_re = t.pod.push_expr(ExprView::StructInit { struct_name: tshr_name, list_start: ls2, list_len: ac2 }, sp());
    let p_e = t.pod.push_expr(ExprView::Var(pair_sym), sp());
    let p_f0 = t.pod.push_expr(ExprView::FieldAccess { base: p_e, field: f0 }, sp());
    let p_f0_val = t.pod.push_expr(ExprView::Deref(p_f0), sp());
    let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: x_e, rhs: y_e }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: p_f0_val }, sp());
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        vec![
            (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: ten }, sp()),
            (StmtView::Let { name: y_sym, mutable: true, ty: TypeId::I32, init: twenty }, sp()),
            (StmtView::Let { name: r_sym, mutable: true, ty: TypeId::MUT_REF_I32, init: bx }, sp()),
            (StmtView::DerefAssign { target: r_sym, value: v55 }, sp()),
            (StmtView::Assign { target: r_sym, value: by }, sp()),
            (StmtView::DerefAssign { target: r_sym, value: v99 }, sp()),
            (StmtView::Let { name: pair_sym, mutable: true, ty: tmut_ty, init: p_init }, sp()),
            (StmtView::Assign { target: pair_sym, value: p_re }, sp()),
            (StmtView::Return(s2), sp()),
        ],
    );
    // x=55, y=99, *pair.0=55 => 209
    run_mir_o0_o2(&t, 209);
}

#[test]
fn test_r22_new1_new4_arr_str_opt_str_tup_str_o0_o2_zero_leak() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef, MatchArm};
    use crate::core::{SymbolId, TypeKind};

    let mut t = AstTable::default();
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    let tup_name = t.symbols.intern("__Tuple2_str_i32");
    let tup_idx = t.structs.len();
    t.structs.push(StructDef {
        name: tup_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f0, ty: TypeId::STR, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 16, slot_index: 4, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: true,
        span: sp(),
    });
    t.set_struct_field_borrows(tup_idx, vec![Some(BorrowKind::Shared), None]);
    let tup_ty = TypeId::struct_type(tup_idx as u32);

    let opt_name = t.symbols.intern("__Option_str");
    let none_s = t.symbols.intern("None");
    let some_s = t.symbols.intern("Some");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_name,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: none_s, name_span: sp(), discriminant: 0, payload_types: vec![], span: sp() },
            EnumVariantDef { name: some_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::STR], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let opt_ty = TypeId::enum_type(opt_idx as u32);
    let arr_ty = TypeId::array_of(TypeId::STR, 2);

    let sdyn = t.symbols.intern("s_dyn");
    let srep = t.symbols.intern("s_rep");
    let arr = t.symbols.intern("arr");
    let opt = t.symbols.intern("opt");
    let tup = t.symbols.intern("tup");
    let xv = t.symbols.intern("x");
    let ov = t.symbols.intern("o");

    let lit_dyn = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("234567")), sp());
    let lit_rep = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("ABCDEF")), sp());
    let lit_one = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("1")), sp());
    let lit_n = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("n")), sp());
    let sdyn_init = call(&mut t, "String::from", &[lit_dyn]);
    let srep_init = call(&mut t, "String::from", &[lit_rep]);
    let sdyn_e = t.pod.push_expr(ExprView::Var(sdyn), sp());
    let srep_e = t.pod.push_expr(ExprView::Var(srep), sp());
    let sdyn_as = call(&mut t, "String::as_str", &[sdyn_e]);
    let srep_as = call(&mut t, "String::as_str", &[srep_e]);

    let (als, alen) = t.pod.push_expr_list(&[lit_one, sdyn_as]);
    let arr_init = t.pod.push_expr(ExprView::ArrayLit { list_start: als, list_len: alen }, sp());
    let idx1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let (els, elen) = t.pod.push_expr_list(&[sdyn_as]);
    let opt_init = t.pod.push_expr(
        ExprView::EnumInit { enum_name: opt_name, variant: some_s, list_start: els, payload_len: elen as u8 },
        sp(),
    );
    let i7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let (tls, tlen) = t.pod.push_expr_list(&[sdyn_as, i7]);
    let tup_init = t.pod.push_expr(
        ExprView::StructInit { struct_name: tup_name, list_start: tls, list_len: tlen },
        sp(),
    );

    let opt_e = t.pod.push_expr(ExprView::Var(opt), sp());
    let x_e = t.pod.push_expr(ExprView::Var(xv), sp());
    let (ms, mc) = t.pod.push_match_arms(&[
        MatchArm {
            enum_name: opt_name,
            variant_name: some_s,
            is_wildcard: false,
            bindings: [xv, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE],
            binding_count: 1,
            body: x_e,
            span: sp(),
        },
        MatchArm {
            enum_name: opt_name,
            variant_name: none_s,
            is_wildcard: false,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: lit_n,
            span: sp(),
        },
    ]);
    let m_expr = t.pod.push_expr(ExprView::Match { scrutinee: opt_e, arm_start: ms, arm_count: mc }, sp());

    let ov_e = t.pod.push_expr(ExprView::Var(ov), sp());
    let tup_e = t.pod.push_expr(ExprView::Var(tup), sp());
    let tup_f0 = t.pod.push_expr(ExprView::FieldAccess { base: tup_e, field: f0 }, sp());
    let tup_f1 = t.pod.push_expr(ExprView::FieldAccess { base: tup_e, field: f1 }, sp());
    let len_sdyn = call(&mut t, "String::len", &[sdyn_e]);
    let len_o = t.pod.push_expr(ExprView::SliceLen(ov_e), sp());
    let len_t0 = t.pod.push_expr(ExprView::SliceLen(tup_f0), sp());
    let sum1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: len_sdyn, rhs: len_o }, sp());
    let sum2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum1, rhs: len_t0 }, sp());
    let ans = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum2, rhs: tup_f1 }, sp());

    let TypeKind::Array(_, _) = arr_ty.classify() else { unreachable!() };
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        vec![
            (StmtView::Let { name: sdyn, mutable: false, ty: TypeId::STRING, init: sdyn_init }, sp()),
            (StmtView::Let { name: srep, mutable: false, ty: TypeId::STRING, init: srep_init }, sp()),
            (StmtView::Let { name: arr, mutable: true, ty: arr_ty, init: arr_init }, sp()),
            (StmtView::IndexAssign { base: arr, index: idx1, value: srep_as }, sp()),
            (StmtView::Let { name: opt, mutable: false, ty: opt_ty, init: opt_init }, sp()),
            (StmtView::Let { name: tup, mutable: false, ty: tup_ty, init: tup_init }, sp()),
            (StmtView::Let { name: ov, mutable: false, ty: TypeId::STR, init: m_expr }, sp()),
            (StmtView::Return(ans), sp()),
        ],
    );
    // 6 + 6 + 6 + 7 = 25
    run_mir_o0_o2(&t, 25);
}

#[test]
fn test_r22_new2_paren_deref_path_field_and_vec_slice_index_o0_o2() {
    let mut t = AstTable::default();
    let fa = t.symbols.intern("a");
    let fb = t.symbols.intern("b");
    let pair_s = t.symbols.intern("Pair");
    let pair_idx = t.structs.len();
    t.structs.push(StructDef {
        name: pair_s,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: fa, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: fb, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    let pair_ty = TypeId::struct_type(pair_idx as u32);
    let mut_pair = TypeId::ref_of_elem(pair_ty, BorrowKind::Mutable);
    let mut_vec = TypeId::ref_of_elem(TypeId::VEC_I32, BorrowKind::Mutable);

    let p = t.symbols.intern("p");
    let rp = t.symbols.intern("rp");
    let v = t.symbols.intern("v");
    let rv = t.symbols.intern("rv");
    let i1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let i2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let i5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let i10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let i20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let i99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let i0 = t.pod.push_expr(ExprView::IntLit(0), sp());

    let (pls, plen) = t.pod.push_expr_list(&[i1, i2]);
    let p_init = t.pod.push_expr(ExprView::StructInit { struct_name: pair_s, list_start: pls, list_len: plen }, sp());
    let rp_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: p }, sp());
    let rp_e = t.pod.push_expr(ExprView::Var(rp), sp());
    let deref_rp = t.pod.push_expr(ExprView::Deref(rp_e), sp());
    let rp_b = t.pod.push_expr(ExprView::FieldAccess { base: deref_rp, field: fb }, sp());
    let rp_b_plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: rp_b, rhs: i5 }, sp());

    let v_init = call(&mut t, "Vec::new", &[]);
    let v_e = t.pod.push_expr(ExprView::Var(v), sp());
    let push1 = call(&mut t, "Vec::push", &[v_e, i10]);
    let push2 = call(&mut t, "Vec::push", &[v_e, i20]);
    let rv_init = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v }, sp());
    let rv_e = t.pod.push_expr(ExprView::Var(rv), sp());
    let deref_rv = t.pod.push_expr(ExprView::Deref(rv_e), sp());
    let rv_0 = t.pod.push_expr(ExprView::SliceIndex { base: deref_rv, index: i0 }, sp());

    let p_e = t.pod.push_expr(ExprView::Var(p), sp());
    let p_b = t.pod.push_expr(ExprView::FieldAccess { base: p_e, field: fb }, sp());
    let v_0 = t.pod.push_expr(ExprView::ArrayIndex { base: v, index: i0 }, sp());
    let ans = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: p_b, rhs: v_0 }, sp());

    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        vec![
            (StmtView::Let { name: p, mutable: true, ty: pair_ty, init: p_init }, sp()),
            (StmtView::Let { name: rp, mutable: false, ty: mut_pair, init: rp_init }, sp()),
            (StmtView::PathFieldAssign { target_expr: rp_b, value: rp_b_plus }, sp()),
            (StmtView::Let { name: v, mutable: true, ty: TypeId::VEC_I32, init: v_init }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Let { name: rv, mutable: false, ty: mut_vec, init: rv_init }, sp()),
            (StmtView::PathFieldAssign { target_expr: rv_0, value: i99 }, sp()),
            (StmtView::Return(ans), sp()),
        ],
    );
    // p.b = 2 + 5 = 7; v[0] = 99 => 106
    run_mir_o0_o2(&t, 106);
}
