use crate::core::cold_meta::{ColdReprTarget, FnColdAttr};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use crate::core::{BinaryOp, ExprId, Span, TypeId};
use crate::sema::SemaAnalyzer;

#[test]
fn test_m2b_unsigned_casts_and_assert_in_unit_test_fn() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);

    let a_sym = table.symbols.intern("a");
    let b_sym = table.symbols.intern("b");
    let d_sym = table.symbols.intern("d");
    let fail_fn = table.symbols.intern("__rux_assert_fail");

    let lit_neg1 = table.pod.push_expr(ExprView::IntLit(-1), sp);
    let cast_u32 = table.pod.push_expr(ExprView::Cast { expr: lit_neg1, ty: TypeId::U32 }, sp);
    let a_var = table.pod.push_expr(ExprView::Var(a_sym), sp);
    let lit_ff = table.pod.push_expr(ExprView::IntLit(0xFF), sp);
    let masked = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::BitAnd, lhs: a_var, rhs: lit_ff },
        sp,
    );
    let cast_u8 = table.pod.push_expr(ExprView::Cast { expr: masked, ty: TypeId::U8 }, sp);
    let b_var = table.pod.push_expr(ExprView::Var(b_sym), sp);
    let b_u32 = table.pod.push_expr(ExprView::Cast { expr: b_var, ty: TypeId::U32 }, sp);
    let two = table.pod.push_expr(ExprView::IntLit(2), sp);
    let udiv_e = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::UDiv, lhs: b_u32, rhs: two },
        sp,
    );
    let ushr_e = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::UShr, lhs: udiv_e, rhs: two },
        sp,
    );
    let ult_e = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::ULt, lhs: ushr_e, rhs: a_var },
        sp,
    );

    let line_lit = table.pod.push_expr(ExprView::IntLit(12), sp);
    let (arg_s, arg_c) = table.pod.push_expr_list(&[line_lit]);
    let assert_call = table.pod.push_expr(
        ExprView::Call {
            callee: fail_fn,
            list_start: arg_s,
            arg_count: arg_c,
        },
        sp,
    );
    let (then_s, then_l) = table.pod.push_stmts(&[(StmtView::Expr(assert_call), sp)]);

    let d_var = table.pod.push_expr(ExprView::Var(d_sym), sp);
    let (fs, fl) = table.pod.push_stmts(&[
        (StmtView::Let { name: a_sym, mutable: false, ty: TypeId::U32, init: cast_u32 }, sp),
        (StmtView::Let { name: b_sym, mutable: false, ty: TypeId::U8, init: cast_u8 }, sp),
        (StmtView::Let { name: d_sym, mutable: false, ty: TypeId::BOOL, init: ult_e }, sp),
        (
            StmtView::IfStmt {
                cond: d_var,
                then_start: then_s,
                then_len: then_l as u16,
                else_len: 0,
            },
            sp,
        ),
        (StmtView::Return(ExprId::NONE), sp),
    ]);

    let fn_sym = table.symbols.intern("test_unsigned_math");
    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: sp,
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp,
    });

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.is_ok(),
        "unsigned ops, casts, and __rux_assert_fail in unit fn must pass sema: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_m2b_cast_borrow_use_after_move_detected() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);

    let boxed_sym = table.symbols.intern("Boxed");
    let v_sym = table.symbols.intern("v");
    table.structs.push(StructDef {
        name: boxed_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: v_sym,
            ty: TypeId::VEC_I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });
    let boxed_ty = TypeId::struct_type(0);

    let consume_sym = table.symbols.intern("consume");
    let p_sym = table.symbols.intern("b");
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    let (c_fs, c_fl) = table.pod.push_stmts(&[(StmtView::Return(zero), sp)]);
    table.functions.push(FunctionDef {
        name: consume_sym,
        name_span: sp,
        params: vec![(p_sym, boxed_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: c_fs,
        stmt_len: c_fl,
        span: sp,
    });

    let b_sym = table.symbols.intern("b");
    let x_sym = table.symbols.intern("x");
    let vec_new = table.symbols.intern("Vec::new");
    let (v_as, v_ac) = table.pod.push_expr_list(&[]);
    let init_vec = table.pod.push_expr(
        ExprView::Call { callee: vec_new, list_start: v_as, arg_count: v_ac },
        sp,
    );
    let (s_ls, s_ll) = table.pod.push_expr_list(&[init_vec]);
    let init_box = table.pod.push_expr(
        ExprView::StructInit { struct_name: boxed_sym, list_start: s_ls, list_len: s_ll },
        sp,
    );
    let b_var1 = table.pod.push_expr(ExprView::Var(b_sym), sp);
    let (ca_s, ca_c) = table.pod.push_expr_list(&[b_var1]);
    let call_consume = table.pod.push_expr(
        ExprView::Call { callee: consume_sym, list_start: ca_s, arg_count: ca_c },
        sp,
    );
    let b_var2 = table.pod.push_expr(ExprView::Var(b_sym), sp);
    let b_field = table.pod.push_expr(ExprView::FieldAccess { base: b_var2, field: v_sym }, sp);
    let len_fn = table.symbols.intern("Vec::len");
    let (la_s, la_c) = table.pod.push_expr_list(&[b_field]);
    let call_len = table.pod.push_expr(
        ExprView::Call { callee: len_fn, list_start: la_s, arg_count: la_c },
        sp,
    );
    let cast_u32 = table.pod.push_expr(ExprView::Cast { expr: call_len, ty: TypeId::U32 }, sp);
    let x_var = table.pod.push_expr(ExprView::Var(x_sym), sp);
    let cast_i32 = table.pod.push_expr(ExprView::Cast { expr: x_var, ty: TypeId::I32 }, sp);

    let (bad_fs, bad_fl) = table.pod.push_stmts(&[
        (StmtView::Let { name: b_sym, mutable: false, ty: boxed_ty, init: init_box }, sp),
        (StmtView::Expr(call_consume), sp),
        (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::U32, init: cast_u32 }, sp),
        (StmtView::Return(cast_i32), sp),
    ]);
    let bad_sym = table.symbols.intern("bad");
    table.functions.push(FunctionDef {
        name: bad_sym,
        name_span: sp,
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: bad_fs,
        stmt_len: bad_fl,
        span: sp,
    });

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        !report.is_ok(),
        "use-after-move inside ExprView::Cast must be caught by sema"
    );
    assert!(
        report.diagnostics.iter().any(|e| e.code == "E0382"),
        "expected E0382 inside Cast, got {:?}",
        report.diagnostics
    );
}

fn push_simple_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(crate::core::SymbolId, TypeId)>,
    return_ty: TypeId,
    stmts: &[(StmtView, Span)],
    is_unsafe: bool,
) -> usize {
    let sp = Span::new(0, 10);
    let sym = table.symbols.intern(name);
    let (fs, fl) = table.pod.push_stmts(stmts);
    let fn_idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: sym,
        name_span: sp,
        params,
        return_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp,
    });
    if is_unsafe {
        table.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
    }
    fn_idx
}

#[test]
fn test_a2_unsafe_boundary_e0133_and_nll_preserved_in_unsafe() {
    use crate::core::cold_meta::UnionDef;
    use crate::core::layout::{ReprKind, ReprSpec};
    use crate::core::pod_ast::FunctionSignature;
    use crate::core::BorrowKind;

    let sp = Span::new(0, 10);

    // 1. Safe fn performing raw deref, raw deref assign, unsafe fn call, union read, and ptr::add -> all E0133.
    let mut bad = AstTable::default();
    let u_sym = bad.symbols.intern("Bits");
    let i_fld = bad.symbols.intern("i");
    let f_fld = bad.symbols.intern("f");
    bad.cold.push_union(UnionDef {
        name: u_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: i_fld, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_fld, ty: TypeId::F32, offset_bytes: 0, slot_index: 0, span: sp },
        ],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        repr: ReprSpec::of(ReprKind::C),
        span: sp,
    });
    let u_ty = TypeId::union_type(0);

    let zero = bad.pod.push_expr(ExprView::IntLit(0), sp);
    push_simple_fn(&mut bad, "danger_fn", vec![], TypeId::I32, &[(StmtView::Return(zero), sp)], true);

    let x_sym = bad.symbols.intern("x");
    let p_sym = bad.symbols.intern("p");
    let u_var = bad.symbols.intern("u");
    let x_init = bad.pod.push_expr(ExprView::IntLit(42), sp);
    let x_ref = bad.pod.push_expr(ExprView::Var(x_sym), sp);
    let p_init = bad.pod.push_expr(ExprView::RawAddrOf { is_mut: true, target: x_ref }, sp);
    let p_var1 = bad.pod.push_expr(ExprView::Var(p_sym), sp);
    let deref_p = bad.pod.push_expr(ExprView::Deref(p_var1), sp);
    let p_var2 = bad.pod.push_expr(ExprView::Var(p_sym), sp);
    let deref_lhs = bad.pod.push_expr(ExprView::Deref(p_var2), sp);
    let val_99 = bad.pod.push_expr(ExprView::IntLit(99), sp);
    let danger_sym = bad.symbols.intern("danger_fn");
    let (da_s, da_c) = bad.pod.push_expr_list(&[]);
    let call_danger = bad.pod.push_expr(ExprView::Call { callee: danger_sym, list_start: da_s, arg_count: da_c }, sp);
    let ext_unsafe_sym = bad.symbols.intern("ext_mod::secret_unsafe");
    let (ea_s, ea_c) = bad.pod.push_expr_list(&[]);
    let call_ext = bad.pod.push_expr(ExprView::Call { callee: ext_unsafe_sym, list_start: ea_s, arg_count: ea_c }, sp);
    let add_sym = bad.symbols.intern("ptr::add");
    let p_var3 = bad.pod.push_expr(ExprView::Var(p_sym), sp);
    let one = bad.pod.push_expr(ExprView::IntLit(1), sp);
    let (aa_s, aa_c) = bad.pod.push_expr_list(&[p_var3, one]);
    let call_add = bad.pod.push_expr(ExprView::Call { callee: add_sym, list_start: aa_s, arg_count: aa_c }, sp);

    let u_init = bad.pod.push_expr(ExprView::UnionInit { union_name: u_sym, field: i_fld, value: zero }, sp);
    let u_expr = bad.pod.push_expr(ExprView::Var(u_var), sp);
    let u_read = bad.pod.push_expr(ExprView::FieldAccess { base: u_expr, field: f_fld }, sp);
    let p_ptr_ty = TypeId::raw_ptr_of(TypeId::I32, true);
    let imp_mod = bad.symbols.intern("ext_mod");
    let imp_item = bad.symbols.intern("secret_unsafe");
    bad.imports.push(crate::core::pod_ast::ImportDecl {
        module_name: imp_mod,
        item_name: Some(imp_item),
        span: sp,
    });

    push_simple_fn(
        &mut bad,
        "safe_caller",
        vec![],
        TypeId::UNIT,
        &[
            (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: x_init }, sp),
            (StmtView::Let { name: p_sym, mutable: false, ty: p_ptr_ty, init: p_init }, sp),
            (StmtView::Expr(deref_p), sp),
            (StmtView::RawDerefAssign { ptr_expr: deref_lhs, value: val_99 }, sp),
            (StmtView::Expr(call_danger), sp),
            (StmtView::Expr(call_ext), sp),
            (StmtView::Expr(call_add), sp),
            (StmtView::Let { name: u_var, mutable: true, ty: u_ty, init: u_init }, sp),
            (StmtView::FieldAssign { base: u_var, field: i_fld, value: val_99 }, sp),
            (StmtView::Expr(u_read), sp),
            (StmtView::Return(ExprId::NONE), sp),
        ],
        false,
    );

    let ext_sig = FunctionSignature {
        name_hash: super::super::types::fnv1a_64_str("ext_mod::secret_unsafe"),
        semantic_hash: 0,
        return_ty: TypeId::UNIT.0,
        param_types: [0; 4],
        expr_count: 0,
        stmt_count: 0,
        span_start: 0,
        span_end: 0,
        extra_param_digest: 0,
        self_read_mask: 0,
        self_write_mask: 0,
        param_count: 0,
        is_generic: 0,
        _reserved: FunctionSignature::FN_FLAG_UNSAFE,
    };
    let bad_rep = SemaAnalyzer::analyze_with_external_sigs(&bad, &[ext_sig]);
    let e0133_count = bad_rep.diagnostics.iter().filter(|d| d.code == "E0133").count();
    assert_eq!(
        e0133_count, 6,
        "expected 6 E0133 diagnostics (deref, raw assign, unsafe fn, ext unsafe fn, ptr::add, union read), got {:?}",
        bad_rep.diagnostics
    );

    // 2. Wrapping all 6 unsafe ops inside `ExprView::UnsafeBlock` passes cleanly;
    //    meanwhile safe `&raw const`, `as *const`, `is_null`, `UnionInit`, `u.i = 1`, `SizeOf` pass outside `unsafe`.
    let mut ok = AstTable::default();
    let u_sym2 = ok.symbols.intern("Bits");
    let i_fld2 = ok.symbols.intern("i");
    let f_fld2 = ok.symbols.intern("f");
    ok.cold.push_union(UnionDef {
        name: u_sym2,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: i_fld2, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_fld2, ty: TypeId::F32, offset_bytes: 0, slot_index: 0, span: sp },
        ],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        repr: ReprSpec::of(ReprKind::C),
        span: sp,
    });
    let z2 = ok.pod.push_expr(ExprView::IntLit(0), sp);
    push_simple_fn(&mut ok, "danger_fn", vec![], TypeId::I32, &[(StmtView::Return(z2), sp)], true);
    let x2 = ok.symbols.intern("x");
    let p2 = ok.symbols.intern("p");
    let u2 = ok.symbols.intern("u");
    let sz_v = ok.symbols.intern("sz");
    let x2_init = ok.pod.push_expr(ExprView::IntLit(42), sp);
    let x2_var = ok.pod.push_expr(ExprView::Var(x2), sp);
    let p2_init = ok.pod.push_expr(ExprView::RawAddrOf { is_mut: true, target: x2_var }, sp);
    let p2_var_is_null = ok.pod.push_expr(ExprView::Var(p2), sp);
    let is_null_fn = ok.symbols.intern("ptr::is_null");
    let (in_s, in_c) = ok.pod.push_expr_list(&[p2_var_is_null]);
    let call_is_null = ok.pod.push_expr(ExprView::Call { callee: is_null_fn, list_start: in_s, arg_count: in_c }, sp);
    let u2_init = ok.pod.push_expr(ExprView::UnionInit { union_name: u_sym2, field: i_fld2, value: z2 }, sp);
    let sz_expr = ok.pod.push_expr(ExprView::SizeOf(TypeId::union_type(0)), sp);
    let p2_var_d = ok.pod.push_expr(ExprView::Var(p2), sp);
    let deref_p2 = ok.pod.push_expr(ExprView::Deref(p2_var_d), sp);
    let d_sym2 = ok.symbols.intern("danger_fn");
    let (d2s, d2c) = ok.pod.push_expr_list(&[]);
    let call_d2 = ok.pod.push_expr(ExprView::Call { callee: d_sym2, list_start: d2s, arg_count: d2c }, sp);
    let u2_var_e = ok.pod.push_expr(ExprView::Var(u2), sp);
    let u2_read = ok.pod.push_expr(ExprView::FieldAccess { base: u2_var_e, field: i_fld2 }, sp);
    let (ub_ss, ub_sl) = ok.pod.push_stmts(&[
        (StmtView::Expr(deref_p2), sp),
        (StmtView::Expr(call_d2), sp),
        (StmtView::Expr(u2_read), sp),
    ]);
    let blk = ok.pod.push_expr(ExprView::Block { stmt_start: ub_ss, stmt_len: ub_sl as u16, tail: ExprId::NONE }, sp);
    let unsafe_blk = ok.pod.push_expr(ExprView::UnsafeBlock(blk), sp);
    let val_7 = ok.pod.push_expr(ExprView::IntLit(7), sp);
    push_simple_fn(
        &mut ok,
        "ok_caller",
        vec![],
        TypeId::UNIT,
        &[
            (StmtView::Let { name: x2, mutable: true, ty: TypeId::I32, init: x2_init }, sp),
            (StmtView::Let { name: p2, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: p2_init }, sp),
            // Verify `&raw mut x` does not lock `x` in NLL: reading/assigning `x` stays legal.
            (StmtView::Assign { target: x2, value: val_7 }, sp),
            (StmtView::Expr(call_is_null), sp),
            (StmtView::Let { name: u2, mutable: true, ty: TypeId::union_type(0), init: u2_init }, sp),
            (StmtView::FieldAssign { base: u2, field: i_fld2, value: val_7 }, sp),
            (StmtView::Let { name: sz_v, mutable: false, ty: TypeId::USIZE, init: sz_expr }, sp),
            (StmtView::Expr(unsafe_blk), sp),
            (StmtView::Return(ExprId::NONE), sp),
        ],
        false,
    );
    let ok_rep = SemaAnalyzer::analyze(&ok);
    assert!(ok_rep.is_ok(), "safe ops + unsafe block should pass: {:?}", ok_rep.diagnostics);

    // 3. `unsafe { ... }` must NOT exempt safe `&mut` NLL exclusivity!
    let mut nll = AstTable::default();
    let a = nll.symbols.intern("a");
    let r1 = nll.symbols.intern("r1");
    let r2 = nll.symbols.intern("r2");
    let a_init = nll.pod.push_expr(ExprView::IntLit(1), sp);
    let br1 = nll.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a }, sp);
    let br2 = nll.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: a }, sp);
    let r1_v = nll.pod.push_expr(ExprView::Var(r1), sp);
    let r2_v = nll.pod.push_expr(ExprView::Var(r2), sp);
    let dr1 = nll.pod.push_expr(ExprView::Deref(r1_v), sp);
    let dr2 = nll.pod.push_expr(ExprView::Deref(r2_v), sp);
    let sum = nll.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: dr1, rhs: dr2 }, sp);
    let (ns, nl) = nll.pod.push_stmts(&[
        (StmtView::Let { name: a, mutable: true, ty: TypeId::I32, init: a_init }, sp),
        (StmtView::Let { name: r1, mutable: false, ty: TypeId::MUT_REF_I32, init: br1 }, sp),
        (StmtView::Let { name: r2, mutable: false, ty: TypeId::MUT_REF_I32, init: br2 }, sp),
        (StmtView::Expr(sum), sp),
    ]);
    let nblk = nll.pod.push_expr(ExprView::Block { stmt_start: ns, stmt_len: nl as u16, tail: ExprId::NONE }, sp);
    let nublk = nll.pod.push_expr(ExprView::UnsafeBlock(nblk), sp);
    push_simple_fn(&mut nll, "nll_in_unsafe", vec![], TypeId::UNIT, &[(StmtView::Expr(nublk), sp)], false);
    let nll_rep = SemaAnalyzer::analyze(&nll);
    assert!(
        nll_rep.diagnostics.iter().any(|d| d.code == "E0499"),
        "unsafe block must NOT exempt NLL double &mut borrow: {:?}",
        nll_rep.diagnostics
    );
}

#[test]
fn test_a2_raw_ptr_casts_coercion_repr_and_union_copy() {
    use crate::core::cold_meta::UnionDef;
    use crate::core::layout::{ReprKind, ReprSpec};
    use crate::core::BorrowKind;

    let sp = Span::new(0, 10);
    let mut t = AstTable::default();

    // Invalid union with non-Copy `String` field -> E0740.
    let bad_u = t.symbols.intern("BadUnion");
    let s_fld = t.symbols.intern("s");
    t.cold.push_union(UnionDef {
        name: bad_u,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: s_fld,
            ty: TypeId::STRING,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        repr: ReprSpec::of(ReprKind::C),
        span: sp,
    });

    // Invalid #[repr(transparent)] with two non-ZST fields -> E0690.
    let bad_tr = t.symbols.intern("BadTransparent");
    let f1 = t.symbols.intern("a");
    let f2 = t.symbols.intern("b");
    t.structs.push(StructDef {
        name: bad_tr,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f1, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f2, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp,
    });
    t.cold.set_repr(ColdReprTarget::Struct(0), ReprSpec::of(ReprKind::Transparent));

    let x = t.symbols.intern("x");
    let p_mut = t.symbols.intern("p_mut");
    let p_const = t.symbols.intern("p_const");
    let p_bad_ref = t.symbols.intern("p_bad_ref");
    let p_bad_mut = t.symbols.intern("p_bad_mut");
    let r_bad = t.symbols.intern("r_bad");
    let c_bad = t.symbols.intern("c_bad");

    let x_init = t.pod.push_expr(ExprView::IntLit(5), sp);
    let bx_mut = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: x }, sp);
    let cast_mut = t.pod.push_expr(ExprView::Cast { expr: bx_mut, ty: TypeId::raw_ptr_of(TypeId::I32, true) }, sp);
    let pm_var = t.pod.push_expr(ExprView::Var(p_mut), sp);
    // Implicit *mut T -> *const T allowed!
    let bx_shr = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: x }, sp);
    let pc_var = t.pod.push_expr(ExprView::Var(p_const), sp);
    let pc_var2 = t.pod.push_expr(ExprView::Var(p_const), sp);
    let bx_shr2 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: x }, sp);
    let cast_bad_mut = t.pod.push_expr(ExprView::Cast { expr: bx_shr2, ty: TypeId::raw_ptr_of(TypeId::I32, true) }, sp);

    push_simple_fn(
        &mut t,
        "check_types",
        vec![],
        TypeId::UNIT,
        &[
            (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: x_init }, sp),
            (StmtView::Let { name: p_mut, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: cast_mut }, sp),
            (StmtView::Let { name: p_const, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, false), init: pm_var }, sp),
            // Forbidden: &i32 -> *const i32 implicitly
            (StmtView::Let { name: p_bad_ref, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, false), init: bx_shr }, sp),
            // Forbidden: *const i32 -> *mut i32 implicitly
            (StmtView::Let { name: p_bad_mut, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: pc_var }, sp),
            // Forbidden: *const i32 -> &i32 implicitly
            (StmtView::Let { name: r_bad, mutable: false, ty: TypeId::REF_I32, init: pc_var2 }, sp),
            // Forbidden: &i32 as *mut i32
            (StmtView::Let { name: c_bad, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: cast_bad_mut }, sp),
        ],
        false,
    );

    let rep = SemaAnalyzer::analyze(&t);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0740"), "expected E0740 for non-Copy union field: {:?}", rep.diagnostics);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0690"), "expected E0690 for invalid transparent struct: {:?}", rep.diagnostics);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E0606"), "expected E0606 for `&T as *mut T`: {:?}", rep.diagnostics);
    let e0308_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0308").count();
    assert_eq!(e0308_cnt, 3, "expected 3 E0308 implicit conversion errors, got {:?}", rep.diagnostics);
}
