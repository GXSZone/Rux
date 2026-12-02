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
