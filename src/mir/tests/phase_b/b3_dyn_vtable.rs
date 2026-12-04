//! Wave B3 unit tests covering `dyn Trait` 16B fat pointer layout,
//! `MirModule::vtables` on-demand population, `DynCoerce` / `DynCall` lowering,
//! optimizer/regalloc handling, and `MirVm` O0/O2 parity.

use crate::core::cold_meta::{DynCallMeta, DynTraitSpec, VTableMeta};
use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, IsaKind, OptLevel, Span, TypeId};
use crate::mir::ir::MirInst;
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn i32_lit(t: &mut AstTable, v: i32) -> ExprId {
    t.pod.push_expr(ExprView::IntLit(v), sp())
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
    t.pod
        .push_expr(ExprView::FieldAccess { base, field: fsym }, sp())
}

fn borrow_expr(t: &mut AstTable, kind: BorrowKind, target: &str) -> ExprId {
    let sym = t.symbols.intern(target);
    t.pod
        .push_expr(ExprView::Borrow { kind, target: sym }, sp())
}

fn raw_addr_expr(t: &mut AstTable, is_mut: bool, target: ExprId) -> ExprId {
    t.pod
        .push_expr(ExprView::RawAddrOf { is_mut, target }, sp())
}

fn struct_init_expr(t: &mut AstTable, struct_name: &str, fields: &[ExprId]) -> ExprId {
    let sname = t.symbols.intern(struct_name);
    let (list_start, list_len) = t.pod.push_expr_list(fields);
    t.pod.push_expr(
        ExprView::StructInit {
            struct_name: sname,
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

fn dyn_coerce_expr(t: &mut AstTable, expr: ExprId, vtable_spec_idx: u32, is_mut: bool) -> ExprId {
    t.pod.push_expr(
        ExprView::DynCoerce {
            expr,
            vtable_spec_idx,
            is_mut,
        },
        sp(),
    )
}

fn dyn_call_expr(
    t: &mut AstTable,
    dyn_call_idx: u32,
    receiver: ExprId,
    args: &[ExprId],
) -> ExprId {
    let (list_start, arg_count) = t.pod.push_expr_list(args);
    t.pod.push_expr(
        ExprView::DynCall {
            dyn_call_idx,
            receiver,
            list_start,
            arg_count,
        },
        sp(),
    )
}

fn let_stmt(t: &mut AstTable, name: &str, mutable: bool, ty: TypeId, init: ExprId) -> (StmtView, Span) {
    let sym = t.symbols.intern(name);
    (
        StmtView::Let {
            name: sym,
            mutable,
            ty,
            init,
        },
        sp(),
    )
}

fn push_struct(
    t: &mut AstTable,
    name: &str,
    fields: Vec<(&str, TypeId, u32, u32)>,
    size_bytes: u32,
    align_bytes: u32,
    total_slots: u32,
    is_copy: bool,
) -> TypeId {
    let idx = t.structs.len() as u32;
    let sname = t.symbols.intern(name);
    let fdefs = fields
        .into_iter()
        .map(|(fname, ty, offset_bytes, slot_index)| StructFieldDef {
            name: t.symbols.intern(fname),
            ty,
            offset_bytes,
            slot_index,
            span: sp(),
        })
        .collect();
    t.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: fdefs,
        size_bytes,
        align_bytes,
        total_slots,
        is_copy,
        span: sp(),
    });
    TypeId::struct_type(idx)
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

fn run_o0_o2_checked(t: &AstTable, expected: i32, expected_vtables: usize) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(t, opt);
        assert_eq!(
            mir.vtables.len(),
            expected_vtables,
            "unexpected vtable count at {:?}",
            opt
        );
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

#[test]
fn test_b3_zero_vtables_when_dyn_unused() {
    let mut t = AstTable::default();
    let ret42 = i32_lit(&mut t, 42);
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        vec![(StmtView::Return(ret42), sp())],
    );
    run_o0_o2_checked(&t, 42, 0);
}

#[test]
fn test_b3_multi_type_dyn_dispatch_and_mut_o0_o2_parity() {
    let mut t = AstTable::default();

    let circle_ty = push_struct(&mut t, "Circle", vec![("r", TypeId::I32, 0, 0)], 4, 4, 1, true);
    let rect_ty = push_struct(
        &mut t,
        "Rect",
        vec![("w", TypeId::I32, 0, 0), ("h", TypeId::I32, 4, 1)],
        8,
        4,
        2,
        true,
    );

    let shape_sym = t.symbols.intern("Shape");
    let dyn_shape_ty = t.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: shape_sym,
        trait_args: vec![],
        assoc_bindings: vec![],
        auto_bounds: vec![],
        lifetime_bound: None,
        span: sp(),
    });
    let ref_dyn_shape = TypeId::ref_of_elem(dyn_shape_ty, BorrowKind::Shared);
    let mut_ref_dyn_shape = TypeId::ref_of_elem(dyn_shape_ty, BorrowKind::Mutable);

    // Circle::score(self: &Circle, scale: i32) -> i32
    let c_self = var_expr(&mut t, "self");
    let c_r = field_expr(&mut t, c_self, "r");
    let c_scale = var_expr(&mut t, "scale");
    let c_prod = bin_expr(&mut t, BinaryOp::Mul, c_r, c_scale);
    push_fn(
        &mut t,
        "Circle_score",
        vec![
            ("self", circle_ty, Some(BorrowKind::Shared)),
            ("scale", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![(StmtView::Return(c_prod), sp())],
    );

    // Circle::bump(self: &mut Circle, delta: i32) -> i32
    let cb_self = var_expr(&mut t, "self");
    let cb_r = field_expr(&mut t, cb_self, "r");
    let cb_delta = var_expr(&mut t, "delta");
    let cb_new_r = bin_expr(&mut t, BinaryOp::Add, cb_r, cb_delta);
    let cb_self_sym = t.symbols.intern("self");
    let cb_r_sym = t.symbols.intern("r");
    let cb_ret_r = field_expr(&mut t, cb_self, "r");
    push_fn(
        &mut t,
        "Circle_bump",
        vec![
            ("self", circle_ty, Some(BorrowKind::Mutable)),
            ("delta", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![
            (
                StmtView::FieldAssign {
                    base: cb_self_sym,
                    field: cb_r_sym,
                    value: cb_new_r,
                },
                sp(),
            ),
            (StmtView::Return(cb_ret_r), sp()),
        ],
    );

    // Rect::score(self: &Rect, scale: i32) -> i32
    let r_self = var_expr(&mut t, "self");
    let r_w = field_expr(&mut t, r_self, "w");
    let r_h = field_expr(&mut t, r_self, "h");
    let r_sum = bin_expr(&mut t, BinaryOp::Add, r_w, r_h);
    let r_scale = var_expr(&mut t, "scale");
    let r_prod = bin_expr(&mut t, BinaryOp::Mul, r_sum, r_scale);
    push_fn(
        &mut t,
        "Rect_score",
        vec![
            ("self", rect_ty, Some(BorrowKind::Shared)),
            ("scale", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![(StmtView::Return(r_prod), sp())],
    );

    // Rect::bump(self: &mut Rect, delta: i32) -> i32
    let rb_self = var_expr(&mut t, "self");
    let rb_w = field_expr(&mut t, rb_self, "w");
    let rb_delta = var_expr(&mut t, "delta");
    let rb_new_w = bin_expr(&mut t, BinaryOp::Add, rb_w, rb_delta);
    let rb_self_sym = t.symbols.intern("self");
    let rb_w_sym = t.symbols.intern("w");
    let rb_w2 = field_expr(&mut t, rb_self, "w");
    let rb_h2 = field_expr(&mut t, rb_self, "h");
    let rb_sum = bin_expr(&mut t, BinaryOp::Add, rb_w2, rb_h2);
    push_fn(
        &mut t,
        "Rect_bump",
        vec![
            ("self", rect_ty, Some(BorrowKind::Mutable)),
            ("delta", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![
            (
                StmtView::FieldAssign {
                    base: rb_self_sym,
                    field: rb_w_sym,
                    value: rb_new_w,
                },
                sp(),
            ),
            (StmtView::Return(rb_sum), sp()),
        ],
    );

    let score_sym = t.symbols.intern("score");
    let bump_sym = t.symbols.intern("bump");
    let c_vt_idx = t.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_Circle_Shape".to_string(),
        concrete_ty: circle_ty,
        dyn_ty: dyn_shape_ty,
        trait_name: shape_sym,
        drop_fn_name: None,
        method_fn_names: vec![
            t.symbols.intern("Circle_score"),
            t.symbols.intern("Circle_bump"),
        ],
        concrete_size: 4,
        concrete_align: 4,
        span: sp(),
    });
    let r_vt_idx = t.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_Rect_Shape".to_string(),
        concrete_ty: rect_ty,
        dyn_ty: dyn_shape_ty,
        trait_name: shape_sym,
        drop_fn_name: None,
        method_fn_names: vec![
            t.symbols.intern("Rect_score"),
            t.symbols.intern("Rect_bump"),
        ],
        concrete_size: 8,
        concrete_align: 4,
        span: sp(),
    });

    let call_score_idx = t.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_shape_ty,
        trait_name: shape_sym,
        method_name: score_sym,
        method_slot: 0,
        receiver_borrow: BorrowKind::Shared,
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        span: sp(),
    });
    let call_bump_idx = t.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_shape_ty,
        trait_name: shape_sym,
        method_name: bump_sym,
        method_slot: 1,
        receiver_borrow: BorrowKind::Mutable,
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        span: sp(),
    });

    // eval_shape(s: &dyn Shape, k: i32) -> i32
    let es_s = var_expr(&mut t, "s");
    let es_k = var_expr(&mut t, "k");
    let es_call = dyn_call_expr(&mut t, call_score_idx, es_s, &[es_k]);
    push_fn(
        &mut t,
        "eval_shape",
        vec![("s", ref_dyn_shape, None), ("k", TypeId::I32, None)],
        TypeId::I32,
        vec![(StmtView::Return(es_call), sp())],
    );

    // main() -> i32
    let lit3 = i32_lit(&mut t, 3);
    let c_init = struct_init_expr(&mut t, "Circle", &[lit3]);
    let lit4 = i32_lit(&mut t, 4);
    let lit5 = i32_lit(&mut t, 5);
    let r_init = struct_init_expr(&mut t, "Rect", &[lit4, lit5]);

    let c_borrow = borrow_expr(&mut t, BorrowKind::Shared, "c");
    let sc_init = dyn_coerce_expr(&mut t, c_borrow, c_vt_idx, false);
    let r_borrow = borrow_expr(&mut t, BorrowKind::Shared, "r");
    let sr_init = dyn_coerce_expr(&mut t, r_borrow, r_vt_idx, false);

    let sc_var = var_expr(&mut t, "sc");
    let k10 = i32_lit(&mut t, 10);
    let v1_init = call_expr(&mut t, "eval_shape", &[sc_var, k10]); // 3 * 10 = 30

    let sr_var = var_expr(&mut t, "sr");
    let k2 = i32_lit(&mut t, 2);
    let v2_init = call_expr(&mut t, "eval_shape", &[sr_var, k2]); // (4 + 5) * 2 = 18

    let c_mut_borrow = borrow_expr(&mut t, BorrowKind::Mutable, "c");
    let mc_init = dyn_coerce_expr(&mut t, c_mut_borrow, c_vt_idx, true);
    let mc_var = var_expr(&mut t, "mc");
    let d7 = i32_lit(&mut t, 7);
    let v3_init = dyn_call_expr(&mut t, call_bump_idx, mc_var, &[d7]); // c.r = 10, returns 10

    let c_var = var_expr(&mut t, "c");
    let c_after = field_expr(&mut t, c_var, "r"); // 10

    let v1_var = var_expr(&mut t, "v1");
    let v2_var = var_expr(&mut t, "v2");
    let v3_var = var_expr(&mut t, "v3");
    let sum1 = bin_expr(&mut t, BinaryOp::Add, v1_var, v2_var);
    let sum2 = bin_expr(&mut t, BinaryOp::Add, sum1, v3_var);
    let sum3 = bin_expr(&mut t, BinaryOp::Add, sum2, c_after);

    let main_stmts = vec![
        let_stmt(&mut t, "c", true, circle_ty, c_init),
        let_stmt(&mut t, "r", false, rect_ty, r_init),
        let_stmt(&mut t, "sc", false, ref_dyn_shape, sc_init),
        let_stmt(&mut t, "sr", false, ref_dyn_shape, sr_init),
        let_stmt(&mut t, "v1", false, TypeId::I32, v1_init),
        let_stmt(&mut t, "v2", false, TypeId::I32, v2_init),
        let_stmt(&mut t, "mc", true, mut_ref_dyn_shape, mc_init),
        let_stmt(&mut t, "v3", false, TypeId::I32, v3_init),
        (StmtView::Return(sum3), sp()),
    ];
    push_fn(&mut t, "main", vec![], TypeId::I32, main_stmts);

    run_o0_o2_checked(&t, 68, 2);

    // Verify MIR contains VTableAddr + VTableLoadMethod + CallIndirect and regalloc handles both ISAs.
    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        assert!(mir.functions.iter().any(|f| f
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::VTableAddr { .. }))));
        assert!(mir.functions.iter().any(|f| f
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::VTableLoadMethod { .. }))));
        assert!(mir.functions.iter().any(|f| f
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::CallIndirect { .. }))));
        for func in &mir.functions {
            let plan_x86 = LinearScanRegAlloc::allocate_fn(func, IsaKind::X86_64);
            let plan_arm = LinearScanRegAlloc::allocate_fn(func, IsaKind::AArch64);
            let has_indirect = func
                .insts
                .iter()
                .any(|i| matches!(i, MirInst::CallIndirect { .. }));
            if has_indirect {
                assert!(plan_x86.has_calls);
                assert!(plan_arm.has_calls);
            }
        }
    }
}

#[test]
fn test_b3_dyn_fat_ptr_struct_field_sret_raw_ptr_and_drop_fn_meta() {
    let mut t = AstTable::default();

    let box_ty = push_struct(&mut t, "Boxed", vec![("val", TypeId::I32, 0, 0)], 4, 4, 1, true);
    let alt_ty = push_struct(&mut t, "Alt", vec![("val", TypeId::I32, 0, 0)], 4, 4, 1, true);

    let iface_sym = t.symbols.intern("Val");
    let dyn_val_ty = t.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: iface_sym,
        trait_args: vec![],
        assoc_bindings: vec![],
        auto_bounds: vec![],
        lifetime_bound: None,
        span: sp(),
    });
    let ref_dyn = TypeId::ref_of_elem(dyn_val_ty, BorrowKind::Shared);
    let ptr_const_dyn = TypeId::raw_ptr_of(dyn_val_ty, false);

    let holder_ty = push_struct(
        &mut t,
        "Holder",
        vec![
            ("item", ref_dyn, 0, 0),
            ("tag", TypeId::I32, 16, 4),
        ],
        24,
        8,
        6,
        true,
    );

    // Dummy drop fn referenced by VTableMeta::drop_fn_name
    let drop_ret = i32_lit(&mut t, 0);
    push_fn(
        &mut t,
        "Boxed_drop",
        vec![("self", box_ty, Some(BorrowKind::Mutable))],
        TypeId::UNIT,
        vec![(StmtView::Return(drop_ret), sp())],
    );

    // Boxed_get(self: &Boxed, addend: i32) -> i32
    let b_self = var_expr(&mut t, "self");
    let b_val = field_expr(&mut t, b_self, "val");
    let b_add = var_expr(&mut t, "addend");
    let b_res = bin_expr(&mut t, BinaryOp::Add, b_val, b_add);
    push_fn(
        &mut t,
        "Boxed_get",
        vec![
            ("self", box_ty, Some(BorrowKind::Shared)),
            ("addend", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![(StmtView::Return(b_res), sp())],
    );

    // Alt_get(self: &Alt, addend: i32) -> i32
    let a_self = var_expr(&mut t, "self");
    let a_val = field_expr(&mut t, a_self, "val");
    let a_add = var_expr(&mut t, "addend");
    let a_mul = bin_expr(&mut t, BinaryOp::Mul, a_val, a_add);
    push_fn(
        &mut t,
        "Alt_get",
        vec![
            ("self", alt_ty, Some(BorrowKind::Shared)),
            ("addend", TypeId::I32, None),
        ],
        TypeId::I32,
        vec![(StmtView::Return(a_mul), sp())],
    );

    let get_sym = t.symbols.intern("get");
    let b_vt_idx = t.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_Boxed_Val".to_string(),
        concrete_ty: box_ty,
        dyn_ty: dyn_val_ty,
        trait_name: iface_sym,
        drop_fn_name: Some(t.symbols.intern("Boxed_drop")),
        method_fn_names: vec![t.symbols.intern("Boxed_get")],
        concrete_size: 4,
        concrete_align: 4,
        span: sp(),
    });
    let a_vt_idx = t.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_Alt_Val".to_string(),
        concrete_ty: alt_ty,
        dyn_ty: dyn_val_ty,
        trait_name: iface_sym,
        drop_fn_name: None,
        method_fn_names: vec![t.symbols.intern("Alt_get")],
        concrete_size: 4,
        concrete_align: 4,
        span: sp(),
    });
    let call_get_idx = t.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_val_ty,
        trait_name: iface_sym,
        method_name: get_sym,
        method_slot: 0,
        receiver_borrow: BorrowKind::Shared,
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        span: sp(),
    });

    // pick(flag: i32, first: &dyn Val, second: &dyn Val) -> &dyn Val  (tests 4-slot SRET)
    let p_flag = var_expr(&mut t, "flag");
    let p_zero = i32_lit(&mut t, 0);
    let p_cond = bin_expr(&mut t, BinaryOp::Ne, p_flag, p_zero);
    let p_first = var_expr(&mut t, "first");
    let p_second = var_expr(&mut t, "second");
    let (then_start, _then_len) = t.pod.push_stmts(&[(StmtView::Return(p_first), sp())]);
    let (_else_start, _else_len) = t.pod.push_stmts(&[(StmtView::Return(p_second), sp())]);
    push_fn(
        &mut t,
        "pick",
        vec![
            ("flag", TypeId::I32, None),
            ("first", ref_dyn, None),
            ("second", ref_dyn, None),
        ],
        ref_dyn,
        vec![
            (
                StmtView::IfStmt {
                    cond: p_cond,
                    then_start,
                    then_len: 1,
                    else_len: 1,
                },
                sp(),
            ),
            (StmtView::Return(p_first), sp()),
        ],
    );

    // main() -> i32
    let lit11 = i32_lit(&mut t, 11);
    let b_init = struct_init_expr(&mut t, "Boxed", &[lit11]);
    let lit5 = i32_lit(&mut t, 5);
    let a_init = struct_init_expr(&mut t, "Alt", &[lit5]);
    let b_ref = borrow_expr(&mut t, BorrowKind::Shared, "b");
    let a_ref = borrow_expr(&mut t, BorrowKind::Shared, "a");
    let db_init = dyn_coerce_expr(&mut t, b_ref, b_vt_idx, false);
    let da_init = dyn_coerce_expr(&mut t, a_ref, a_vt_idx, false);

    let flag0 = i32_lit(&mut t, 0);
    let db_var = var_expr(&mut t, "db");
    let da_var = var_expr(&mut t, "da");
    let picked_init = call_expr(&mut t, "pick", &[flag0, db_var, da_var]); // returns da (Alt{5})
    let picked_var = var_expr(&mut t, "picked");
    let tag7 = i32_lit(&mut t, 7);
    let holder_init = struct_init_expr(&mut t, "Holder", &[picked_var, tag7]);

    let h_var = var_expr(&mut t, "h");
    let h_item = field_expr(&mut t, h_var, "item");
    let h_tag = field_expr(&mut t, h_var, "tag");
    let add4 = i32_lit(&mut t, 4);
    let r1_expr = dyn_call_expr(&mut t, call_get_idx, h_item, &[add4]); // 5 * 4 = 20

    let b_var = var_expr(&mut t, "b");
    let b_raw_addr = raw_addr_expr(&mut t, false, b_var);
    let raw_dyn_init = dyn_coerce_expr(&mut t, b_raw_addr, b_vt_idx, false);
    let raw_d_var = var_expr(&mut t, "raw_d");
    let add9 = i32_lit(&mut t, 9);
    let r2_expr = dyn_call_expr(&mut t, call_get_idx, raw_d_var, &[add9]); // 11 + 9 = 20

    let sum_a = bin_expr(&mut t, BinaryOp::Add, r1_expr, h_tag); // 20 + 7 = 27
    let total = bin_expr(&mut t, BinaryOp::Add, sum_a, r2_expr); // 27 + 20 = 47

    let main_stmts = vec![
        let_stmt(&mut t, "b", false, box_ty, b_init),
        let_stmt(&mut t, "a", false, alt_ty, a_init),
        let_stmt(&mut t, "db", false, ref_dyn, db_init),
        let_stmt(&mut t, "da", false, ref_dyn, da_init),
        let_stmt(&mut t, "picked", false, ref_dyn, picked_init),
        let_stmt(&mut t, "h", false, holder_ty, holder_init),
        let_stmt(&mut t, "raw_d", false, ptr_const_dyn, raw_dyn_init),
        (StmtView::Return(total), sp()),
    ];
    push_fn(&mut t, "main", vec![], TypeId::I32, main_stmts);

    run_o0_o2_checked(&t, 47, 2);

    let mir = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(mir.vtables[0].symbol_name, "__vtable_Boxed_Val");
    assert_eq!(mir.vtables[0].drop_fn.as_deref(), Some("Boxed_drop"));
    assert_eq!(mir.vtables[0].methods, vec!["Boxed_get".to_string()]);
    assert_eq!(mir.vtables[1].symbol_name, "__vtable_Alt_Val");
    assert_eq!(mir.vtables[1].drop_fn, None);
    assert_eq!(mir.vtables[1].methods, vec!["Alt_get".to_string()]);
}
