use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn bind1(a: SymbolId) -> [SymbolId; 8] {
    [
        a,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn bind2(a: SymbolId, b: SymbolId) -> [SymbolId; 8] {
    [
        a,
        b,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn call(table: &mut AstTable, name: &str, args: &[ExprId]) -> ExprId {
    let sym = table.symbols.intern(name);
    let (ls, ll) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee: sym,
            list_start: ls,
            arg_count: ll,
        },
        sp(),
    )
}

fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let l = table.pod.push_expr(ExprView::StrLit(table.symbols.intern(lit)), sp());
    call(table, "String::from", &[l])
}

fn assert_audited_o0_o2(t: &AstTable, expected_ret: i32, expected_out: &str) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("VM execution failed");
        assert_eq!(ret, expected_ret, "ret mismatch at {:?}", opt);
        assert_eq!(out, expected_out, "stdout mismatch at {:?}", opt);
        assert_eq!(audit.live_allocs, 0, "live_allocs leak at {:?}", opt);
        assert_eq!(audit.live_bytes, 0, "live_bytes leak at {:?}", opt);
        assert_eq!(audit.double_frees, 0, "double_free at {:?}", opt);
        assert_eq!(audit.use_after_frees, 0, "use_after_free at {:?}", opt);
    }
}

fn setup_drop_probe(t: &mut AstTable) -> TypeId {
    let probe_name = t.symbols.intern("DropProbe");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: probe_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f_id,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f_buf,
                ty: TypeId::VEC_I32,
                offset_bytes: 4,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(sidx, true);

    let self_sym = t.symbols.intern("self");
    let d_lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("D:")), sp());
    let self_var = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let self_id = t.pod.push_expr(ExprView::FieldAccess { base: self_var, field: f_id }, sp());
    let (ds, dl) = t.pod.push_stmts(&[
        (StmtView::Print { value: d_lit, newline: false }, sp()),
        (StmtView::Print { value: self_id, newline: true }, sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("DropProbe::drop"),
        name_span: sp(),
        params: vec![(self_sym, TypeId::struct_type(sidx as u32))],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(sidx),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ds,
        stmt_len: dl,
        span: sp(),
    });

    let id_param = t.symbols.intern("id");
    let v_sym = t.symbols.intern("v");
    let v_new = call(t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let id_var = t.pod.push_expr(ExprView::Var(id_param), sp());
    let push_id = call(t, "Vec::push", &[v_var, id_var]);
    let (pl, pll) = t.pod.push_expr_list(&[id_var, v_var]);
    let p_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: probe_name,
            list_start: pl,
            list_len: pll,
        },
        sp(),
    );
    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
        (StmtView::Expr(push_id), sp()),
        (StmtView::Return(p_init), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("make_probe"),
        name_span: sp(),
        params: vec![(id_param, TypeId::I32)],
        return_ty: TypeId::struct_type(sidx as u32),
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });
    TypeId::struct_type(sidx as u32)
}

#[test]
fn test_field_access_after_slice_index_on_multi_field_struct_vec_loads_target_field() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Item");
    let box_name = t.symbols.intern("Boxed");
    let outer_name = t.symbols.intern("Outer");
    let f_id = t.symbols.intern("id");
    let f_val = t.symbols.intern("val");
    let f_items = t.symbols.intern("items");
    let f_boxes = t.symbols.intern("boxes");

    // Item { id: i32 (slot 0), val: i32 (slot 1) }
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_val, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(0);
    let vec_item_ty = TypeId::vec_of(item_ty);

    // Boxed { items: Vec<Item> (slots 0..4) }
    t.structs.push(StructDef {
        name: box_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_items,
            ty: vec_item_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let box_ty = TypeId::struct_type(1);
    let vec_box_ty = TypeId::vec_of(box_ty);

    // Outer { boxes: Vec<Boxed> (slots 0..4) }
    t.structs.push(StructDef {
        name: outer_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_boxes,
            ty: vec_box_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let outer_ty = TypeId::struct_type(2);

    let items_sym = t.symbols.intern("items");
    let b_sym = t.symbols.intern("b");
    let boxes_sym = t.symbols.intern("boxes");
    let o_sym = t.symbols.intern("o");
    let items_new = call(&mut t, "Vec::new", &[]);
    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());
    let c300 = t.pod.push_expr(ExprView::IntLit(300), sp());
    let (il1, ill1) = t.pod.push_expr_list(&[c10, c99]);
    let item1 = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: il1, list_len: ill1 }, sp());
    let (il2, ill2) = t.pod.push_expr_list(&[c20, c300]);
    let item2 = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: il2, list_len: ill2 }, sp());
    let push_i1 = call(&mut t, "Vec::push", &[items_var, item1]);
    let push_i2 = call(&mut t, "Vec::push", &[items_var, item2]);
    let (bl, bll) = t.pod.push_expr_list(&[items_var]);
    let b_init = t.pod.push_expr(ExprView::StructInit { struct_name: box_name, list_start: bl, list_len: bll }, sp());

    let boxes_new = call(&mut t, "Vec::new", &[]);
    let boxes_var = t.pod.push_expr(ExprView::Var(boxes_sym), sp());
    let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let push_b = call(&mut t, "Vec::push", &[boxes_var, b_var]);
    let (ol, oll) = t.pod.push_expr_list(&[boxes_var]);
    let o_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: ol, list_len: oll }, sp());

    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let o_boxes = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_boxes }, sp());
    let o_b0 = t.pod.push_expr(ExprView::SliceIndex { base: o_boxes, index: c0 }, sp());
    let o_b0_items = t.pod.push_expr(ExprView::FieldAccess { base: o_b0, field: f_items }, sp());
    let o_b0_i0 = t.pod.push_expr(ExprView::SliceIndex { base: o_b0_items, index: c0 }, sp());
    let o_b0_i1 = t.pod.push_expr(ExprView::SliceIndex { base: o_b0_items, index: c1 }, sp());
    let val0 = t.pod.push_expr(ExprView::FieldAccess { base: o_b0_i0, field: f_val }, sp());
    let val1 = t.pod.push_expr(ExprView::FieldAccess { base: o_b0_i1, field: f_val }, sp());
    let id0 = t.pod.push_expr(ExprView::FieldAccess { base: o_b0_i0, field: f_id }, sp());
    let sum_a = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: val0, rhs: val1 }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum_a, rhs: id0 }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: items_sym, mutable: true, ty: vec_item_ty, init: items_new }, sp()),
        (StmtView::Expr(push_i1), sp()),
        (StmtView::Expr(push_i2), sp()),
        (StmtView::Let { name: b_sym, mutable: false, ty: box_ty, init: b_init }, sp()),
        (StmtView::Let { name: boxes_sym, mutable: true, ty: vec_box_ty, init: boxes_new }, sp()),
        (StmtView::Expr(push_b), sp()),
        (StmtView::Let { name: o_sym, mutable: false, ty: outer_ty, init: o_init }, sp()),
        (StmtView::Return(total), sp()),
    ]);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let r0 = MirVm::execute_audited(&m0, &[]).unwrap();
    let r2 = MirVm::execute_audited(&m2, &[]).unwrap();
    assert_eq!(r0.0, 409);
    assert_eq!(r2.0, 409);
    assert_eq!(r0.2.live_allocs, 0);
    assert_eq!(r2.2.live_allocs, 0);
}

#[test]
fn test_r5_path_field_assign_nested_user_drop_and_ancestor_drop_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = setup_drop_probe(&mut t);
    let inner_name = t.symbols.intern("Inner");
    let outer_name = t.symbols.intern("Outer");
    let wrap_name = t.symbols.intern("WrapDrop");
    let f_id = t.symbols.intern("id");
    let f_probe = t.symbols.intern("probe");
    let f_name = t.symbols.intern("name");
    let f_inner = t.symbols.intern("inner");
    let f_tag = t.symbols.intern("tag");

    // Inner { id: i32 (0), probe: DropProbe (1..6), name: String (6..10) }, 10 slots
    t.structs.push(StructDef {
        name: inner_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_probe, ty: probe_ty, offset_bytes: 4, slot_index: 1, span: sp() },
            StructFieldDef { name: f_name, ty: TypeId::STRING, offset_bytes: 24, slot_index: 6, span: sp() },
        ],
        size_bytes: 40,
        align_bytes: 4,
        total_slots: 10,
        is_copy: false,
        span: sp(),
    });
    let inner_ty = TypeId::struct_type(1);

    // Outer { inner: Inner (0..10), tag: String (10..14) }, 14 slots
    t.structs.push(StructDef {
        name: outer_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_inner, ty: inner_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_tag, ty: TypeId::STRING, offset_bytes: 40, slot_index: 10, span: sp() },
        ],
        size_bytes: 56,
        align_bytes: 4,
        total_slots: 14,
        is_copy: false,
        span: sp(),
    });
    let outer_ty = TypeId::struct_type(2);

    // WrapDrop { inner: Inner (0..10), id: i32 (10) }, 11 slots, with UserDrop
    t.structs.push(StructDef {
        name: wrap_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_inner, ty: inner_ty, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 40, slot_index: 10, span: sp() },
        ],
        size_bytes: 44,
        align_bytes: 4,
        total_slots: 11,
        is_copy: false,
        span: sp(),
    });
    t.set_struct_has_drop(3, true);
    let wrap_ty = TypeId::struct_type(3);

    let self_sym = t.symbols.intern("self");
    let w_lit = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("W:")), sp());
    let self_var = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let self_id = t.pod.push_expr(ExprView::FieldAccess { base: self_var, field: f_id }, sp());
    let (wds, wdl) = t.pod.push_stmts(&[
        (StmtView::Print { value: w_lit, newline: false }, sp()),
        (StmtView::Print { value: self_id, newline: true }, sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("WrapDrop::drop"),
        name_span: sp(),
        params: vec![(self_sym, wrap_ty)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(3),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: wds,
        stmt_len: wdl,
        span: sp(),
    });

    let o_sym = t.symbols.intern("o");
    let w_sym = t.symbols.intern("w");
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let c90 = t.pod.push_expr(ExprView::IntLit(90), sp());

    let p1 = call(&mut t, "make_probe", &[c1]);
    let s_a = str_from(&mut t, "a");
    let (il1, ill1) = t.pod.push_expr_list(&[c1, p1, s_a]);
    let in1 = t.pod.push_expr(ExprView::StructInit { struct_name: inner_name, list_start: il1, list_len: ill1 }, sp());
    let s_t = str_from(&mut t, "t");
    let (ol, oll) = t.pod.push_expr_list(&[in1, s_t]);
    let o_init = t.pod.push_expr(ExprView::StructInit { struct_name: outer_name, list_start: ol, list_len: oll }, sp());

    let p3 = call(&mut t, "make_probe", &[c3]);
    let s_w0 = str_from(&mut t, "w0");
    let (il2, ill2) = t.pod.push_expr_list(&[c3, p3, s_w0]);
    let in2 = t.pod.push_expr(ExprView::StructInit { struct_name: inner_name, list_start: il2, list_len: ill2 }, sp());
    let (wl, wll) = t.pod.push_expr_list(&[in2, c90]);
    let w_init = t.pod.push_expr(ExprView::StructInit { struct_name: wrap_name, list_start: wl, list_len: wll }, sp());

    let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
    let o_inner = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_inner }, sp());
    let o_inner_id = t.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_id }, sp());
    let o_inner_probe = t.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_probe }, sp());
    let o_inner_name = t.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_name }, sp());

    let w_var = t.pod.push_expr(ExprView::Var(w_sym), sp());
    let w_inner = t.pod.push_expr(ExprView::FieldAccess { base: w_var, field: f_inner }, sp());
    let w_inner_probe = t.pod.push_expr(ExprView::FieldAccess { base: w_inner, field: f_probe }, sp());
    let w_inner_name = t.pod.push_expr(ExprView::FieldAccess { base: w_inner, field: f_name }, sp());

    let p2 = call(&mut t, "make_probe", &[c2]);
    let s_hello = str_from(&mut t, "hello_world");
    let p4 = call(&mut t, "make_probe", &[c4]);
    let s_w1 = str_from(&mut t, "wrap_updated");

    let n_len = call(&mut t, "String::len", &[o_inner_name]);
    let wn_len = call(&mut t, "String::len", &[w_inner_name]);
    let sum1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: o_inner_id, rhs: n_len }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum1, rhs: wn_len }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: o_sym, mutable: true, ty: outer_ty, init: o_init }, sp()),
        (StmtView::Let { name: w_sym, mutable: true, ty: wrap_ty, init: w_init }, sp()),
        (StmtView::PathFieldAssign { target_expr: o_inner_id, value: c42 }, sp()),
        (StmtView::PathFieldAssign { target_expr: o_inner_probe, value: p2 }, sp()),
        (StmtView::PathFieldAssign { target_expr: o_inner_name, value: s_hello }, sp()),
        (StmtView::PathFieldAssign { target_expr: w_inner_probe, value: p4 }, sp()),
        (StmtView::PathFieldAssign { target_expr: w_inner_name, value: s_w1 }, sp()),
        (StmtView::Return(total), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    // 42 + "hello_world".len()(11) + "wrap_updated".len()(12) = 65
    // Drops: D:1 (o.inner.probe overwrite), D:3 (w.inner.probe overwrite),
    // then on exit LIFO: w (W:90 then D:4), o (D:2).
    assert_audited_o0_o2(&t, 65, "D:1\nD:3\nW:90\nD:4\nD:2\n");
}

#[test]
fn test_r5_elem_borrow_origin_mut_field_realloc_and_direct_chain_zero_leak() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Item");
    let f_id = t.symbols.intern("id");
    let f_vals = t.symbols.intern("vals");
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: f_vals, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp() },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(0);
    let vec_item_ty = TypeId::vec_of(item_ty);

    // fn append_two(v: &mut Vec<i32>) { v.push(5); v.push(6); }
    let pv = t.symbols.intern("v");
    let pv_var = t.pod.push_expr(ExprView::Var(pv), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let c6 = t.pod.push_expr(ExprView::IntLit(6), sp());
    let push5 = call(&mut t, "Vec::push", &[pv_var, c5]);
    let push6 = call(&mut t, "Vec::push", &[pv_var, c6]);
    let (fs, fl) = t.pod.push_stmts(&[
        (StmtView::Expr(push5), sp()),
        (StmtView::Expr(push6), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("append_two"),
        name_span: sp(),
        params: vec![(pv, TypeId::VEC_I32)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });
    t.set_fn_param_borrows(0, vec![Some(BorrowKind::Mutable)]);

    let items_sym = t.symbols.intern("items");
    let r_sym = t.symbols.intern("r");
    let pid_sym = t.symbols.intern("pid");
    let items_new = call(&mut t, "Vec::new", &[]);
    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let c42 = t.pod.push_expr(ExprView::IntLit(42), sp());
    let c99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let empty_v = call(&mut t, "Vec::new", &[]);
    let (il, ill) = t.pod.push_expr_list(&[c1, empty_v]);
    let item_init = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: il, list_len: ill }, sp());
    let push_item = call(&mut t, "Vec::push", &[items_var, item_init]);

    // let r = &mut items[0].vals; (starting from empty Vec::new() -> triggers initial 4KB alloc!)
    let b_items = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: items_sym }, sp());
    let idx_0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
    let (ebl, ebll) = t.pod.push_expr_list(&[b_items, idx_0]);
    let eb_call = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("__elem_borrow"), list_start: ebl, arg_count: ebll }, sp());
    let eb_vals = t.pod.push_expr(ExprView::FieldAccess { base: eb_call, field: f_vals }, sp());
    let eb_id = t.pod.push_expr(ExprView::FieldAccess { base: eb_call, field: f_id }, sp());

    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let push_r = call(&mut t, "Vec::push", &[r_var, c99]);

    // Direct chained mutation: items[0].vals.push(77) & append_two(&mut items[0].vals)
    let items_0_vals = t.pod.push_expr(ExprView::FieldAccess { base: idx_0, field: f_vals }, sp());
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let direct_push = call(&mut t, "Vec::push", &[items_0_vals, c77]);
    let call_append = call(&mut t, "append_two", &[eb_vals]);

    let items_0_len = call(&mut t, "Vec::len", &[items_0_vals]);
    let elem0 = t.pod.push_expr(ExprView::SliceIndex { base: items_0_vals, index: c0 }, sp());
    let elem1 = t.pod.push_expr(ExprView::SliceIndex { base: items_0_vals, index: c1 }, sp());
    let elem2 = t.pod.push_expr(ExprView::SliceIndex { base: items_0_vals, index: c2 }, sp());
    let id0 = t.pod.push_expr(ExprView::FieldAccess { base: idx_0, field: f_id }, sp());

    let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: items_0_len, rhs: elem0 }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: elem1 }, sp());
    let s3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s2, rhs: elem2 }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s3, rhs: id0 }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: items_sym, mutable: true, ty: vec_item_ty, init: items_new }, sp()),
        (StmtView::Expr(push_item), sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::UNKNOWN, init: eb_vals }, sp()),
        (StmtView::Expr(push_r), sp()),
        (StmtView::Expr(direct_push), sp()),
        (StmtView::Expr(call_append), sp()),
        (StmtView::Let { name: pid_sym, mutable: false, ty: TypeId::MUT_REF_I32, init: eb_id }, sp()),
        (StmtView::DerefAssign { target: pid_sym, value: c42 }, sp()),
        (StmtView::Return(total), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    // vals = [99, 77, 5, 6] => len=4, elem0=99, elem1=77, elem2=5, id0=42 => 4+99+77+5+42 = 227
    assert_audited_o0_o2(&t, 227, "");
}

#[test]
fn test_r5_elem_borrow_nested_struct_field_vec_s_items_zero_leak() {
    let mut t = AstTable::default();
    let holder_name = t.symbols.intern("Holder");
    let f_items = t.symbols.intern("items");
    let vec_vec_ty = TypeId::vec_of(TypeId::VEC_I32);
    t.structs.push(StructDef {
        name: holder_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_items,
            ty: vec_vec_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let holder_ty = TypeId::struct_type(0);

    let s_sym = t.symbols.intern("s");
    let items_sym = t.symbols.intern("items");
    let r_sym = t.symbols.intern("r");
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c77 = t.pod.push_expr(ExprView::IntLit(77), sp());
    let c88 = t.pod.push_expr(ExprView::IntLit(88), sp());

    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let items_new = call(&mut t, "Vec::new", &[]);
    let empty_inner = call(&mut t, "Vec::new", &[]);
    let push_empty = call(&mut t, "Vec::push", &[items_var, empty_inner]);
    let (hl, hll) = t.pod.push_expr_list(&[items_var]);
    let h_init = t.pod.push_expr(ExprView::StructInit { struct_name: holder_name, list_start: hl, list_len: hll }, sp());

    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_items = t.pod.push_expr(ExprView::FieldAccess { base: s_var, field: f_items }, sp());
    let s_items_0 = t.pod.push_expr(ExprView::SliceIndex { base: s_items, index: c0 }, sp());
    let b_items = t.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Mutable, base: s_sym, field: f_items }, sp());
    let (ebl, ebll) = t.pod.push_expr_list(&[b_items, s_items_0]);
    let eb_s0 = t.pod.push_expr(ExprView::Call { callee: t.symbols.intern("__elem_borrow"), list_start: ebl, arg_count: ebll }, sp());

    let r_var = t.pod.push_expr(ExprView::Var(r_sym), sp());
    let r_push = call(&mut t, "Vec::push", &[r_var, c77]);
    let direct_push = call(&mut t, "Vec::push", &[s_items_0, c88]);
    let len0 = call(&mut t, "Vec::len", &[s_items_0]);
    let v0 = t.pod.push_expr(ExprView::SliceIndex { base: s_items_0, index: c0 }, sp());
    let ret_e = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: len0, rhs: v0 }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: items_sym, mutable: true, ty: vec_vec_ty, init: items_new }, sp()),
        (StmtView::Expr(push_empty), sp()),
        (StmtView::Let { name: s_sym, mutable: true, ty: holder_ty, init: h_init }, sp()),
        (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::UNKNOWN, init: eb_s0 }, sp()),
        (StmtView::Expr(r_push), sp()),
        (StmtView::Expr(direct_push), sp()),
        (StmtView::Return(ret_e), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    // len = 2, v0 = 77 => 79
    assert_audited_o0_o2(&t, 79, "");
}

#[test]
fn test_r5_custom_enum_overwrite_match_destructure_and_try_drop_probe_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = setup_drop_probe(&mut t);

    // enum Holder { One(DropProbe) = 0, Pair(DropProbe, String) = 1, Empty = 2 }
    let holder_name = t.symbols.intern("Holder");
    let v_one = t.symbols.intern("One");
    let v_pair = t.symbols.intern("Pair");
    let v_empty = t.symbols.intern("Empty");
    t.enums.push(EnumDef {
        name: holder_name,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: v_one, name_span: sp(), discriminant: 0, payload_types: vec![probe_ty], span: sp() },
            EnumVariantDef { name: v_pair, name_span: sp(), discriminant: 1, payload_types: vec![probe_ty, TypeId::STRING], span: sp() },
            EnumVariantDef { name: v_empty, name_span: sp(), discriminant: 2, payload_types: Vec::new(), span: sp() },
        ],
        max_payload_slots: 9,
        total_slots: 10,
        span: sp(),
    });
    let holder_ty = TypeId::enum_type(0);

    // enum __Result_DropProbe_i32 { Err(i32) = 0, Ok(DropProbe) = 1 }
    let res_probe_name = t.symbols.intern("__Result_DropProbe_i32");
    let v_err = t.symbols.intern("Err");
    let v_ok = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: res_probe_name,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: v_err, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::I32], span: sp() },
            EnumVariantDef { name: v_ok, name_span: sp(), discriminant: 1, payload_types: vec![probe_ty], span: sp() },
        ],
        max_payload_slots: 5,
        total_slots: 6,
        span: sp(),
    });
    let res_probe_ty = TypeId::enum_type(1);

    // fn step(flag: i32) -> __Result_DropProbe_i32
    let flag_sym = t.symbols.intern("flag");
    let flag_var = t.pod.push_expr(ExprView::Var(flag_sym), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let neg9 = t.pod.push_expr(ExprView::IntLit(-9), sp());
    let p7 = call(&mut t, "make_probe", &[c7]);
    let (okl, okll) = t.pod.push_expr_list(&[p7]);
    let ok_e = t.pod.push_expr(ExprView::EnumInit { enum_name: res_probe_name, variant: v_ok, list_start: okl, payload_len: okll as u8 }, sp());
    let (errl, errll) = t.pod.push_expr_list(&[neg9]);
    let err_e = t.pod.push_expr(ExprView::EnumInit { enum_name: res_probe_name, variant: v_err, list_start: errl, payload_len: errll as u8 }, sp());
    let step_body = t.pod.push_expr(ExprView::If { cond: flag_var, then_expr: ok_e, else_expr: err_e, has_else: true }, sp());
    let (ss, sl) = t.pod.push_stmts(&[(StmtView::Return(step_body), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("step"),
        name_span: sp(),
        params: vec![(flag_sym, TypeId::I32)],
        return_ty: res_probe_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });

    // fn use_try(flag: i32) -> __Result_DropProbe_i32 { let p = step(flag)?; let q = make_probe(p.id + 50); Ok(q) }
    let uf_var = t.pod.push_expr(ExprView::Var(flag_sym), sp());
    let step_call = call(&mut t, "step", &[uf_var]);
    let try_step = t.pod.push_expr(ExprView::Try(step_call), sp());
    let p_sym = t.symbols.intern("p");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let f_id = t.symbols.intern("id");
    let p_id = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_id }, sp());
    let c50 = t.pod.push_expr(ExprView::IntLit(50), sp());
    let q_id = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: p_id, rhs: c50 }, sp());
    let q_probe = call(&mut t, "make_probe", &[q_id]);
    let (ql, qll) = t.pod.push_expr_list(&[q_probe]);
    let ok_q = t.pod.push_expr(ExprView::EnumInit { enum_name: res_probe_name, variant: v_ok, list_start: ql, payload_len: qll as u8 }, sp());
    let (us, ul) = t.pod.push_stmts(&[
        (StmtView::Let { name: p_sym, mutable: false, ty: TypeId::UNKNOWN, init: try_step }, sp()),
        (StmtView::Return(ok_q), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("use_try"),
        name_span: sp(),
        params: vec![(flag_sym, TypeId::I32)],
        return_ty: res_probe_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: us,
        stmt_len: ul,
        span: sp(),
    });

    // main():
    // let mut h = Holder::Pair(make_probe(1), String::from("first"));
    // h = Holder::One(make_probe(2)); // drops D:1 + "first"
    // let v1 = match h { One(p) => p.id, Pair(p, s) => p.id + s.len(), Empty => 0 }; // drops D:2
    // let r1 = match use_try(1) { Ok(q) => q.id, Err(e) => e }; // drops D:7 and D:57
    // let r2 = match use_try(0) { Ok(q) => q.id, Err(e) => e }; // returns -9
    // return v1 + r1 + r2; // 2 + 57 + (-9) = 50
    let h_sym = t.symbols.intern("h");
    let s_sym = t.symbols.intern("s");
    let q_sym = t.symbols.intern("q");
    let e_sym = t.symbols.intern("e");
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());

    let p1 = call(&mut t, "make_probe", &[c1]);
    let s_first = str_from(&mut t, "first");
    let (hl1, hll1) = t.pod.push_expr_list(&[p1, s_first]);
    let h_init = t.pod.push_expr(ExprView::EnumInit { enum_name: holder_name, variant: v_pair, list_start: hl1, payload_len: hll1 as u8 }, sp());

    let p2 = call(&mut t, "make_probe", &[c2]);
    let (hl2, hll2) = t.pod.push_expr_list(&[p2]);
    let h_one = t.pod.push_expr(ExprView::EnumInit { enum_name: holder_name, variant: v_one, list_start: hl2, payload_len: hll2 as u8 }, sp());

    let h_var = t.pod.push_expr(ExprView::Var(h_sym), sp());
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_len = call(&mut t, "String::len", &[s_var]);
    let pair_body = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: p_id, rhs: s_len }, sp());
    let (ha_s, ha_c) = t.pod.push_match_arms(&[
        MatchArm { enum_name: holder_name, variant_name: v_one, is_wildcard: false, bindings: bind1(p_sym), binding_count: 1, body: p_id, span: sp() },
        MatchArm { enum_name: holder_name, variant_name: v_pair, is_wildcard: false, bindings: bind2(p_sym, s_sym), binding_count: 2, body: pair_body, span: sp() },
        MatchArm { enum_name: holder_name, variant_name: v_empty, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: c0, span: sp() },
    ]);
    let v1_expr = t.pod.push_expr(ExprView::Match { scrutinee: h_var, arm_start: ha_s, arm_count: ha_c }, sp());

    let q_var = t.pod.push_expr(ExprView::Var(q_sym), sp());
    let q_id_acc = t.pod.push_expr(ExprView::FieldAccess { base: q_var, field: f_id }, sp());
    let e_var = t.pod.push_expr(ExprView::Var(e_sym), sp());
    let (ra1_s, ra1_c) = t.pod.push_match_arms(&[
        MatchArm { enum_name: res_probe_name, variant_name: v_ok, is_wildcard: false, bindings: bind1(q_sym), binding_count: 1, body: q_id_acc, span: sp() },
        MatchArm { enum_name: res_probe_name, variant_name: v_err, is_wildcard: false, bindings: bind1(e_sym), binding_count: 1, body: e_var, span: sp() },
    ]);
    let try1_call = call(&mut t, "use_try", &[c1]);
    let r1_expr = t.pod.push_expr(ExprView::Match { scrutinee: try1_call, arm_start: ra1_s, arm_count: ra1_c }, sp());
    let (ra2_s, ra2_c) = t.pod.push_match_arms(&[
        MatchArm { enum_name: res_probe_name, variant_name: v_ok, is_wildcard: false, bindings: bind1(q_sym), binding_count: 1, body: q_id_acc, span: sp() },
        MatchArm { enum_name: res_probe_name, variant_name: v_err, is_wildcard: false, bindings: bind1(e_sym), binding_count: 1, body: e_var, span: sp() },
    ]);
    let try0_call = call(&mut t, "use_try", &[c0]);
    let r2_expr = t.pod.push_expr(ExprView::Match { scrutinee: try0_call, arm_start: ra2_s, arm_count: ra2_c }, sp());

    let v1_sym = t.symbols.intern("v1");
    let r1_sym = t.symbols.intern("r1");
    let r2_sym = t.symbols.intern("r2");
    let v1_v = t.pod.push_expr(ExprView::Var(v1_sym), sp());
    let r1_v = t.pod.push_expr(ExprView::Var(r1_sym), sp());
    let r2_v = t.pod.push_expr(ExprView::Var(r2_sym), sp());
    let s12 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: v1_v, rhs: r1_v }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s12, rhs: r2_v }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: h_sym, mutable: true, ty: holder_ty, init: h_init }, sp()),
        (StmtView::Assign { target: h_sym, value: h_one }, sp()),
        (StmtView::Let { name: v1_sym, mutable: false, ty: TypeId::I32, init: v1_expr }, sp()),
        (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::I32, init: r1_expr }, sp()),
        (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::I32, init: r2_expr }, sp()),
        (StmtView::Return(total), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    assert_audited_o0_o2(&t, 50, "D:1\nD:2\nD:7\nD:57\n");
}

#[test]
fn test_r5_match_result_str_err_binding_and_pair_multi_slot_offset_zero_leak() {
    let mut t = AstTable::default();
    let probe_ty = setup_drop_probe(&mut t);

    let holder_name = t.symbols.intern("Holder");
    let v_pair = t.symbols.intern("Pair");
    t.enums.push(EnumDef {
        name: holder_name,
        name_span: sp(),
        variants: vec![EnumVariantDef {
            name: v_pair,
            name_span: sp(),
            discriminant: 0,
            payload_types: vec![probe_ty, TypeId::STRING],
            span: sp(),
        }],
        max_payload_slots: 9,
        total_slots: 10,
        span: sp(),
    });
    let holder_ty = TypeId::enum_type(0);

    let res_str_name = t.symbols.intern("__Result_i32_String");
    let v_err = t.symbols.intern("Err");
    let v_ok = t.symbols.intern("Ok");
    t.enums.push(EnumDef {
        name: res_str_name,
        name_span: sp(),
        variants: vec![
            EnumVariantDef { name: v_err, name_span: sp(), discriminant: 0, payload_types: vec![TypeId::STRING], span: sp() },
            EnumVariantDef { name: v_ok, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp(),
    });
    let res_str_ty = TypeId::enum_type(1);

    // fn fail_with(n: i32) -> __Result_i32_String
    let n_sym = t.symbols.intern("n");
    let n_var = t.pod.push_expr(ExprView::Var(n_sym), sp());
    let zero_e = t.pod.push_expr(ExprView::IntLit(0), sp());
    let is_neg = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: n_var, rhs: zero_e }, sp());
    let bad_s = str_from(&mut t, "bad_neg");
    let (errl, errll) = t.pod.push_expr_list(&[bad_s]);
    let err_init = t.pod.push_expr(ExprView::EnumInit { enum_name: res_str_name, variant: v_err, list_start: errl, payload_len: errll as u8 }, sp());
    let (okl, okll) = t.pod.push_expr_list(&[n_var]);
    let ok_init = t.pod.push_expr(ExprView::EnumInit { enum_name: res_str_name, variant: v_ok, list_start: okl, payload_len: okll as u8 }, sp());
    let fw_body = t.pod.push_expr(ExprView::If { cond: is_neg, then_expr: err_init, else_expr: ok_init, has_else: true }, sp());
    let (fs, fl) = t.pod.push_stmts(&[(StmtView::Return(fw_body), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("fail_with"),
        name_span: sp(),
        params: vec![(n_sym, TypeId::I32)],
        return_ty: res_str_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });

    // fn propagate_str_err(n: i32) -> __Result_i32_String { let x = fail_with(n)?; Ok(x + 1) }
    let x_sym = t.symbols.intern("x");
    let fw_call = call(&mut t, "fail_with", &[n_var]);
    let try_fw = t.pod.push_expr(ExprView::Try(fw_call), sp());
    let x_var = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let x_plus = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: x_var, rhs: c1 }, sp());
    let (ok2l, ok2ll) = t.pod.push_expr_list(&[x_plus]);
    let ok2_init = t.pod.push_expr(ExprView::EnumInit { enum_name: res_str_name, variant: v_ok, list_start: ok2l, payload_len: ok2ll as u8 }, sp());
    let (ps, pl) = t.pod.push_stmts(&[
        (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: try_fw }, sp()),
        (StmtView::Return(ok2_init), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("propagate_str_err"),
        name_span: sp(),
        params: vec![(n_sym, TypeId::I32)],
        return_ty: res_str_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ps,
        stmt_len: pl,
        span: sp(),
    });

    let p_sym = t.symbols.intern("p");
    let s_sym = t.symbols.intern("s");
    let v_sym = t.symbols.intern("v");
    let e_sym = t.symbols.intern("e");
    let f_id = t.symbols.intern("id");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let e_var = t.pod.push_expr(ExprView::Var(e_sym), sp());

    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let p10 = call(&mut t, "make_probe", &[c10]);
    let s_multi = str_from(&mut t, "multi");
    let (hl, hll) = t.pod.push_expr_list(&[p10, s_multi]);
    let h_init = t.pod.push_expr(ExprView::EnumInit { enum_name: holder_name, variant: v_pair, list_start: hl, payload_len: hll as u8 }, sp());
    let h_sym = t.symbols.intern("h");
    let h_var = t.pod.push_expr(ExprView::Var(h_sym), sp());

    let p_id = t.pod.push_expr(ExprView::FieldAccess { base: p_var, field: f_id }, sp());
    let s_len = call(&mut t, "String::len", &[s_var]);
    let pair_sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: p_id, rhs: s_len }, sp());
    let (ha_s, ha_c) = t.pod.push_match_arms(&[MatchArm {
        enum_name: holder_name,
        variant_name: v_pair,
        is_wildcard: false,
        bindings: bind2(p_sym, s_sym),
        binding_count: 2,
        body: pair_sum,
        span: sp(),
    }]);
    let m_pair = t.pod.push_expr(ExprView::Match { scrutinee: h_var, arm_start: ha_s, arm_count: ha_c }, sp());

    let neg3 = t.pod.push_expr(ExprView::IntLit(-3), sp());
    let e_len = call(&mut t, "String::len", &[e_var]);
    let (ra_s, ra_c) = t.pod.push_match_arms(&[
        MatchArm { enum_name: res_str_name, variant_name: v_ok, is_wildcard: false, bindings: bind1(v_sym), binding_count: 1, body: v_var, span: sp() },
        MatchArm { enum_name: res_str_name, variant_name: v_err, is_wildcard: false, bindings: bind1(e_sym), binding_count: 1, body: e_len, span: sp() },
    ]);
    let prop_call = call(&mut t, "propagate_str_err", &[neg3]);
    let m_err = t.pod.push_expr(ExprView::Match { scrutinee: prop_call, arm_start: ra_s, arm_count: ra_c }, sp());
    let total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: m_pair, rhs: m_err }, sp());

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: h_sym, mutable: false, ty: holder_ty, init: h_init }, sp()),
        (StmtView::Return(total), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    // (10 + "multi".len()=5) + "bad_neg".len()=7 = 22
    assert_audited_o0_o2(&t, 22, "D:10\n");
}

#[test]
fn test_r5_print_vec_of_strings_nested_field_and_slice_handle_outputs_text() {
    let mut t = AstTable::default();
    let item_name = t.symbols.intern("Named");
    let f_name = t.symbols.intern("name");
    t.structs.push(StructDef {
        name: item_name,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: f_name,
            ty: TypeId::STRING,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    let item_ty = TypeId::struct_type(0);

    // fn print_slice(s: &str) { println!("{}", s); }
    let ps_sym = t.symbols.intern("s");
    let ps_var = t.pod.push_expr(ExprView::Var(ps_sym), sp());
    let (ps_s, ps_l) = t.pod.push_stmts(&[(StmtView::Print { value: ps_var, newline: true }, sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("print_slice"),
        name_span: sp(),
        params: vec![(ps_sym, TypeId::STR)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ps_s,
        stmt_len: ps_l,
        span: sp(),
    });

    let vs_sym = t.symbols.intern("vs");
    let items_sym = t.symbols.intern("items");
    let owned_sym = t.symbols.intern("owned_s");
    let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
    let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());

    let vs_new = call(&mut t, "Vec::new", &[]);
    let items_new = call(&mut t, "Vec::new", &[]);
    let s_hello = str_from(&mut t, "hello_rux");
    let push_vs = call(&mut t, "Vec::push", &[vs_var, s_hello]);
    let s_elem = str_from(&mut t, "elem_field");
    let (nl, nll) = t.pod.push_expr_list(&[s_elem]);
    let item0 = t.pod.push_expr(ExprView::StructInit { struct_name: item_name, list_start: nl, list_len: nll }, sp());
    let push_item = call(&mut t, "Vec::push", &[items_var, item0]);

    let vs_0 = t.pod.push_expr(ExprView::SliceIndex { base: vs_var, index: c0 }, sp());
    let items_0 = t.pod.push_expr(ExprView::SliceIndex { base: items_var, index: c0 }, sp());
    let items_0_name = t.pod.push_expr(ExprView::FieldAccess { base: items_0, field: f_name }, sp());
    let lit_trim = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("  slice_txt ")), sp());
    let trimmed_slice = call(&mut t, "__rux_str_trim", &[lit_trim]);
    let call_print_slice = call(&mut t, "print_slice", &[trimmed_slice]);

    let owned_var = t.pod.push_expr(ExprView::Var(owned_sym), sp());
    let s_temp_br = str_from(&mut t, "temp_branch");
    let s_borrowed_br = str_from(&mut t, "borrowed_branch");
    let mixed_if = t.pod.push_expr(
        ExprView::If {
            cond: c1,
            then_expr: s_temp_br,
            else_expr: owned_var,
            has_else: true,
        },
        sp(),
    );

    let (ms, ml) = t.pod.push_stmts(&[
        (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vs_new }, sp()),
        (StmtView::Expr(push_vs), sp()),
        (StmtView::Let { name: items_sym, mutable: true, ty: TypeId::vec_of(item_ty), init: items_new }, sp()),
        (StmtView::Expr(push_item), sp()),
        (StmtView::Let { name: owned_sym, mutable: false, ty: TypeId::STRING, init: s_borrowed_br }, sp()),
        (StmtView::Print { value: vs_0, newline: true }, sp()),
        (StmtView::Print { value: items_0_name, newline: true }, sp()),
        (StmtView::Expr(call_print_slice), sp()),
        (StmtView::Print { value: mixed_if, newline: true }, sp()),
        (StmtView::Return(c0), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });

    assert_audited_o0_o2(&t, 0, "hello_rux\nelem_field\nslice_txt\ntemp_branch\n");
}

mod a5_intrinsics;
mod builtin;
