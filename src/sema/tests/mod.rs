//! Unit test suite for `rux::sema` split by feature theme.

use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FnAttrFlags, FunctionDef, MatchArm, StmtView,
    StructDef, StructFieldDef, TraitImplDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId};
use crate::sema::{SemaAnalyzer, SemaReport};

mod a1_float;
mod m2b;
mod r10_generics_arrays;
mod r12_r16_pattern_mut;
mod r16_r18_nested_borrow;
mod r19_r22_escape_guards;
mod r3_r4_borrow_move;
mod r5_r6_path_assign;
mod r6_loop_elem_borrow;
mod r7_r9_sret_pattern;
mod tests;

pub(super) fn bind1(a: SymbolId) -> [SymbolId; 8] {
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

pub(super) fn bind2(a: SymbolId, b: SymbolId) -> [SymbolId; 8] {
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

pub(super) fn push_call(table: &mut AstTable, callee: &str, args: &[ExprId], sp: Span) -> ExprId {
    let csym = table.symbols.intern(callee);
    let (ls, ac) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee: csym,
            list_start: ls,
            arg_count: ac,
        },
        sp,
    )
}

pub(super) fn add_fn_borrows(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    borrows: Vec<Option<BorrowKind>>,
    muts: Vec<bool>,
    stmts: Vec<(StmtView, Span)>,
) -> usize {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: sym,
        name_span: Span::new(0, 4),
        params,
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: Span::new(0, 10),
    });
    if !borrows.is_empty() {
        table.set_fn_param_borrows(idx, borrows);
    }
    if !muts.is_empty() {
        table.set_fn_param_muts(idx, muts);
    }
    idx
}

pub(super) fn add_test_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    return_ty: TypeId,
    is_generic: bool,
    stmts: Vec<(StmtView, Span)>,
) {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    table.functions.push(FunctionDef {
        name: sym,
        name_span: Span::new(1, 10),
        params,
        return_ty,
        is_generic,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: Span::new(1, 30),
    });
}

pub(super) fn add_fn_ret(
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

pub(super) fn setup_guard_pair_table() -> (AstTable, SymbolId, SymbolId, SymbolId, SymbolId, SymbolId) {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);
    let guard_sym = table.symbols.intern("Guard");
    let id_sym = table.symbols.intern("id");
    let buf_sym = table.symbols.intern("buf");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: id_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: buf_sym,
                ty: TypeId::VEC_I32,
                offset_bytes: 8,
                slot_index: 1,
                span: sp,
            },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    table.set_struct_has_drop(0, true);

    let pair_sym = table.symbols.intern("__Tuple2_Guard_Guard");
    let f0 = table.symbols.intern("_0");
    let f1 = table.symbols.intern("_1");
    table.structs.push(StructDef {
        name: pair_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: f0,
                ty: TypeId::struct_type(0),
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: f1,
                ty: TypeId::struct_type(0),
                offset_bytes: 24,
                slot_index: 3,
                span: sp,
            },
        ],
        size_bytes: 48,
        align_bytes: 8,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });

    let g_param = table.symbols.intern("g");
    add_fn_borrows(
        &mut table,
        "take",
        vec![(g_param, TypeId::struct_type(0))],
        vec![None],
        vec![false],
        vec![],
    );
    let p_param = table.symbols.intern("p");
    add_fn_borrows(
        &mut table,
        "take_pair",
        vec![(p_param, TypeId::struct_type(1))],
        vec![None],
        vec![false],
        vec![],
    );
    let s_param = table.symbols.intern("s");
    add_fn_borrows(
        &mut table,
        "take_str",
        vec![(s_param, TypeId::STRING)],
        vec![None],
        vec![false],
        vec![],
    );
    (table, guard_sym, pair_sym, id_sym, buf_sym, f0)
}

pub(super) fn push_result_enum(table: &mut AstTable, name: &str, ok_ty: TypeId, err_ty: TypeId) -> TypeId {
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

pub(super) fn push_tuple2_struct(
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
