use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirInst, MirLowerer, MirVecOp, MirVm};

pub(super) fn sp() -> Span {
    Span::new(0, 1)
}

pub(super) fn call(table: &mut AstTable, name: &str, args: &[ExprId]) -> ExprId {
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

pub(super) fn str_lit(table: &mut AstTable, lit: &str) -> ExprId {
    let sym = table.symbols.intern(lit);
    table.pod.push_expr(ExprView::StrLit(sym), sp())
}

pub(super) fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let s = str_lit(table, lit);
    call(table, "String::from", &[s])
}

pub(super) fn subslice(table: &mut AstTable, base: ExprId, start: i32, end: i32) -> ExprId {
    let s = table.pod.push_expr(ExprView::IntLit(start), sp());
    let e = table.pod.push_expr(ExprView::IntLit(end), sp());
    table.pod.push_expr(
        ExprView::SubSlice {
            base,
            start: s,
            end: e,
        },
        sp(),
    )
}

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

pub(super) fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    param_borrows: Vec<Option<BorrowKind>>,
    return_ty: TypeId,
    is_generic: bool,
    receiver_struct: Option<usize>,
    receiver_borrow: Option<BorrowKind>,
    stmts: &[(StmtView, Span)],
) {
    let (ms, ml) = t.pod.push_stmts(stmts);
    let fn_idx = t.functions.len();
    let sym = t.symbols.intern(name);
    t.functions.push(FunctionDef {
        name: sym,
        name_span: sp(),
        params,
        return_ty,
        is_generic,
        receiver_struct,
        receiver_borrow,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_idx, param_borrows);
}

pub(super) fn assert_o0_o2_zero_leak(t: &AstTable, expected_ret: i32, expected_out: &str) {
    for opt in [OptLevel::O0, OptLevel::O2] {
        let m = MirLowerer::lower_module(t, opt);
        let (ret, out, audit) = MirVm::execute_audited(&m, &[]).expect("mir vm run");
        assert_eq!(ret, expected_ret, "opt={opt:?}");
        assert_eq!(out, expected_out, "opt={opt:?}");
        assert_eq!(audit.live_allocs, 0, "opt={opt:?} live_allocs={:?}", audit);
        assert_eq!(audit.live_bytes, 0, "opt={opt:?} live_bytes={:?}", audit);
        assert_eq!(audit.double_frees, 0, "opt={opt:?} double_frees={:?}", audit);
        assert_eq!(
            audit.use_after_frees, 0,
            "opt={opt:?} use_after_frees={:?}",
            audit
        );
    }
}

pub(super) fn register_placeholder_option_and_result(t: &mut AstTable) -> (TypeId, TypeId) {
    let opt_sym = t.symbols.intern("Option");
    let none_sym = t.symbols.intern("None");
    let some_sym = t.symbols.intern("Some");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: none_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: some_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp(),
    });

    let res_sym = t.symbols.intern("Result");
    let err_sym = t.symbols.intern("Err");
    let ok_sym = t.symbols.intern("Ok");
    let res_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: res_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: err_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
            EnumVariantDef {
                name: ok_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp(),
    });
    (
        TypeId::enum_type(opt_idx as u32),
        TypeId::enum_type(res_idx as u32),
    )
}


mod part1;
mod part2;
