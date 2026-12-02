use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirLowerer, MirVm};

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
        assert_eq!(ret, expected_ret, "opt={opt:?} out={out:?}");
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
    let opt_s = t.symbols.intern("Option");
    let none_s = t.symbols.intern("None");
    let some_s = t.symbols.intern("Some");
    let opt_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: opt_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: none_s,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: some_s,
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
    let res_s = t.symbols.intern("Result");
    let err_s = t.symbols.intern("Err");
    let ok_s = t.symbols.intern("Ok");
    let res_idx = t.enums.len();
    t.enums.push(EnumDef {
        name: res_s,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: err_s,
                name_span: sp(),
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: sp(),
            },
            EnumVariantDef {
                name: ok_s,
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

pub(super) fn register_concrete_enum_two(
    t: &mut AstTable,
    name: &str,
    v0_name: &str,
    v0_payload: Option<TypeId>,
    v1_name: &str,
    v1_payload: Option<TypeId>,
) -> TypeId {
    let slots_of = |ty: TypeId| -> u8 {
        if matches!(ty, TypeId::STR | TypeId::BYTES | TypeId::STRING) {
            4
        } else {
            1
        }
    };
    let mut max_p = 0u8;
    let p0 = match v0_payload {
        Some(ty) => {
            max_p = max_p.max(slots_of(ty));
            vec![ty]
        }
        None => Vec::new(),
    };
    let p1 = match v1_payload {
        Some(ty) => {
            max_p = max_p.max(slots_of(ty));
            vec![ty]
        }
        None => Vec::new(),
    };
    let idx = t.enums.len();
    let e_sym = t.symbols.intern(name);
    let n0 = t.symbols.intern(v0_name);
    let n1 = t.symbols.intern(v1_name);
    t.enums.push(EnumDef {
        name: e_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: n0,
                name_span: sp(),
                discriminant: 0,
                payload_types: p0,
                span: sp(),
            },
            EnumVariantDef {
                name: n1,
                name_span: sp(),
                discriminant: 1,
                payload_types: p1,
                span: sp(),
            },
        ],
        max_payload_slots: max_p as u32,
        total_slots: 1 + max_p as u32,
        span: sp(),
    });
    TypeId::enum_type(idx as u32)
}


mod r12_core;
mod r12_runtime;
