use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef, TraitImplDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirInst, MirLowerer, MirPtrOp, MirVm};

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

pub(super) fn str_from(table: &mut AstTable, lit: &str) -> ExprId {
    let s = table.pod.push_expr(ExprView::StrLit(table.symbols.intern(lit)), sp());
    call(table, "String::from", &[s])
}

pub(super) fn bind_list(syms: &[SymbolId]) -> ([SymbolId; 8], u8) {
    let mut out = [SymbolId::NONE; 8];
    let cnt = syms.len().min(8);
    out[..cnt].copy_from_slice(&syms[..cnt]);
    (out, cnt as u8)
}

pub(super) fn register_drop_probe(t: &mut AstTable) -> TypeId {
    let struct_name = t.symbols.intern("DropProbe");
    let f_id = t.symbols.intern("id");
    let f_buf = t.symbols.intern("buf");
    let sidx = t.structs.len();
    t.structs.push(StructDef {
        name: struct_name,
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
    let sty = TypeId::struct_type(sidx as u32);
    t.set_struct_has_drop(sidx, true);

    let self_sym = t.symbols.intern("self");
    let self_var = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let id_expr = t.pod.push_expr(
        ExprView::FieldAccess {
            base: self_var,
            field: f_id,
        },
        sp(),
    );
    let pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("D:")), sp());
    let (ds, dl) = t.pod.push_stmts(&[
        (
            StmtView::Print {
                value: pfx,
                newline: false,
            },
            sp(),
        ),
        (
            StmtView::Print {
                value: id_expr,
                newline: true,
            },
            sp(),
        ),
    ]);
    let drop_sym = t.symbols.intern("DropProbe::drop");
    t.functions.push(FunctionDef {
        name: drop_sym,
        name_span: sp(),
        params: vec![(self_sym, sty)],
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
    let trait_drop = t.symbols.intern("Drop");
    t.trait_impls.push(TraitImplDef {
        trait_name: trait_drop,
        struct_name,
        implemented_methods: vec![drop_sym],
        span: sp(),
    });
    sty
}

pub(super) fn make_probe(t: &mut AstTable, id_val: i32) -> ExprId {
    let sname = t.symbols.intern("DropProbe");
    let iv = t.pod.push_expr(ExprView::IntLit(id_val), sp());
    let bv = call(t, "Vec::new", &[]);
    let (ls, ll) = t.pod.push_expr_list(&[iv, bv]);
    t.pod.push_expr(
        ExprView::StructInit {
            struct_name: sname,
            list_start: ls,
            list_len: ll,
        },
        sp(),
    )
}


mod part1;
mod part2;
