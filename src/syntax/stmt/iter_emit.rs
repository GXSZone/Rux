//! Statement-level `for` loop emission helpers for `rux::syntax::stmt`.

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::parser::iter_fuse::{
    emit_for_collection_loop_impl, is_elem_non_copy, make_stage_elem_init, wrap_iter_stages_body,
    IterSourceKind, IterStage, IterStageWrapCtx,
};
use crate::syntax::sugar::{build_elem_borrow_expr, emit_for_range_loop};

/// Parameters for lowering a `for` loop over a `.iter()` adapter chain into a single `While` loop.
pub(super) struct ForIterChainSpec {
    pub(super) coll_sym: SymbolId,
    pub(super) source_kind: IterSourceKind,
    pub(super) idx_sym: SymbolId,
    pub(super) cur_sym: SymbolId,
    pub(super) end_sym: SymbolId,
    pub(super) item_sym: SymbolId,
    pub(super) bind_sym: SymbolId,
    pub(super) stages: Vec<IterStage>,
    pub(super) user_body: Vec<(StmtView, Span)>,
    pub(super) var_span: Span,
    pub(super) full_span: Span,
}

/// Parameters for lowering `for (k, v) in &map` bucket-scan loops.
pub(super) struct ForHashMapLoopSpec {
    pub(super) map_sym: SymbolId,
    pub(super) cur_sym: SymbolId,
    pub(super) cap_sym: SymbolId,
    pub(super) slot_idx_sym: SymbolId,
    pub(super) k_sym: SymbolId,
    pub(super) v_sym: SymbolId,
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
    pub(super) user_body: Vec<(StmtView, Span)>,
    pub(super) var_span: Span,
    pub(super) full_span: Span,
}


/// Lowers a raw collection `for` loop (`0..len`), preserving the historical borrowed element convention.
pub(super) fn emit_for_collection_loop(
    table: &mut AstTable,
    coll_sym: SymbolId,
    source_kind: IterSourceKind,
    var_sym: SymbolId,
    idx_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    emit_for_collection_loop_impl(
        table, coll_sym, source_kind, var_sym, idx_sym, cur_sym, end_sym, user_body, var_span,
        full_span, out, false,
    );
}


/// Lowers a `for pat in coll.iter()...` adapter chain into a single `StmtView::While` loop.
pub(super) fn emit_for_iter_stages_loop(
    table: &mut AstTable,
    spec: ForIterChainSpec,
    out: &mut Vec<(StmtView, Span)>,
) {
    let bind_sym = spec.bind_sym;
    let eff_item_sym = if spec.stages.is_empty() && bind_sym != SymbolId::NONE {
        bind_sym
    } else {
        spec.item_sym
    };
    let user_body = spec.user_body;
    let var_span = spec.var_span;
    let coll_sym = spec.coll_sym;
    let idx_sym = spec.idx_sym;
    let body = wrap_iter_stages_body(
        table,
        IterStageWrapCtx {
            coll_sym,
            loop_idx_sym: idx_sym,
            source_kind: spec.source_kind,
            init_item_sym: eff_item_sym,
            sp: var_span,
        },
        &spec.stages,
        out,
        move |tbl, active_sym, active_ty, is_borrowed_elem| {
            let mut tail = Vec::with_capacity(user_body.len() + 1);
            if bind_sym != SymbolId::NONE && bind_sym != active_sym {
                let init_e = make_stage_elem_init(
                    tbl,
                    coll_sym,
                    idx_sym,
                    active_sym,
                    is_borrowed_elem,
                    var_span,
                );
                tail.push((
                    StmtView::Let {
                        name: bind_sym,
                        mutable: true,
                        ty: active_ty,
                        init: init_e,
                    },
                    var_span,
                ));
            }
            tail.extend(user_body);
            tail
        },
    );
    let has_rev = spec.stages.iter().any(|s| matches!(s, IterStage::Rev));
    let take_e = spec.stages.iter().find_map(|s| match s { IterStage::Take(n) => Some(*n), _ => None });
    let skip_e = spec.stages.iter().find_map(|s| match s { IterStage::Skip(n) => Some(*n), _ => None });
    if !has_rev && take_e.is_none() && skip_e.is_none() {
        emit_for_collection_loop(
            table,
            spec.coll_sym,
            spec.source_kind,
            eff_item_sym,
            spec.idx_sym,
            spec.cur_sym,
            spec.end_sym,
            body,
            var_span,
            spec.full_span,
            out,
        );
    } else {
        emit_for_collection_bounded_loop(
            table,
            spec.coll_sym,
            spec.source_kind,
            eff_item_sym,
            spec.idx_sym,
            spec.cur_sym,
            spec.end_sym,
            has_rev,
            take_e,
            skip_e,
            body,
            var_span,
            spec.full_span,
            out,
        );
    }
}


/// Lowers bounded `for` iteration over slices, arrays, and vectors with optional `take`/`skip`/`rev`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_for_collection_bounded_loop(
    table: &mut AstTable,
    coll_sym: SymbolId,
    source_kind: IterSourceKind,
    var_sym: SymbolId,
    idx_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    reverse: bool,
    take_e: Option<ExprId>,
    skip_e: Option<ExprId>,
    mut user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let coll_var = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
    let (elem_ty, raw_len_e, elem_expr) = match source_kind {
        IterSourceKind::Slice | IterSourceKind::SliceTyped(_) => {
            let ety = match source_kind { IterSourceKind::SliceTyped(t) => t, _ => TypeId::I32 };
            let len_e = table.pod.push_expr(ExprView::SliceLen(coll_var), var_span);
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let c_v2 = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
            let ld = table.pod.push_expr(ExprView::SliceIndex { base: c_v2, index: idx_v }, var_span);
            (ety, len_e, ld)
        }
        IterSourceKind::Array(ety, arr_len) => {
            let len_e = table.pod.push_expr(ExprView::IntLit(arr_len as i32), var_span);
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let ld = if is_elem_non_copy(table, ety) {
                build_elem_borrow_expr(table, BorrowKind::Shared, coll_sym, idx_v, var_span)
            } else {
                table.pod.push_expr(ExprView::ArrayIndex { base: coll_sym, index: idx_v }, var_span)
            };
            (ety, len_e, ld)
        }
        IterSourceKind::Vec(ety) => {
            let len_fn = table.symbols.intern("Vec::len");
            let (ls, lc) = table.pod.push_expr_list(&[coll_var]);
            let len_e = table.pod.push_expr(ExprView::Call { callee: len_fn, list_start: ls, arg_count: lc }, var_span);
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let ld = if is_elem_non_copy(table, ety) {
                build_elem_borrow_expr(table, BorrowKind::Shared, coll_sym, idx_v, var_span)
            } else {
                table.pod.push_expr(ExprView::ArrayIndex { base: coll_sym, index: idx_v }, var_span)
            };
            (ety, len_e, ld)
        }
    };
    let len_i32 = table.pod.push_expr(ExprView::Cast { expr: raw_len_e, ty: TypeId::I32 }, var_span);
    let len_sym = table.symbols.intern(&format!("__bl_len_{}", cur_sym.0));
    out.push((StmtView::Let { name: len_sym, mutable: false, ty: TypeId::I32, init: len_i32 }, var_span));

    let start_init = if let Some(sk) = skip_e {
        let sk_i = table.pod.push_expr(ExprView::Cast { expr: sk, ty: TypeId::I32 }, var_span);
        let lv = table.pod.push_expr(ExprView::Var(len_sym), var_span);
        let sk_s = table.symbols.intern(&format!("__bl_sk_{}", cur_sym.0));
        out.push((StmtView::Let { name: sk_s, mutable: false, ty: TypeId::I32, init: sk_i }, var_span));
        let sk_v1 = table.pod.push_expr(ExprView::Var(sk_s), var_span);
        let sk_v2 = table.pod.push_expr(ExprView::Var(sk_s), var_span);
        let lv2 = table.pod.push_expr(ExprView::Var(len_sym), var_span);
        let c = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: sk_v1, rhs: lv }, var_span);
        table.pod.push_expr(ExprView::If { cond: c, then_expr: sk_v2, else_expr: lv2, has_else: true }, var_span)
    } else {
        table.pod.push_expr(ExprView::IntLit(0), var_span)
    };
    let start_sym = table.symbols.intern(&format!("__bl_st_{}", cur_sym.0));
    out.push((StmtView::Let { name: start_sym, mutable: false, ty: TypeId::I32, init: start_init }, var_span));

    let end_init = if let Some(tk) = take_e {
        let tk_i = table.pod.push_expr(ExprView::Cast { expr: tk, ty: TypeId::I32 }, var_span);
        let st_v = table.pod.push_expr(ExprView::Var(start_sym), var_span);
        let sum = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: st_v, rhs: tk_i }, var_span);
        let sum_s = table.symbols.intern(&format!("__bl_tk_{}", cur_sym.0));
        out.push((StmtView::Let { name: sum_s, mutable: false, ty: TypeId::I32, init: sum }, var_span));
        let sv1 = table.pod.push_expr(ExprView::Var(sum_s), var_span);
        let sv2 = table.pod.push_expr(ExprView::Var(sum_s), var_span);
        let lv1 = table.pod.push_expr(ExprView::Var(len_sym), var_span);
        let lv2 = table.pod.push_expr(ExprView::Var(len_sym), var_span);
        let c = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: sv1, rhs: lv1 }, var_span);
        table.pod.push_expr(ExprView::If { cond: c, then_expr: sv2, else_expr: lv2, has_else: true }, var_span)
    } else {
        table.pod.push_expr(ExprView::Var(len_sym), var_span)
    };
    out.push((StmtView::Let { name: end_sym, mutable: false, ty: TypeId::I32, init: end_init }, var_span));

    if !reverse {
        let st_v = table.pod.push_expr(ExprView::Var(start_sym), var_span);
        let end_v = table.pod.push_expr(ExprView::Var(end_sym), var_span);
        user_body.insert(0, (StmtView::Let { name: var_sym, mutable: true, ty: elem_ty, init: elem_expr }, var_span));
        emit_for_range_loop(table, idx_sym, cur_sym, end_sym, st_v, end_v, false, user_body, var_span, full_span, out);
    } else {
        let end_v = table.pod.push_expr(ExprView::Var(end_sym), var_span);
        out.push((StmtView::Let { name: cur_sym, mutable: true, ty: TypeId::I32, init: end_v }, var_span));
        let cur_c = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
        let st_c = table.pod.push_expr(ExprView::Var(start_sym), var_span);
        let cond = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Gt, lhs: cur_c, rhs: st_c }, var_span);
        let cur_d = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
        let one = table.pod.push_expr(ExprView::IntLit(1), var_span);
        let dec = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: cur_d, rhs: one }, var_span);
        let dec_st = (StmtView::Assign { target: cur_sym, value: dec }, var_span);
        let cur_b = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
        let idx_st = (StmtView::Let { name: idx_sym, mutable: false, ty: TypeId::I32, init: cur_b }, var_span);
        let bind_st = (StmtView::Let { name: var_sym, mutable: true, ty: elem_ty, init: elem_expr }, var_span);
        let mut loop_stmts = vec![dec_st, idx_st, bind_st];
        loop_stmts.append(&mut user_body);
        let (bs, bl) = table.pod.push_stmts(&loop_stmts);
        out.push((StmtView::While { cond, body_start: bs, body_len: bl }, full_span));
    }
}


/// Lowers `for (k, v) in &map` into a zero-allocation bucket-scan `StmtView::While` loop.
pub(super) fn emit_for_hashmap_loop(
    table: &mut AstTable,
    spec: ForHashMapLoopSpec,
    out: &mut Vec<(StmtView, Span)>,
) {
    let sp = spec.var_span;
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    out.push((
        StmtView::Let {
            name: spec.cur_sym,
            mutable: true,
            ty: TypeId::I32,
            init: zero,
        },
        sp,
    ));

    let map_ref_cap = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: spec.map_sym,
        },
        sp,
    );
    let cap_fn = table.symbols.intern("__rux_hashmap_cap");
    let (cls, clc) = table.pod.push_expr_list(&[map_ref_cap]);
    let cap_call = table.pod.push_expr(
        ExprView::Call {
            callee: cap_fn,
            list_start: cls,
            arg_count: clc,
        },
        sp,
    );
    out.push((
        StmtView::Let {
            name: spec.cap_sym,
            mutable: false,
            ty: TypeId::I32,
            init: cap_call,
        },
        sp,
    ));

    let cur_cond = table.pod.push_expr(ExprView::Var(spec.cur_sym), sp);
    let cap_cond = table.pod.push_expr(ExprView::Var(spec.cap_sym), sp);
    let while_cond = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: cur_cond,
            rhs: cap_cond,
        },
        sp,
    );

    let cur_val = table.pod.push_expr(ExprView::Var(spec.cur_sym), sp);
    let cur_inc_lhs = table.pod.push_expr(ExprView::Var(spec.cur_sym), sp);
    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
    let next_cur = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: cur_inc_lhs,
            rhs: one,
        },
        sp,
    );

    let map_ref_occ = table.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: spec.map_sym,
        },
        sp,
    );
    let slot_v1 = table.pod.push_expr(ExprView::Var(spec.slot_idx_sym), sp);
    let occ_fn = table.symbols.intern("__rux_hashmap_slot_occupied");
    let (ols, olc) = table.pod.push_expr_list(&[map_ref_occ, slot_v1]);
    let occ_call = table.pod.push_expr(
        ExprView::Call {
            callee: occ_fn,
            list_start: ols,
            arg_count: olc,
        },
        sp,
    );
    let zero_cmp = table.pod.push_expr(ExprView::IntLit(0), sp);
    let occ_cond = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Ne,
            lhs: occ_call,
            rhs: zero_cmp,
        },
        sp,
    );

    let mut then_stmts = Vec::with_capacity(2 + spec.user_body.len());
    if spec.k_sym != SymbolId::NONE {
        let map_ref_k = table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: spec.map_sym,
            },
            sp,
        );
        let slot_vk = table.pod.push_expr(ExprView::Var(spec.slot_idx_sym), sp);
        let key_fn = table.symbols.intern("__rux_hashmap_slot_key");
        let (kls, klc) = table.pod.push_expr_list(&[map_ref_k, slot_vk]);
        let key_call = table.pod.push_expr(
            ExprView::Call {
                callee: key_fn,
                list_start: kls,
                arg_count: klc,
            },
            sp,
        );
        then_stmts.push((
            StmtView::Let {
                name: spec.k_sym,
                mutable: true,
                ty: spec.key_ty,
                init: key_call,
            },
            sp,
        ));
    }
    if spec.v_sym != SymbolId::NONE {
        let map_ref_v = table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: spec.map_sym,
            },
            sp,
        );
        let slot_vv = table.pod.push_expr(ExprView::Var(spec.slot_idx_sym), sp);
        let val_fn = table.symbols.intern("__rux_hashmap_slot_val");
        let (vls, vlc) = table.pod.push_expr_list(&[map_ref_v, slot_vv]);
        let val_call = table.pod.push_expr(
            ExprView::Call {
                callee: val_fn,
                list_start: vls,
                arg_count: vlc,
            },
            sp,
        );
        then_stmts.push((
            StmtView::Let {
                name: spec.v_sym,
                mutable: true,
                ty: spec.val_ty,
                init: val_call,
            },
            sp,
        ));
    }
    then_stmts.extend(spec.user_body);
    let (then_start, then_len_u32) = table.pod.push_stmts(&then_stmts);

    let loop_stmts = [
        (
            StmtView::Let {
                name: spec.slot_idx_sym,
                mutable: false,
                ty: TypeId::I32,
                init: cur_val,
            },
            sp,
        ),
        (
            StmtView::Assign {
                target: spec.cur_sym,
                value: next_cur,
            },
            sp,
        ),
        (
            StmtView::IfStmt {
                cond: occ_cond,
                then_start,
                then_len: then_len_u32 as u16,
                else_len: 0,
            },
            sp,
        ),
    ];
    let (body_start, body_len) = table.pod.push_stmts(&loop_stmts);
    out.push((
        StmtView::While {
            cond: while_cond,
            body_start,
            body_len,
        },
        spec.full_span,
    ));
}
