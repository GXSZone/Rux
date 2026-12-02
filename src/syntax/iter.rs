//! Single-layer iterator loop fusion and collection iteration lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core` and `crate::syntax::sugar`
//! (zero cyclic imports upward into `parser`, `expr`, `stmt`, or `items`).

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::sugar::{build_elem_borrow_expr, emit_for_range_loop, emit_vec_push_stmt};

/// Describes the source collection backing a fused iterator loop or `for` loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IterSourceKind {
    Slice,
    Vec(TypeId),
    Array(TypeId, u32),
}

/// Intermediate transformation stage inside a single-layer iterator adapter chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IterStage {
    Copied,
    Enumerate { idx_sym: SymbolId },
    BindEnumIdx { idx_sym: SymbolId },
    Filter { elem_sym: SymbolId, pred_expr: ExprId },
    Map { elem_sym: SymbolId, map_expr: ExprId, out_ty: TypeId },
}

/// Terminal consumer ending a fused iterator chain (`fold`, `sum`, `count`, `collect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IterTerminal {
    Fold {
        acc_sym: SymbolId,
        acc_ty: TypeId,
        elem_sym: SymbolId,
        init_expr: ExprId,
        step_expr: ExprId,
    },
    Sum {
        acc_sym: SymbolId,
    },
    Count {
        acc_sym: SymbolId,
    },
    CollectVec {
        out_sym: SymbolId,
        elem_ty: TypeId,
    },
}

/// Complete single-layer iterator pipeline lowered into a single `StmtView::While` loop.
#[derive(Debug, Clone)]
pub(super) struct IterFusionPlan {
    pub(super) coll_sym: SymbolId,
    pub(super) source_kind: IterSourceKind,
    pub(super) idx_sym: SymbolId,
    pub(super) cur_sym: SymbolId,
    pub(super) end_sym: SymbolId,
    pub(super) item_sym: SymbolId,
    pub(super) stages: Vec<IterStage>,
    pub(super) terminal: IterTerminal,
    pub(super) span: Span,
}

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

fn is_elem_non_copy(table: &AstTable, ty: TypeId) -> bool {
    if ty == TypeId::STRING || matches!(ty.classify(), TypeKind::Vec(_) | TypeKind::Map(_, _)) {
        return true;
    }
    if let TypeKind::Struct(sidx) = ty.classify() {
        return table.struct_has_drop(sidx)
            || !table.structs.get(sidx).map(|s| s.is_copy).unwrap_or(true);
    }
    false
}

fn make_stage_elem_init(
    table: &mut AstTable,
    coll_sym: SymbolId,
    loop_idx_sym: SymbolId,
    active_sym: SymbolId,
    is_borrowed_elem: bool,
    sp: Span,
) -> ExprId {
    if is_borrowed_elem {
        let idx_v = table.pod.push_expr(ExprView::Var(loop_idx_sym), sp);
        build_elem_borrow_expr(table, BorrowKind::Shared, coll_sym, idx_v, sp)
    } else {
        table.pod.push_expr(ExprView::Var(active_sym), sp)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_for_collection_loop(
    table: &mut AstTable,
    coll_sym: SymbolId,
    source_kind: IterSourceKind,
    var_sym: SymbolId,
    idx_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    mut user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let zero = table.pod.push_expr(ExprView::IntLit(0), var_span);
    let coll_var = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
    let (elem_ty, end_expr, elem_expr) = match source_kind {
        IterSourceKind::Slice => {
            let len_e = table.pod.push_expr(ExprView::SliceLen(coll_var), var_span);
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let c_v2 = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
            let ld = table.pod.push_expr(
                ExprView::SliceIndex {
                    base: c_v2,
                    index: idx_v,
                },
                var_span,
            );
            (TypeId::I32, len_e, ld)
        }
        IterSourceKind::Array(ety, arr_len) => {
            let len_e = table.pod.push_expr(ExprView::IntLit(arr_len as i32), var_span);
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let ld = if is_elem_non_copy(table, ety) {
                build_elem_borrow_expr(table, BorrowKind::Shared, coll_sym, idx_v, var_span)
            } else {
                table.pod.push_expr(
                    ExprView::ArrayIndex {
                        base: coll_sym,
                        index: idx_v,
                    },
                    var_span,
                )
            };
            (ety, len_e, ld)
        }
        IterSourceKind::Vec(ety) => {
            let len_fn = table.symbols.intern("Vec::len");
            let (ls, lc) = table.pod.push_expr_list(&[coll_var]);
            let len_e = table.pod.push_expr(
                ExprView::Call {
                    callee: len_fn,
                    list_start: ls,
                    arg_count: lc,
                },
                var_span,
            );
            let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let ld = if is_elem_non_copy(table, ety) {
                build_elem_borrow_expr(table, BorrowKind::Shared, coll_sym, idx_v, var_span)
            } else {
                table.pod.push_expr(
                    ExprView::ArrayIndex {
                        base: coll_sym,
                        index: idx_v,
                    },
                    var_span,
                )
            };
            (ety, len_e, ld)
        }
    };
    user_body.insert(
        0,
        (
            StmtView::Let {
                name: var_sym,
                mutable: true,
                ty: elem_ty,
                init: elem_expr,
            },
            var_span,
        ),
    );
    emit_for_range_loop(
        table,
        idx_sym,
        cur_sym,
        end_sym,
        zero,
        end_expr,
        false,
        user_body,
        var_span,
        full_span,
        out,
    );
}

struct IterStageWrapCtx {
    coll_sym: SymbolId,
    loop_idx_sym: SymbolId,
    source_kind: IterSourceKind,
    init_item_sym: SymbolId,
    sp: Span,
}

fn wrap_iter_stages_body(
    table: &mut AstTable,
    ctx: IterStageWrapCtx,
    stages: &[IterStage],
    pre_loop_stmts: &mut Vec<(StmtView, Span)>,
    make_tail: impl FnOnce(&mut AstTable, SymbolId, TypeId, bool) -> Vec<(StmtView, Span)>,
) -> Vec<(StmtView, Span)> {
    let coll_sym = ctx.coll_sym;
    let loop_idx_sym = ctx.loop_idx_sym;
    let source_kind = ctx.source_kind;
    let init_item_sym = ctx.init_item_sym;
    let sp = ctx.sp;
    let elem_ty = match source_kind {
        IterSourceKind::Slice => TypeId::I32,
        IterSourceKind::Vec(ty) | IterSourceKind::Array(ty, _) => ty,
    };
    let mut frames: Vec<(Vec<(StmtView, Span)>, ExprId)> = Vec::new();
    let mut cur_stmts: Vec<(StmtView, Span)> = Vec::new();
    let mut active_sym = init_item_sym;
    let mut active_ty = elem_ty;
    let mut is_borrowed_elem =
        !matches!(source_kind, IterSourceKind::Slice) && is_elem_non_copy(table, elem_ty);
    let mut seen_filter = false;
    let mut active_enum_sym: Option<SymbolId> = None;

    for &stage in stages {
        match stage {
            IterStage::Copied => {}
            IterStage::Enumerate { idx_sym } => {
                if !seen_filter {
                    let idx_var = table.pod.push_expr(ExprView::Var(loop_idx_sym), sp);
                    cur_stmts.push((
                        StmtView::Let {
                            name: idx_sym,
                            mutable: false,
                            ty: TypeId::I32,
                            init: idx_var,
                        },
                        sp,
                    ));
                } else {
                    let cnt_sym = table.symbols.intern(&format!(
                        "__enum_cnt_{}_{}",
                        loop_idx_sym.0, idx_sym.0
                    ));
                    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
                    pre_loop_stmts.push((
                        StmtView::Let {
                            name: cnt_sym,
                            mutable: true,
                            ty: TypeId::I32,
                            init: zero,
                        },
                        sp,
                    ));
                    let cnt_v = table.pod.push_expr(ExprView::Var(cnt_sym), sp);
                    cur_stmts.push((
                        StmtView::Let {
                            name: idx_sym,
                            mutable: false,
                            ty: TypeId::I32,
                            init: cnt_v,
                        },
                        sp,
                    ));
                    let cnt_lhs = table.pod.push_expr(ExprView::Var(cnt_sym), sp);
                    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
                    let next_cnt = table.pod.push_expr(
                        ExprView::Binary {
                            op: BinaryOp::Add,
                            lhs: cnt_lhs,
                            rhs: one,
                        },
                        sp,
                    );
                    cur_stmts.push((
                        StmtView::Assign {
                            target: cnt_sym,
                            value: next_cnt,
                        },
                        sp,
                    ));
                }
                active_enum_sym = Some(idx_sym);
            }
            IterStage::BindEnumIdx { idx_sym } => {
                let init_e = match active_enum_sym {
                    Some(src_sym) if src_sym != idx_sym => {
                        table.pod.push_expr(ExprView::Var(src_sym), sp)
                    }
                    Some(_) => continue,
                    None => table.pod.push_expr(ExprView::IntLit(0), sp),
                };
                cur_stmts.push((
                    StmtView::Let {
                        name: idx_sym,
                        mutable: false,
                        ty: TypeId::I32,
                        init: init_e,
                    },
                    sp,
                ));
            }
            IterStage::Filter { elem_sym, pred_expr } => {
                if elem_sym != active_sym {
                    let init_e = make_stage_elem_init(
                        table,
                        coll_sym,
                        loop_idx_sym,
                        active_sym,
                        is_borrowed_elem,
                        sp,
                    );
                    cur_stmts.push((
                        StmtView::Let {
                            name: elem_sym,
                            mutable: false,
                            ty: active_ty,
                            init: init_e,
                        },
                        sp,
                    ));
                    active_sym = elem_sym;
                }
                seen_filter = true;
                frames.push((std::mem::take(&mut cur_stmts), pred_expr));
            }
            IterStage::Map {
                elem_sym,
                map_expr,
                out_ty,
            } => {
                if elem_sym != active_sym {
                    let init_e = make_stage_elem_init(
                        table,
                        coll_sym,
                        loop_idx_sym,
                        active_sym,
                        is_borrowed_elem,
                        sp,
                    );
                    cur_stmts.push((
                        StmtView::Let {
                            name: elem_sym,
                            mutable: false,
                            ty: active_ty,
                            init: init_e,
                        },
                        sp,
                    ));
                }
                cur_stmts.push((
                    StmtView::Let {
                        name: elem_sym,
                        mutable: false,
                        ty: out_ty,
                        init: map_expr,
                    },
                    sp,
                ));
                active_sym = elem_sym;
                active_ty = out_ty;
                is_borrowed_elem = false;
            }
        }
    }

    let tail = make_tail(table, active_sym, active_ty, is_borrowed_elem);
    cur_stmts.extend(tail);

    while let Some((mut outer, pred)) = frames.pop() {
        let (then_start, then_len_u32) = table.pod.push_stmts(&cur_stmts);
        outer.push((
            StmtView::IfStmt {
                cond: pred,
                then_start,
                then_len: then_len_u32 as u16,
                else_len: 0,
            },
            sp,
        ));
        cur_stmts = outer;
    }

    cur_stmts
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

/// Lowers a prepared `IterFusionPlan` into a compact zero-allocation `While` loop and returns the result expression.
pub(super) fn emit_fused_iter_plan(
    table: &mut AstTable,
    plan: &IterFusionPlan,
    out: &mut Vec<(StmtView, Span)>,
) -> ExprId {
    let sp = plan.span;

    let res_sym = match plan.terminal {
        IterTerminal::Fold {
            acc_sym,
            acc_ty,
            init_expr,
            ..
        } => {
            out.push((
                StmtView::Let {
                    name: acc_sym,
                    mutable: true,
                    ty: acc_ty,
                    init: init_expr,
                },
                sp,
            ));
            acc_sym
        }
        IterTerminal::Sum { acc_sym } | IterTerminal::Count { acc_sym } => {
            let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
            out.push((
                StmtView::Let {
                    name: acc_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: zero,
                },
                sp,
            ));
            acc_sym
        }
        IterTerminal::CollectVec {
            out_sym,
            elem_ty: out_elem,
        } => {
            let new_callee = table.symbols.intern("Vec::new");
            let init_vec = table.pod.push_expr(
                ExprView::Call {
                    callee: new_callee,
                    list_start: 0,
                    arg_count: 0,
                },
                sp,
            );
            out.push((
                StmtView::Let {
                    name: out_sym,
                    mutable: true,
                    ty: TypeId::vec_of(out_elem),
                    init: init_vec,
                },
                sp,
            ));
            out_sym
        }
    };

    let terminal = plan.terminal;
    let coll_sym = plan.coll_sym;
    let idx_sym = plan.idx_sym;
    let body = wrap_iter_stages_body(
        table,
        IterStageWrapCtx {
            coll_sym,
            loop_idx_sym: idx_sym,
            source_kind: plan.source_kind,
            init_item_sym: plan.item_sym,
            sp,
        },
        &plan.stages,
        out,
        move |tbl, active_sym, active_ty, is_borrowed_elem| {
            let mut term_stmts = Vec::new();
            match terminal {
                IterTerminal::Fold {
                    acc_sym,
                    elem_sym,
                    step_expr,
                    ..
                } => {
                    if elem_sym != SymbolId::NONE && elem_sym != active_sym {
                        let init_e = make_stage_elem_init(
                            tbl,
                            coll_sym,
                            idx_sym,
                            active_sym,
                            is_borrowed_elem,
                            sp,
                        );
                        term_stmts.push((
                            StmtView::Let {
                                name: elem_sym,
                                mutable: false,
                                ty: active_ty,
                                init: init_e,
                            },
                            sp,
                        ));
                    }
                    term_stmts.push((
                        StmtView::Assign {
                            target: acc_sym,
                            value: step_expr,
                        },
                        sp,
                    ));
                }
                IterTerminal::Sum { acc_sym } => {
                    let acc_v = tbl.pod.push_expr(ExprView::Var(acc_sym), sp);
                    let item_v = tbl.pod.push_expr(ExprView::Var(active_sym), sp);
                    let next = tbl.pod.push_expr(
                        ExprView::Binary {
                            op: BinaryOp::Add,
                            lhs: acc_v,
                            rhs: item_v,
                        },
                        sp,
                    );
                    term_stmts.push((
                        StmtView::Assign {
                            target: acc_sym,
                            value: next,
                        },
                        sp,
                    ));
                }
                IterTerminal::Count { acc_sym } => {
                    let acc_v = tbl.pod.push_expr(ExprView::Var(acc_sym), sp);
                    let one = tbl.pod.push_expr(ExprView::IntLit(1), sp);
                    let next = tbl.pod.push_expr(
                        ExprView::Binary {
                            op: BinaryOp::Add,
                            lhs: acc_v,
                            rhs: one,
                        },
                        sp,
                    );
                    term_stmts.push((
                        StmtView::Assign {
                            target: acc_sym,
                            value: next,
                        },
                        sp,
                    ));
                }
                IterTerminal::CollectVec { out_sym, .. } => {
                    let item_v = tbl.pod.push_expr(ExprView::Var(active_sym), sp);
                    term_stmts.push(emit_vec_push_stmt(tbl, out_sym, item_v, sp));
                }
            }
            term_stmts
        },
    );

    emit_for_collection_loop(
        table,
        plan.coll_sym,
        plan.source_kind,
        plan.item_sym,
        plan.idx_sym,
        plan.cur_sym,
        plan.end_sym,
        body,
        sp,
        sp,
        out,
    );
    table.pod.push_expr(ExprView::Var(res_sym), sp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::StmtId;

    #[test]
    fn test_emit_fused_iter_plan_builds_single_while_loop() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("nums");
        let idx = table.symbols.intern("__idx");
        let cur = table.symbols.intern("__cur");
        let end = table.symbols.intern("__end");
        let item = table.symbols.intern("__it");
        let acc = table.symbols.intern("__acc");
        let enum_idx = table.symbols.intern("__eidx");
        let out_v = table.symbols.intern("__out");
        let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
        let it_v = table.pod.push_expr(ExprView::Var(item), sp);
        let pred = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Gt, lhs: it_v, rhs: zero },
            sp,
        );
        let one = table.pod.push_expr(ExprView::IntLit(1), sp);
        let mapped = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Add, lhs: it_v, rhs: one },
            sp,
        );

        let plan_sum = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Copied,
                IterStage::Enumerate { idx_sym: enum_idx },
                IterStage::Filter { elem_sym: item, pred_expr: pred },
                IterStage::Map { elem_sym: item, map_expr: mapped, out_ty: TypeId::I32 },
            ],
            terminal: IterTerminal::Sum { acc_sym: acc },
            span: sp,
        };
        let mut stmts = Vec::new();
        let _res = emit_fused_iter_plan(&mut table, &plan_sum, &mut stmts);
        let while_stmt = stmts.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).expect("expected while loop");
        // Verify Filter precedes Map (nested IfStmt encloses Map Let + Sum Assign)
        let mut saw_if = false;
        for off in 0..while_stmt.1 {
            if let Some((StmtView::IfStmt { then_start, then_len, .. }, _)) =
                table.pod.stmt_node(StmtId(while_stmt.0 + off))
            {
                saw_if = true;
                assert!(then_len >= 2, "Map + Sum must execute inside Filter IfStmt");
                assert!(matches!(
                    table.pod.stmt_node(StmtId(then_start)),
                    Some((StmtView::Let { .. }, _))
                ));
            }
        }
        assert!(saw_if, "Filter must emit nested IfStmt");

        let acc2 = table.symbols.intern("__acc2");
        let fold_step = table.pod.push_expr(ExprView::IntLit(2), sp);
        for (src_kind, term) in [
            (IterSourceKind::Slice, IterTerminal::Count { acc_sym: acc2 }),
            (IterSourceKind::Vec(TypeId::I32), IterTerminal::CollectVec { out_sym: out_v, elem_ty: TypeId::I32 }),
            (
                IterSourceKind::Slice,
                IterTerminal::Fold {
                    acc_sym: acc2,
                    acc_ty: TypeId::I32,
                    elem_sym: item,
                    init_expr: zero,
                    step_expr: fold_step,
                },
            ),
        ] {
            let p = IterFusionPlan {
                source_kind: src_kind,
                terminal: term,
                stages: vec![],
                ..plan_sum.clone()
            };
            let mut out = Vec::new();
            let _ = emit_fused_iter_plan(&mut table, &p, &mut out);
            assert!(out.iter().any(|(s, _)| matches!(s, StmtView::While { .. })));
        }
    }

    #[test]
    fn test_iter_multi_filter_short_circuit_and_non_copy_elem_borrow() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("items");
        let idx = table.symbols.intern("__i");
        let cur = table.symbols.intern("__c");
        let end = table.symbols.intern("__e");
        let item = table.symbols.intern("__v");
        let acc = table.symbols.intern("__cnt");
        let v_expr = table.pod.push_expr(ExprView::Var(item), sp);
        let z = table.pod.push_expr(ExprView::IntLit(0), sp);
        let pred1 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs: v_expr, rhs: z }, sp);
        let ten = table.pod.push_expr(ExprView::IntLit(10), sp);
        let pred2 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: v_expr, rhs: ten }, sp);

        let plan = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Filter { elem_sym: item, pred_expr: pred1 },
                IterStage::Filter { elem_sym: item, pred_expr: pred2 },
            ],
            terminal: IterTerminal::Count { acc_sym: acc },
            span: sp,
        };
        let mut stmts = Vec::new();
        let _ = emit_fused_iter_plan(&mut table, &plan, &mut stmts);
        let (w_start, w_len) = stmts.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let outer_if = (0..w_len).find_map(|off| match table.pod.stmt_node(StmtId(w_start + off)) {
            Some((StmtView::IfStmt { cond, then_start, then_len, .. }, _)) => Some((cond, then_start, then_len)),
            _ => None,
        }).expect("outer filter IfStmt");
        assert_eq!(outer_if.0, pred1);
        assert_eq!(outer_if.2, 1);
        let inner_if = table.pod.stmt_node(StmtId(outer_if.1)).expect("inner filter IfStmt");
        assert!(matches!(inner_if.0, StmtView::IfStmt { cond, .. } if cond == pred2));

        // Verify non-Copy String collection iteration wraps element in `__elem_borrow`.
        let mut str_out = Vec::new();
        let var_s = table.symbols.intern("s");
        emit_for_collection_loop(
            &mut table,
            coll,
            IterSourceKind::Vec(TypeId::STRING),
            var_s,
            idx,
            cur,
            end,
            vec![],
            sp,
            sp,
            &mut str_out,
        );
        let (sw, slen) = str_out.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let saw_elem_borrow = (0..slen).any(|off| {
            if let Some((StmtView::Let { init, .. }, _)) = table.pod.stmt_node(StmtId(sw + off)) {
                if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(init) {
                    return table.symbols.resolve(callee) == "__elem_borrow";
                }
            }
            false
        });
        assert!(saw_elem_borrow, "Expected __elem_borrow call for non-Copy Vec<String> element");
    }

    #[test]
    fn test_filter_then_enumerate_uses_independent_counter() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("xs");
        let idx = table.symbols.intern("__it_i");
        let cur = table.symbols.intern("__it_c");
        let end = table.symbols.intern("__it_e");
        let item = table.symbols.intern("__it_v");
        let f_sym = table.symbols.intern("x");
        let e_sym = table.symbols.intern("i");
        let acc = table.symbols.intern("__sum");

        let fv = table.pod.push_expr(ExprView::Var(f_sym), sp);
        let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
        let pred = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Gt, lhs: fv, rhs: zero },
            sp,
        );
        let plan = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Copied,
                IterStage::Filter { elem_sym: f_sym, pred_expr: pred },
                IterStage::Enumerate { idx_sym: e_sym },
            ],
            terminal: IterTerminal::Sum { acc_sym: acc },
            span: sp,
        };
        let mut out = Vec::new();
        let _ = emit_fused_iter_plan(&mut table, &plan, &mut out);
        let has_pre_loop_cnt = out.iter().any(|(s, _)| match *s {
            StmtView::Let { name, mutable: true, ty: TypeId::I32, .. } => {
                table.symbols.resolve(name).starts_with("__enum_cnt_")
            }
            _ => false,
        });
        assert!(has_pre_loop_cnt, "Expected pre-loop counter for Enumerate after Filter");

        let (w_start, w_len) = out.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let filter_if = (0..w_len).find_map(|off| match table.pod.stmt_node(StmtId(w_start + off)) {
            Some((StmtView::IfStmt { cond, then_start, then_len, .. }, _)) if cond == pred => {
                Some((then_start, then_len))
            }
            _ => None,
        }).expect("Filter IfStmt");
        let mut saw_cnt_assign_inside_filter = false;
        for off in 0..filter_if.1 {
            if let Some((StmtView::Assign { target, .. }, _)) =
                table.pod.stmt_node(StmtId(filter_if.0 + off as u32))
            {
                if table.symbols.resolve(target).starts_with("__enum_cnt_") {
                    saw_cnt_assign_inside_filter = true;
                }
            }
        }
        assert!(
            saw_cnt_assign_inside_filter,
            "Enumerate counter increment must occur inside Filter IfStmt body"
        );
    }
}
