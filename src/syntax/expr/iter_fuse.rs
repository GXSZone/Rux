//! Single-layer iterator loop fusion and collection iteration lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core` and `crate::syntax::sugar`
//! (zero cyclic imports upward into `parser`, `expr`, `stmt`, or `items`).

use super::iter_ext::wrap_filter_map_some_match;
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::sugar::{build_elem_borrow_expr, emit_for_range_loop, emit_vec_push_stmt};

/// Describes the source collection backing a fused iterator loop or `for` loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum IterSourceKind {
    Slice,
    Vec(TypeId),
    Array(TypeId, u32),
}

/// Intermediate transformation stage inside a single-layer iterator adapter chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum IterStage {
    Copied,
    Enumerate { idx_sym: SymbolId },
    BindEnumIdx { idx_sym: SymbolId },
    Filter { elem_sym: SymbolId, pred_expr: ExprId },
    Map { elem_sym: SymbolId, map_expr: ExprId, out_ty: TypeId },
    FilterMap {
        closure_init: ExprId,
        call_fn: SymbolId,
        env_ty: TypeId,
        tuple_ty: TypeId,
        out_enum_ty: TypeId,
        out_elem_ty: TypeId,
        is_enumerated: bool,
        use_mut_env: bool,
    },
}

/// Terminal consumer ending a fused iterator chain (`fold`, `sum`, `count`, `collect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum IterTerminal {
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
pub(in crate::syntax) struct IterFusionPlan {
    pub(in crate::syntax) coll_sym: SymbolId,
    pub(in crate::syntax) source_kind: IterSourceKind,
    pub(in crate::syntax) idx_sym: SymbolId,
    pub(in crate::syntax) cur_sym: SymbolId,
    pub(in crate::syntax) end_sym: SymbolId,
    pub(in crate::syntax) item_sym: SymbolId,
    pub(in crate::syntax) stages: Vec<IterStage>,
    pub(in crate::syntax) terminal: IterTerminal,
    pub(in crate::syntax) span: Span,
}

/// Parameters for lowering a `for` loop over a `.iter()` adapter chain into a single `While` loop.
pub(in crate::syntax) struct ForIterChainSpec {
    pub(in crate::syntax) coll_sym: SymbolId,
    pub(in crate::syntax) source_kind: IterSourceKind,
    pub(in crate::syntax) idx_sym: SymbolId,
    pub(in crate::syntax) cur_sym: SymbolId,
    pub(in crate::syntax) end_sym: SymbolId,
    pub(in crate::syntax) item_sym: SymbolId,
    pub(in crate::syntax) bind_sym: SymbolId,
    pub(in crate::syntax) stages: Vec<IterStage>,
    pub(in crate::syntax) user_body: Vec<(StmtView, Span)>,
    pub(in crate::syntax) var_span: Span,
    pub(in crate::syntax) full_span: Span,
}

/// Parameters for lowering `for (k, v) in &map` bucket-scan loops.
pub(in crate::syntax) struct ForHashMapLoopSpec {
    pub(in crate::syntax) map_sym: SymbolId,
    pub(in crate::syntax) cur_sym: SymbolId,
    pub(in crate::syntax) cap_sym: SymbolId,
    pub(in crate::syntax) slot_idx_sym: SymbolId,
    pub(in crate::syntax) k_sym: SymbolId,
    pub(in crate::syntax) v_sym: SymbolId,
    pub(in crate::syntax) key_ty: TypeId,
    pub(in crate::syntax) val_ty: TypeId,
    pub(in crate::syntax) user_body: Vec<(StmtView, Span)>,
    pub(in crate::syntax) var_span: Span,
    pub(in crate::syntax) full_span: Span,
}

fn is_elem_non_copy(table: &AstTable, ty: TypeId) -> bool {
    is_elem_non_copy_depth(table, ty, 0)
}

fn is_elem_non_copy_depth(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 12 {
        return false;
    }
    let bare = ty.strip_ref();
    if bare == TypeId::STRING || matches!(bare.classify(), TypeKind::Vec(_) | TypeKind::Map(_, _))
    {
        return true;
    }
    if let Some(tidx) = bare.tuple_idx() {
        return table.cold.tuple_meta(tidx).is_some_and(|m| {
            !m.is_copy
                || m.elem_types
                    .iter()
                    .any(|&e| is_elem_non_copy_depth(table, e, depth + 1))
        });
    }
    match bare.classify() {
        TypeKind::Struct(sidx) => {
            table.struct_has_drop(sidx)
                || !table.structs.get(sidx).map(|s| s.is_copy).unwrap_or(true)
        }
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|ed| {
            ed.variants.iter().any(|v| {
                v.payload_types
                    .iter()
                    .any(|&pt| is_elem_non_copy_depth(table, pt, depth + 1))
            })
        }),
        _ => false,
    }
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
pub(in crate::syntax) fn emit_for_collection_loop(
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
    enum IterWrapFrame {
        Filter(ExprId),
        FilterMapSome {
            opt_sym: SymbolId,
            opt_enum_sym: SymbolId,
            some_sym: SymbolId,
            val_sym: SymbolId,
        },
    }

    let mut frames: Vec<(Vec<(StmtView, Span)>, IterWrapFrame)> = Vec::new();
    let mut cur_stmts: Vec<(StmtView, Span)> = Vec::new();
    let mut active_sym = init_item_sym;
    let mut active_ty = elem_ty;
    let mut is_borrowed_elem =
        !matches!(source_kind, IterSourceKind::Slice) && is_elem_non_copy(table, elem_ty);
    let mut seen_filter = false;
    let mut active_enum_sym: Option<SymbolId> = None;

    for (stage_idx, &stage) in stages.iter().enumerate() {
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
                frames.push((std::mem::take(&mut cur_stmts), IterWrapFrame::Filter(pred_expr)));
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
            IterStage::FilterMap {
                closure_init,
                call_fn,
                env_ty,
                tuple_ty,
                out_enum_ty,
                out_elem_ty,
                is_enumerated,
                use_mut_env,
            } => {
                let env_sym = table
                    .symbols
                    .intern(&format!("__fm_env_{}_{}", loop_idx_sym.0, stage_idx));
                pre_loop_stmts.push((
                    StmtView::Let {
                        name: env_sym,
                        mutable: use_mut_env,
                        ty: env_ty,
                        init: closure_init,
                    },
                    sp,
                ));
                let elem_e = make_stage_elem_init(
                    table,
                    coll_sym,
                    loop_idx_sym,
                    active_sym,
                    is_borrowed_elem,
                    sp,
                );
                let arg_e = if is_enumerated {
                    let idx_raw = match active_enum_sym {
                        Some(s) => table.pod.push_expr(ExprView::Var(s), sp),
                        None => table.pod.push_expr(ExprView::Var(loop_idx_sym), sp),
                    };
                    let idx_usize = table.pod.push_expr(
                        ExprView::Cast {
                            expr: idx_raw,
                            ty: TypeId::USIZE,
                        },
                        sp,
                    );
                    let (tls, tlc) = table.pod.push_expr_list(&[idx_usize, elem_e]);
                    let tup_lit = table.pod.push_expr(
                        ExprView::TupleLit {
                            list_start: tls,
                            list_len: tlc,
                        },
                        sp,
                    );
                    let arg_sym = table
                        .symbols
                        .intern(&format!("__fm_arg_{}_{}", loop_idx_sym.0, stage_idx));
                    cur_stmts.push((
                        StmtView::Let {
                            name: arg_sym,
                            mutable: false,
                            ty: tuple_ty,
                            init: tup_lit,
                        },
                        sp,
                    ));
                    table.pod.push_expr(ExprView::Var(arg_sym), sp)
                } else {
                    elem_e
                };
                let env_ref = table.pod.push_expr(
                    ExprView::Borrow {
                        kind: if use_mut_env {
                            BorrowKind::Mutable
                        } else {
                            BorrowKind::Shared
                        },
                        target: env_sym,
                    },
                    sp,
                );
                let (cls, clc) = table.pod.push_expr_list(&[env_ref, arg_e]);
                let opt_call = table.pod.push_expr(
                    ExprView::Call {
                        callee: call_fn,
                        list_start: cls,
                        arg_count: clc,
                    },
                    sp,
                );
                let opt_sym = table
                    .symbols
                    .intern(&format!("__fm_opt_{}_{}", loop_idx_sym.0, stage_idx));
                cur_stmts.push((
                    StmtView::Let {
                        name: opt_sym,
                        mutable: false,
                        ty: out_enum_ty,
                        init: opt_call,
                    },
                    sp,
                ));
                let opt_enum_sym = match out_enum_ty.strip_ref().classify() {
                    TypeKind::Enum(eidx) => table
                        .enums
                        .get(eidx)
                        .map(|e| e.name)
                        .unwrap_or_else(|| table.symbols.intern("Option")),
                    _ => table.symbols.intern("Option"),
                };
                let some_sym = table.symbols.intern("Some");
                let val_sym = table
                    .symbols
                    .intern(&format!("__fm_val_{}_{}", loop_idx_sym.0, stage_idx));
                frames.push((
                    std::mem::take(&mut cur_stmts),
                    IterWrapFrame::FilterMapSome {
                        opt_sym,
                        opt_enum_sym,
                        some_sym,
                        val_sym,
                    },
                ));
                active_sym = val_sym;
                active_ty = out_elem_ty;
                is_borrowed_elem = false;
                seen_filter = true;
            }
        }
    }

    let tail = make_tail(table, active_sym, active_ty, is_borrowed_elem);
    cur_stmts.extend(tail);

    while let Some((mut outer, frame)) = frames.pop() {
        match frame {
            IterWrapFrame::Filter(pred) => {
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
            IterWrapFrame::FilterMapSome {
                opt_sym,
                opt_enum_sym,
                some_sym,
                val_sym,
            } => {
                wrap_filter_map_some_match(
                    table,
                    opt_sym,
                    opt_enum_sym,
                    some_sym,
                    val_sym,
                    &cur_stmts,
                    &mut outer,
                    sp,
                );
                cur_stmts = outer;
            }
        }
    }

    cur_stmts
}

/// Lowers a `for pat in coll.iter()...` adapter chain into a single `StmtView::While` loop.
pub(in crate::syntax) fn emit_for_iter_stages_loop(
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
pub(in crate::syntax) fn emit_for_hashmap_loop(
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
pub(in crate::syntax) fn emit_fused_iter_plan(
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

