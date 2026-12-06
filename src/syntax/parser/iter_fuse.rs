//! Single-layer iterator loop fusion lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core` and `crate::syntax::sugar`.

use crate::core::cold_meta::{MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::sugar::{build_elem_borrow_expr, emit_for_range_loop, emit_vec_push_stmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum IterSourceKind {
    Slice,
    SliceTyped(TypeId),
    Vec(TypeId),
    Array(TypeId, u32),
}

/// Intermediate transformation stage inside a single-layer iterator adapter chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::syntax) enum IterStage {
    IntoIter,
    Copied,
    Enumerate { idx_sym: SymbolId },
    BindEnumIdx { idx_sym: SymbolId },
    Filter { elem_sym: SymbolId, pred_expr: ExprId },
    Map { elem_sym: SymbolId, map_expr: ExprId, out_ty: TypeId },
    Rev,
    Take(ExprId),
    Skip(ExprId),
    DestructureTuple {
        elem_sym: SymbolId,
        field_syms: Vec<Option<SymbolId>>,
        tuple_ty: TypeId,
    },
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
    MinMax {
        has_sym: SymbolId,
        best_sym: SymbolId,
        elem_ty: TypeId,
        enum_name: SymbolId,
        is_max: bool,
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


fn wrap_filter_map_some_match(
    table: &mut AstTable,
    opt_sym: SymbolId,
    opt_enum_sym: SymbolId,
    some_sym: SymbolId,
    val_sym: SymbolId,
    cur_stmts: &[(StmtView, Span)],
    outer: &mut Vec<(StmtView, Span)>,
    sp: Span,
) {
    let scrutinee = table.pod.push_expr(ExprView::Var(opt_sym), sp);
    let (then_start, then_len_u32) = table.pod.push_stmts(cur_stmts);
    let arm0_body = table.pod.push_expr(
        ExprView::Block {
            stmt_start: then_start,
            stmt_len: then_len_u32 as u16,
            tail: ExprId::NONE,
        },
        sp,
    );
    let arm1_body = table.pod.push_expr(
        ExprView::Block {
            stmt_start: 0,
            stmt_len: 0,
            tail: ExprId::NONE,
        },
        sp,
    );
    let (arm0_sp, arm1_sp) = table.cold.alloc_synthetic_arm_spans(sp);
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: arm0_sp,
        guard: None,
        pat: MatchPatKind::Variant {
            enum_name: opt_enum_sym,
            variant_name: some_sym,
            subpats: vec![MatchPatKind::Binding(val_sym)],
        },
    });
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: arm1_sp,
        guard: None,
        pat: MatchPatKind::Wildcard,
    });
    let mut bindings0 = [SymbolId::NONE; 8];
    bindings0[0] = val_sym;
    let arms = [
        MatchArm {
            enum_name: opt_enum_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bindings0,
            binding_count: 1,
            body: arm0_body,
            span: arm0_sp,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: arm1_body,
            span: arm1_sp,
        },
    ];
    let (arm_start, arm_count) = table.pod.push_match_arms(&arms);
    let match_e = table.pod.push_expr(
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        },
        sp,
    );
    outer.push((StmtView::Expr(match_e), sp));
}


pub(in crate::syntax) fn is_elem_non_copy(table: &AstTable, ty: TypeId) -> bool {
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

pub(in crate::syntax) fn make_stage_elem_init(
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
/// Lowers a raw collection `for` loop (`0..len`) with optional owned element move for `.into_iter()`.
pub(in crate::syntax) fn emit_for_collection_loop_impl(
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
    move_owned_vec: bool,
) {
    let zero = table.pod.push_expr(ExprView::IntLit(0), var_span);
    let coll_var = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
    let (elem_ty, end_expr, elem_expr) = match source_kind {
        IterSourceKind::Slice | IterSourceKind::SliceTyped(_) => {
            let ety = match source_kind {
                IterSourceKind::SliceTyped(t) => t,
                _ => TypeId::I32,
            };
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
            (ety, len_e, ld)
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
            let ld = if move_owned_vec && is_elem_non_copy(table, ety) {
                let coll_ref = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: coll_sym }, var_span);
                let as_ptr = table.symbols.intern("Vec::as_ptr");
                let (pls, plc) = table.pod.push_expr_list(&[coll_ref]);
                let base_ptr = table.pod.push_expr(ExprView::Call { callee: as_ptr, list_start: pls, arg_count: plc }, var_span);
                let idx_u = table.pod.push_expr(ExprView::Cast { expr: idx_v, ty: TypeId::USIZE }, var_span);
                let add_fn = table.symbols.intern("ptr::add");
                let (als, alc) = table.pod.push_expr_list(&[base_ptr, idx_u]);
                let elem_ptr = table.pod.push_expr(ExprView::Call { callee: add_fn, list_start: als, arg_count: alc }, var_span);
                let rd_fn = table.symbols.intern("ptr::read");
                let (rls, rlc) = table.pod.push_expr_list(&[elem_ptr]);
                let rd = table.pod.push_expr(ExprView::Call { callee: rd_fn, list_start: rls, arg_count: rlc }, var_span);
                table.pod.push_expr(ExprView::UnsafeBlock(rd), var_span)
            } else if is_elem_non_copy(table, ety) {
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
    if move_owned_vec && matches!(source_kind, IterSourceKind::Vec(ety) if is_elem_non_copy(table, ety)) {
        let mut_ref = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: coll_sym }, var_span);
        let zero_len = table.pod.push_expr(ExprView::IntLit(0), var_span);
        let set_len_fn = table.symbols.intern("Vec::set_len");
        let (cls, clc) = table.pod.push_expr_list(&[mut_ref, zero_len]);
        let set_len_call = table.pod.push_expr(ExprView::Call { callee: set_len_fn, list_start: cls, arg_count: clc }, var_span);
        let unsafe_set_len = table.pod.push_expr(ExprView::UnsafeBlock(set_len_call), var_span);
        out.push((StmtView::Expr(unsafe_set_len), full_span));
    }
}


pub(in crate::syntax) struct IterStageWrapCtx {
    pub(in crate::syntax) coll_sym: SymbolId,
    pub(in crate::syntax) loop_idx_sym: SymbolId,
    pub(in crate::syntax) source_kind: IterSourceKind,
    pub(in crate::syntax) init_item_sym: SymbolId,
    pub(in crate::syntax) sp: Span,
}

pub(in crate::syntax) fn wrap_iter_stages_body(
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
        IterSourceKind::SliceTyped(ty) | IterSourceKind::Vec(ty) | IterSourceKind::Array(ty, _) => ty,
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
        !matches!(source_kind, IterSourceKind::Slice | IterSourceKind::SliceTyped(_))
            && is_elem_non_copy(table, elem_ty);
    let mut seen_filter = false;
    let mut active_enum_sym: Option<SymbolId> = None;

    for (stage_idx, stage) in stages.iter().enumerate() {
        match stage.clone() {
            IterStage::IntoIter => {
                is_borrowed_elem = false;
            }
            IterStage::Copied | IterStage::Rev | IterStage::Take(_) | IterStage::Skip(_) => {}
            IterStage::DestructureTuple {
                elem_sym,
                field_syms,
                tuple_ty,
            } => {
                if elem_sym != active_sym {
                    let init_e = make_stage_elem_init(table, coll_sym, loop_idx_sym, active_sym, is_borrowed_elem, sp);
                    let var_ty = if is_borrowed_elem && !active_ty.is_explicit_ref() {
                        TypeId::ref_of_elem(active_ty, BorrowKind::Shared)
                    } else {
                        active_ty
                    };
                    cur_stmts.push((StmtView::Let { name: elem_sym, mutable: false, ty: var_ty, init: init_e }, sp));
                    active_sym = elem_sym;
                }
                let elem_types = tuple_ty.tuple_idx()
                    .and_then(|ti| table.cold.tuple_meta(ti))
                    .map(|m| m.elem_types.clone())
                    .unwrap_or_default();
                for (i, opt_s) in field_syms.into_iter().enumerate() {
                    let Some(bind_s) = opt_s else { continue; };
                    let fty = elem_types.get(i).copied().unwrap_or(TypeId::I32);
                    let fld = table.symbols.intern(&format!("_{}", i));
                    let (bty, binit) = if is_borrowed_elem && !fty.is_explicit_ref() {
                        (
                            TypeId::ref_of_elem(fty, BorrowKind::Shared),
                            table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: active_sym, field: fld }, sp),
                        )
                    } else {
                        let b = table.pod.push_expr(ExprView::Var(active_sym), sp);
                        (fty, table.pod.push_expr(ExprView::FieldAccess { base: b, field: fld }, sp))
                    };
                    cur_stmts.push((StmtView::Let { name: bind_s, mutable: false, ty: bty, init: binit }, sp));
                }
            }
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
        IterTerminal::MinMax {
            has_sym,
            best_sym,
            elem_ty,
            ..
        } => {
            let false_e = table.pod.push_expr(ExprView::BoolLit(false), sp);
            let zero_raw = table.pod.push_expr(ExprView::IntLit(0), sp);
            let zero_e = if elem_ty == TypeId::I32 {
                zero_raw
            } else {
                table.pod.push_expr(ExprView::Cast { expr: zero_raw, ty: elem_ty }, sp)
            };
            out.push((
                StmtView::Let { name: has_sym, mutable: true, ty: TypeId::BOOL, init: false_e },
                sp,
            ));
            out.push((
                StmtView::Let { name: best_sym, mutable: true, ty: elem_ty, init: zero_e },
                sp,
            ));
            best_sym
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
                IterTerminal::MinMax {
                    has_sym,
                    best_sym,
                    elem_ty,
                    is_max,
                    ..
                } => {
                    let hv = tbl.pod.push_expr(ExprView::Var(has_sym), sp);
                    let bv = tbl.pod.push_expr(ExprView::Var(best_sym), sp);
                    let iv = tbl.pod.push_expr(ExprView::Var(active_sym), sp);
                    let cmp_op = match (is_max, elem_ty.is_unsigned()) {
                        (true, true) => BinaryOp::UGt,
                        (true, false) => BinaryOp::Gt,
                        (false, true) => BinaryOp::ULt,
                        (false, false) => BinaryOp::Lt,
                    };
                    let better = tbl.pod.push_expr(ExprView::Binary { op: cmp_op, lhs: iv, rhs: bv }, sp);
                    let false_e = tbl.pod.push_expr(ExprView::BoolLit(false), sp);
                    let not_has = tbl.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: hv, rhs: false_e }, sp);
                    let take = tbl.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: not_has, rhs: better }, sp);
                    let true_e = tbl.pod.push_expr(ExprView::BoolLit(true), sp);
                    let (ts, tl) = tbl.pod.push_stmts(&[
                        (StmtView::Assign { target: best_sym, value: iv }, sp),
                        (StmtView::Assign { target: has_sym, value: true_e }, sp),
                    ]);
                    term_stmts.push((StmtView::IfStmt { cond: take, then_start: ts, then_len: tl as u16, else_len: 0 }, sp));
                }
            }
            term_stmts
        },
    );

    let move_owned_vec = plan.stages.iter().any(|s| matches!(s, IterStage::IntoIter));
    emit_for_collection_loop_impl(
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
        move_owned_vec,
    );
    if let IterTerminal::MinMax { has_sym, best_sym, enum_name, .. } = terminal {
        let hv = table.pod.push_expr(ExprView::Var(has_sym), sp);
        let bv = table.pod.push_expr(ExprView::Var(best_sym), sp);
        let some_sym = table.symbols.intern("Some");
        let none_sym = table.symbols.intern("None");
        let (sls, sln) = table.pod.push_expr_list(&[bv]);
        let some_e = table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: some_sym, list_start: sls, payload_len: sln as u8 },
            sp,
        );
        let none_e = table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
            sp,
        );
        return table.pod.push_expr(ExprView::If { cond: hv, then_expr: some_e, else_expr: none_e, has_else: true }, sp);
    }
    table.pod.push_expr(ExprView::Var(res_sym), sp)
}

