//! Closure body AST rewriting for captured free variables and environment fields.

use crate::core::cold_meta::CaptureMode;
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

fn is_agg_like_ty(ty: TypeId) -> bool {
    let base = ty.strip_ref();
    matches!(
        base.classify(),
        TypeKind::Vec(_)
            | TypeKind::Map(_, _)
            | TypeKind::Struct(_)
            | TypeKind::Enum(_)
            | TypeKind::Union(_)
            | TypeKind::Array(_, _)
            | TypeKind::ArrayI32(_)
    ) || matches!(base, TypeId::STRING | TypeId::STR | TypeId::BYTES)
        || base.is_tuple()
        || base.is_closure_ty()
}

fn build_field_ref_expr(
    table: &mut AstTable,
    self_sym: SymbolId,
    cap_sym: SymbolId,
    cap_ty: TypeId,
    mode: CaptureMode,
    as_place: bool,
    sp: Span,
) -> ExprId {
    let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
    let fld_e = table.pod.push_expr(
        ExprView::FieldAccess {
            base: self_e,
            field: cap_sym,
        },
        sp,
    );
    match mode {
        CaptureMode::ByMove => fld_e,
        CaptureMode::ByRef | CaptureMode::ByMutRef => {
            if as_place || is_agg_like_ty(cap_ty) || cap_ty.is_explicit_ref() {
                fld_e
            } else {
                table.pod.push_expr(ExprView::Deref(fld_e), sp)
            }
        }
    }
}

pub(in crate::syntax::ty) fn rewrite_stmts_for_closure(
    table: &mut AstTable,
    stmts: &[(StmtView, Span)],
    self_sym: SymbolId,
    caps: &HashMap<SymbolId, (TypeId, CaptureMode)>,
    initial_bound: &HashSet<SymbolId>,
) -> Vec<(StmtView, Span)> {
    let mut bound = initial_bound.clone();
    stmts
        .iter()
        .map(|&(st, sp)| {
            let new_st = rewrite_stmt(table, st, sp, self_sym, caps, &mut bound);
            (new_st, sp)
        })
        .collect()
}

fn rewrite_stmt_slice(
    table: &mut AstTable,
    start: u32,
    len: usize,
    self_sym: SymbolId,
    caps: &HashMap<SymbolId, (TypeId, CaptureMode)>,
    bound: &mut HashSet<SymbolId>,
) -> (u32, usize) {
    let mut items = Vec::with_capacity(len);
    for off in 0..len {
        if let Some((st, sp)) = table.pod.stmt_node(StmtId(start + off as u32)) {
            let new_st = rewrite_stmt(table, st, sp, self_sym, caps, bound);
            items.push((new_st, sp));
        }
    }
    let (new_start, new_len) = table.pod.push_stmts(&items);
    (new_start, new_len as usize)
}

fn rewrite_stmt(
    table: &mut AstTable,
    stmt: StmtView,
    sp: Span,
    self_sym: SymbolId,
    caps: &HashMap<SymbolId, (TypeId, CaptureMode)>,
    bound: &mut HashSet<SymbolId>,
) -> StmtView {
    match stmt {
        StmtView::Let {
            name,
            mutable,
            ty,
            init,
        } => {
            let new_init = rewrite_expr(table, init, false, self_sym, caps, bound);
            bound.insert(name);
            StmtView::Let {
                name,
                mutable,
                ty,
                init: new_init,
            }
        }
        StmtView::Assign { target, value } => {
            let new_val = rewrite_expr(table, value, false, self_sym, caps, bound);
            if !bound.contains(&target) {
                if let Some(&(cap_ty, mode)) = caps.get(&target) {
                    let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                    let fld_e = table.pod.push_expr(
                        ExprView::FieldAccess {
                            base: self_e,
                            field: target,
                        },
                        sp,
                    );
                    let target_expr = if mode == CaptureMode::ByMove {
                        fld_e
                    } else if is_agg_like_ty(cap_ty) {
                        fld_e
                    } else {
                        table.pod.push_expr(ExprView::Deref(fld_e), sp)
                    };
                    return StmtView::PathFieldAssign {
                        target_expr,
                        value: new_val,
                    };
                }
            }
            StmtView::Assign {
                target,
                value: new_val,
            }
        }
        StmtView::DerefAssign { target, value } => {
            let new_val = rewrite_expr(table, value, false, self_sym, caps, bound);
            if !bound.contains(&target) && caps.contains_key(&target) {
                let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                let fld_e = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: self_e,
                        field: target,
                    },
                    sp,
                );
                let deref_e = table.pod.push_expr(ExprView::Deref(fld_e), sp);
                return StmtView::PathFieldAssign {
                    target_expr: deref_e,
                    value: new_val,
                };
            }
            StmtView::DerefAssign {
                target,
                value: new_val,
            }
        }
        StmtView::FieldAssign { base, field, value } => {
            let new_val = rewrite_expr(table, value, false, self_sym, caps, bound);
            if !bound.contains(&base) && caps.contains_key(&base) {
                let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                let base_e = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: self_e,
                        field: base,
                    },
                    sp,
                );
                let target_expr = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: base_e,
                        field,
                    },
                    sp,
                );
                return StmtView::PathFieldAssign {
                    target_expr,
                    value: new_val,
                };
            }
            StmtView::FieldAssign {
                base,
                field,
                value: new_val,
            }
        }
        StmtView::IndexAssign { base, index, value } => {
            let new_idx = rewrite_expr(table, index, false, self_sym, caps, bound);
            let new_val = rewrite_expr(table, value, false, self_sym, caps, bound);
            if !bound.contains(&base) && caps.contains_key(&base) {
                let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                let base_e = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: self_e,
                        field: base,
                    },
                    sp,
                );
                let target_expr = table.pod.push_expr(
                    ExprView::SliceIndex {
                        base: base_e,
                        index: new_idx,
                    },
                    sp,
                );
                return StmtView::PathFieldAssign {
                    target_expr,
                    value: new_val,
                };
            }
            StmtView::IndexAssign {
                base,
                index: new_idx,
                value: new_val,
            }
        }
        StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign {
            target_expr: rewrite_expr(table, target_expr, true, self_sym, caps, bound),
            value: rewrite_expr(table, value, false, self_sym, caps, bound),
        },
        StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign {
            ptr_expr: rewrite_expr(table, ptr_expr, false, self_sym, caps, bound),
            value: rewrite_expr(table, value, false, self_sym, caps, bound),
        },
        StmtView::While {
            cond,
            body_start,
            body_len,
        } => {
            let new_cond = rewrite_expr(table, cond, false, self_sym, caps, bound);
            let (ns, nl) =
                rewrite_stmt_slice(table, body_start, body_len as usize, self_sym, caps, bound);
            StmtView::While {
                cond: new_cond,
                body_start: ns,
                body_len: nl as u32,
            }
        }
        StmtView::IfStmt {
            cond,
            then_start,
            then_len,
            else_len,
        } => {
            let new_cond = rewrite_expr(table, cond, false, self_sym, caps, bound);
            let mut then_items = Vec::with_capacity(then_len as usize);
            let mut then_bound = bound.clone();
            for off in 0..then_len as usize {
                if let Some((st, ssp)) = table.pod.stmt_node(StmtId(then_start + off as u32)) {
                    then_items.push((
                        rewrite_stmt(table, st, ssp, self_sym, caps, &mut then_bound),
                        ssp,
                    ));
                }
            }
            let mut else_items = Vec::with_capacity(else_len as usize);
            let mut else_bound = bound.clone();
            for off in 0..else_len as usize {
                if let Some((st, ssp)) =
                    table
                        .pod
                        .stmt_node(StmtId(then_start + then_len as u32 + off as u32))
                {
                    else_items.push((
                        rewrite_stmt(table, st, ssp, self_sym, caps, &mut else_bound),
                        ssp,
                    ));
                }
            }
            let new_then_len = then_items.len() as u16;
            let new_else_len = else_items.len() as u16;
            then_items.extend(else_items);
            let (new_start, _) = table.pod.push_stmts(&then_items);
            StmtView::IfStmt {
                cond: new_cond,
                then_start: new_start,
                then_len: new_then_len,
                else_len: new_else_len,
            }
        }
        StmtView::Print { value, newline } => StmtView::Print {
            value: rewrite_expr(table, value, false, self_sym, caps, bound),
            newline,
        },
        StmtView::Return(value) => {
            StmtView::Return(rewrite_expr(table, value, false, self_sym, caps, bound))
        }
        StmtView::Expr(value) => {
            StmtView::Expr(rewrite_expr(table, value, false, self_sym, caps, bound))
        }
        StmtView::Move { source, dest } => {
            bound.insert(dest);
            if !bound.contains(&source) {
                if let Some(&(cap_ty, mode)) = caps.get(&source) {
                    let init = build_field_ref_expr(table, self_sym, source, cap_ty, mode, false, sp);
                    return StmtView::Let {
                        name: dest,
                        mutable: false,
                        ty: cap_ty,
                        init,
                    };
                }
            }
            StmtView::Move { source, dest }
        }
        StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => stmt,
    }
}

fn rewrite_expr(
    table: &mut AstTable,
    eid: ExprId,
    as_place: bool,
    self_sym: SymbolId,
    caps: &HashMap<SymbolId, (TypeId, CaptureMode)>,
    bound: &HashSet<SymbolId>,
) -> ExprId {
    if eid == ExprId::NONE {
        return eid;
    }
    let Some((view, sp)) = table.pod.expr_node(eid) else {
        return eid;
    };
    let new_view = match view {
        ExprView::Var(sym) => {
            if !bound.contains(&sym) {
                if let Some(&(cap_ty, mode)) = caps.get(&sym) {
                    return build_field_ref_expr(table, self_sym, sym, cap_ty, mode, as_place, sp);
                }
            }
            return eid;
        }
        ExprView::Borrow { kind, target } => {
            if !bound.contains(&target) {
                if let Some(&(cap_ty, mode)) = caps.get(&target) {
                    if mode == CaptureMode::ByMove {
                        return table.pod.push_expr(
                            ExprView::BorrowField {
                                kind,
                                base: self_sym,
                                field: target,
                            },
                            sp,
                        );
                    }
                    let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                    let fld_e = table.pod.push_expr(
                        ExprView::FieldAccess {
                            base: self_e,
                            field: target,
                        },
                        sp,
                    );
                    if is_agg_like_ty(cap_ty) {
                        return table.pod.push_expr(
                            ExprView::BorrowField {
                                kind,
                                base: self_sym,
                                field: target,
                            },
                            sp,
                        );
                    }
                    return fld_e;
                }
            }
            return eid;
        }
        ExprView::BorrowField { kind, base, field } => {
            if !bound.contains(&base) && caps.contains_key(&base) {
                let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                let cap_e = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: self_e,
                        field: base,
                    },
                    sp,
                );
                let _ = kind;
                return table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: cap_e,
                        field,
                    },
                    sp,
                );
            }
            return eid;
        }
        ExprView::FieldAccess { base, field } => ExprView::FieldAccess {
            base: rewrite_expr(table, base, true, self_sym, caps, bound),
            field,
        },
        ExprView::ArrayIndex { base, index } => {
            let new_idx = rewrite_expr(table, index, false, self_sym, caps, bound);
            if !bound.contains(&base) && caps.contains_key(&base) {
                let self_e = table.pod.push_expr(ExprView::Var(self_sym), sp);
                let cap_e = table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: self_e,
                        field: base,
                    },
                    sp,
                );
                return table.pod.push_expr(
                    ExprView::SliceIndex {
                        base: cap_e,
                        index: new_idx,
                    },
                    sp,
                );
            }
            ExprView::ArrayIndex {
                base,
                index: new_idx,
            }
        }
        ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
            base: rewrite_expr(table, base, true, self_sym, caps, bound),
            index: rewrite_expr(table, index, false, self_sym, caps, bound),
        },
        ExprView::SubSlice { base, start, end } => ExprView::SubSlice {
            base: rewrite_expr(table, base, true, self_sym, caps, bound),
            start: rewrite_expr(table, start, false, self_sym, caps, bound),
            end: rewrite_expr(table, end, false, self_sym, caps, bound),
        },
        ExprView::Deref(inner) => {
            ExprView::Deref(rewrite_expr(table, inner, as_place, self_sym, caps, bound))
        }
        ExprView::SliceLen(inner) => {
            ExprView::SliceLen(rewrite_expr(table, inner, true, self_sym, caps, bound))
        }
        ExprView::UnaryNeg(inner) => {
            ExprView::UnaryNeg(rewrite_expr(table, inner, false, self_sym, caps, bound))
        }
        ExprView::Try(inner) => {
            ExprView::Try(rewrite_expr(table, inner, false, self_sym, caps, bound))
        }
        ExprView::UnsafeBlock(inner) => {
            ExprView::UnsafeBlock(rewrite_expr(table, inner, false, self_sym, caps, bound))
        }
        ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf {
            is_mut,
            target: rewrite_expr(table, target, true, self_sym, caps, bound),
        },
        ExprView::Cast { expr: inner, ty } => ExprView::Cast {
            expr: rewrite_expr(table, inner, false, self_sym, caps, bound),
            ty,
        },
        ExprView::Transmute {
            expr: inner,
            target_ty,
        } => ExprView::Transmute {
            expr: rewrite_expr(table, inner, false, self_sym, caps, bound),
            target_ty,
        },
        ExprView::UnionInit {
            union_name,
            field,
            value,
        } => ExprView::UnionInit {
            union_name,
            field,
            value: rewrite_expr(table, value, false, self_sym, caps, bound),
        },
        ExprView::Binary { op, lhs, rhs } => ExprView::Binary {
            op,
            lhs: rewrite_expr(table, lhs, false, self_sym, caps, bound),
            rhs: rewrite_expr(table, rhs, false, self_sym, caps, bound),
        },
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => ExprView::If {
            cond: rewrite_expr(table, cond, false, self_sym, caps, bound),
            then_expr: rewrite_expr(table, then_expr, false, self_sym, caps, bound),
            else_expr: rewrite_expr(table, else_expr, false, self_sym, caps, bound),
            has_else,
        },
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let list = table.pod.expr_list(list_start, arg_count).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .enumerate()
                .map(|(i, a)| {
                    let arg_as_place = i == 0;
                    rewrite_expr(table, a, arg_as_place, self_sym, caps, bound)
                })
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::Call {
                callee,
                list_start: ns,
                arg_count: nl,
            }
        }
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        } => {
            let new_fn = rewrite_expr(table, fn_expr, false, self_sym, caps, bound);
            let list = table.pod.expr_list(list_start, arg_count).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::FnPtrCall {
                fn_expr: new_fn,
                list_start: ns,
                arg_count: nl,
            }
        }
        ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::StructInit {
                struct_name,
                list_start: ns,
                list_len: nl,
            }
        }
        ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::ArrayLit {
                list_start: ns,
                list_len: nl,
            }
        }
        ExprView::TupleLit {
            list_start,
            list_len,
        } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::TupleLit {
                list_start: ns,
                list_len: nl,
            }
        }
        ExprView::EnumInit {
            enum_name,
            variant,
            list_start,
            payload_len,
        } => {
            let list = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start: ns,
                payload_len: nl.min(255) as u8,
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            let new_scrut = rewrite_expr(table, scrutinee, true, self_sym, caps, bound);
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            let mut new_arms = Vec::with_capacity(arms.len());
            for mut arm in arms {
                let mut sub = bound.clone();
                for bi in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
                    if arm.bindings[bi] != SymbolId::NONE {
                        sub.insert(arm.bindings[bi]);
                    }
                }
                arm.body = rewrite_expr(table, arm.body, false, self_sym, caps, &sub);
                new_arms.push(arm);
            }
            let (na_start, na_cnt) = table.pod.push_match_arms(&new_arms);
            ExprView::Match {
                scrutinee: new_scrut,
                arm_start: na_start,
                arm_count: na_cnt,
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            let mut sub = bound.clone();
            let (ns, nl) =
                rewrite_stmt_slice(table, stmt_start, stmt_len as usize, self_sym, caps, &mut sub);
            let new_tail = rewrite_expr(table, tail, false, self_sym, caps, &sub);
            ExprView::Block {
                stmt_start: ns,
                stmt_len: nl as u16,
                tail: new_tail,
            }
        }
        ExprView::Closure {
            closure_idx,
            env_init,
            is_move,
        } => ExprView::Closure {
            closure_idx,
            env_init: rewrite_expr(table, env_init, false, self_sym, caps, bound),
            is_move,
        },
        ExprView::AsyncBlock {
            machine_idx,
            env_init,
            is_move,
        } => ExprView::AsyncBlock {
            machine_idx,
            env_init: rewrite_expr(table, env_init, false, self_sym, caps, bound),
            is_move,
        },
        ExprView::Await {
            future_expr,
            suspend_id,
        } => ExprView::Await {
            future_expr: rewrite_expr(table, future_expr, false, self_sym, caps, bound),
            suspend_id,
        },
        ExprView::DynCoerce {
            expr: inner,
            vtable_spec_idx,
            is_mut,
        } => ExprView::DynCoerce {
            expr: rewrite_expr(table, inner, true, self_sym, caps, bound),
            vtable_spec_idx,
            is_mut,
        },
        ExprView::DynCall {
            dyn_call_idx,
            receiver,
            list_start,
            arg_count,
        } => {
            let new_recv = rewrite_expr(table, receiver, true, self_sym, caps, bound);
            let list = table.pod.expr_list(list_start, arg_count).to_vec();
            let new_list: Vec<ExprId> = list
                .into_iter()
                .map(|a| rewrite_expr(table, a, false, self_sym, caps, bound))
                .collect();
            let (ns, nl) = table.pod.push_expr_list(&new_list);
            ExprView::DynCall {
                dyn_call_idx,
                receiver: new_recv,
                list_start: ns,
                arg_count: nl,
            }
        }
        _ => return eid,
    };
    table.pod.push_expr(new_view, sp)
}
