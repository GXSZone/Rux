//! Downstream AST call-site discovery and monomorphized callee rewriting walker.

use super::registry::{infer_expr_ty_in, ExternCrateRegistry};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{ExprId, StmtId, SymbolId, TypeId};
use std::collections::HashMap;

pub(super) struct CallWalkCtx<'a> {
    pub(super) alias_map: &'a HashMap<String, String>,
    pub(super) registry: &'a ExternCrateRegistry,
    pub(super) collected: Vec<(String, String, Vec<TypeId>)>,
    pub(super) rewrites: Option<&'a HashMap<(String, Vec<TypeId>), SymbolId>>,
}

impl<'a> CallWalkCtx<'a> {
    pub(super) fn walk_stmts(
        &mut self,
        table: &mut AstTable,
        start: u32,
        len: u32,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> (u32, u32) {
        if len == 0 || depth >= 32 {
            return (start, len);
        }
        let mut out = if self.rewrites.is_some() {
            Vec::with_capacity(len as usize)
        } else {
            Vec::new()
        };
        for off in 0..len {
            let Some((sv, sp)) = table.pod.stmt_node(StmtId(start + off)) else {
                continue;
            };
            let mapped = match sv {
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => {
                    let ni = self.walk_expr(table, init, vars, depth + 1);
                    let resolved = if ty != TypeId::UNKNOWN {
                        ty
                    } else {
                        infer_expr_ty_in(table, vars, ni, 0)
                    };
                    if resolved != TypeId::UNKNOWN {
                        vars.insert(name, resolved);
                    }
                    StmtView::Let {
                        name,
                        mutable,
                        ty,
                        init: ni,
                    }
                }
                StmtView::Assign { target, value } => StmtView::Assign {
                    target,
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::FieldAssign { base, field, value } => StmtView::FieldAssign {
                    base,
                    field,
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::IndexAssign { base, index, value } => StmtView::IndexAssign {
                    base,
                    index: self.walk_expr(table, index, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::DerefAssign { target, value } => StmtView::DerefAssign {
                    target,
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::Print { value, newline } => StmtView::Print {
                    value: self.walk_expr(table, value, vars, depth + 1),
                    newline,
                },
                StmtView::Return(v) => StmtView::Return(self.walk_expr(table, v, vars, depth + 1)),
                StmtView::Expr(v) => StmtView::Expr(self.walk_expr(table, v, vars, depth + 1)),
                StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign {
                    target_expr: self.walk_expr(table, target_expr, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign {
                    ptr_expr: self.walk_expr(table, ptr_expr, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::LetElse(idx) => StmtView::LetElse(idx),
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let nc = self.walk_expr(table, cond, vars, depth + 1);
                    let (bs, bl) = self.walk_stmts(table, body_start, body_len, vars, depth + 1);
                    StmtView::While {
                        cond: nc,
                        body_start: bs,
                        body_len: bl,
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    let nc = self.walk_expr(table, cond, vars, depth + 1);
                    let (ts, _) = self.walk_stmts(
                        table,
                        then_start,
                        (then_len + else_len) as u32,
                        vars,
                        depth + 1,
                    );
                    StmtView::IfStmt {
                        cond: nc,
                        then_start: ts,
                        then_len,
                        else_len,
                    }
                }
                other => other,
            };
            if self.rewrites.is_some() {
                out.push((mapped, sp));
            }
        }
        if self.rewrites.is_some() {
            table.pod.push_stmts(&out)
        } else {
            (start, len)
        }
    }

    fn walk_expr_list(
        &mut self,
        table: &mut AstTable,
        start: u32,
        len: u16,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> (u32, u16, Vec<ExprId>) {
        let orig = table.pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = orig
            .iter()
            .map(|&a| self.walk_expr(table, a, vars, depth + 1))
            .collect();
        if self.rewrites.is_some() {
            let (ns, nl) = table.pod.push_expr_list(&mapped);
            (ns, nl, mapped)
        } else {
            (start, len, mapped)
        }
    }

    fn walk_expr(
        &mut self,
        table: &mut AstTable,
        eid: ExprId,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> ExprId {
        if eid == ExprId::NONE || depth >= 64 {
            return eid;
        }
        let Some((view, span)) = table.pod.expr_node(eid) else {
            return eid;
        };
        let new_view = match view {
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let (nls, nac, mapped_args) =
                    self.walk_expr_list(table, list_start, arg_count, vars, depth);
                let raw = table.symbols.resolve(callee);
                let resolved = self
                    .alias_map
                    .get(raw)
                    .map(String::as_str)
                    .unwrap_or(raw)
                    .to_string();
                let arg_tys: Vec<TypeId> = mapped_args
                    .iter()
                    .map(|&a| {
                        let t = infer_expr_ty_in(table, vars, a, 0);
                        if t == TypeId::UNKNOWN {
                            TypeId::I32
                        } else {
                            t
                        }
                    })
                    .collect();
                if self.rewrites.is_none() {
                    if let Some((cn, item)) = resolved.split_once("::") {
                        if self.registry.get(cn).is_some() {
                            self.collected
                                .push((cn.to_string(), item.to_string(), arg_tys));
                        }
                    }
                    return eid;
                }
                let new_callee = self
                    .rewrites
                    .and_then(|r| r.get(&(resolved, arg_tys)).copied())
                    .unwrap_or(callee);
                ExprView::Call {
                    callee: new_callee,
                    list_start: nls,
                    arg_count: nac,
                }
            }
            ExprView::Binary { op, lhs, rhs } => ExprView::Binary {
                op,
                lhs: self.walk_expr(table, lhs, vars, depth + 1),
                rhs: self.walk_expr(table, rhs, vars, depth + 1),
            },
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
                base: self.walk_expr(table, base, vars, depth + 1),
                index: self.walk_expr(table, index, vars, depth + 1),
            },
            ExprView::Deref(i) => ExprView::Deref(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess {
                base: self.walk_expr(table, base, vars, depth + 1),
                field,
            },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex {
                base,
                index: self.walk_expr(table, index, vars, depth + 1),
            },
            ExprView::SliceLen(i) => ExprView::SliceLen(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::Try(i) => ExprView::Try(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::Cast { expr, ty } => ExprView::Cast {
                expr: self.walk_expr(table, expr, vars, depth + 1),
                ty,
            },
            ExprView::UnaryNeg(i) => ExprView::UnaryNeg(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::UnsafeBlock(i) => {
                ExprView::UnsafeBlock(self.walk_expr(table, i, vars, depth + 1))
            }
            ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf {
                is_mut,
                target: self.walk_expr(table, target, vars, depth + 1),
            },
            ExprView::Transmute { expr, target_ty } => ExprView::Transmute {
                expr: self.walk_expr(table, expr, vars, depth + 1),
                target_ty,
            },
            ExprView::UnionInit {
                union_name,
                field,
                value,
            } => ExprView::UnionInit {
                union_name,
                field,
                value: self.walk_expr(table, value, vars, depth + 1),
            },
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => ExprView::If {
                cond: self.walk_expr(table, cond, vars, depth + 1),
                then_expr: self.walk_expr(table, then_expr, vars, depth + 1),
                else_expr: if has_else {
                    self.walk_expr(table, else_expr, vars, depth + 1)
                } else {
                    else_expr
                },
                has_else,
            },
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let (ns, nl) = self.walk_stmts(table, stmt_start, stmt_len as u32, vars, depth + 1);
                ExprView::Block {
                    stmt_start: ns,
                    stmt_len: nl.min(u16::MAX as u32) as u16,
                    tail: self.walk_expr(table, tail, vars, depth + 1),
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut = self.walk_expr(table, scrutinee, vars, depth + 1);
                let orig = table.pod.match_arms(arm_start, arm_count).to_vec();
                let mut_masks = table.pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let ref_masks = table.pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let mut new_arms = Vec::with_capacity(orig.len());
                for mut arm in orig {
                    arm.body = self.walk_expr(table, arm.body, vars, depth + 1);
                    new_arms.push(arm);
                }
                if self.rewrites.is_none() {
                    return eid;
                }
                let (nas, nac) =
                    table
                        .pod
                        .push_match_arms_with_muts_and_refs(&new_arms, &mut_masks, &ref_masks);
                ExprView::Match {
                    scrutinee: scrut,
                    arm_start: nas,
                    arm_count: nac,
                }
            }
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::StructInit {
                    struct_name,
                    list_start: nls,
                    list_len: nll,
                }
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => {
                let (nls, nll, _) =
                    self.walk_expr_list(table, list_start, payload_len as u16, vars, depth);
                ExprView::EnumInit {
                    enum_name,
                    variant,
                    list_start: nls,
                    payload_len: nll.min(255) as u8,
                }
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::ArrayLit {
                    list_start: nls,
                    list_len: nll,
                }
            }
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::TupleLit {
                    list_start: nls,
                    list_len: nll,
                }
            }
            other => other,
        };
        if self.rewrites.is_some() {
            table.pod.push_expr(new_view, span)
        } else {
            eid
        }
    }
}
