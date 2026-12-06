//! Free-variable capture scanning and minimal capture-mode analysis for closures.

use crate::core::cold_meta::{CaptureMode, ClosureFnKind};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId};
use crate::syntax::state::PodParser;
use std::collections::{HashMap, HashSet};

pub(in crate::syntax::ty) struct CaptureAnalysis {
    pub(in crate::syntax::ty) captures: Vec<(SymbolId, TypeId, CaptureMode)>,
    pub(in crate::syntax::ty) fn_kind: ClosureFnKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessUsage {
    Read,
    Mutate,
    Consume,
}

#[derive(Debug, Clone, Copy, Default)]
struct VarUsageFlags {
    mutated: bool,
    consumed: bool,
}

impl VarUsageFlags {
    fn record(&mut self, usage: AccessUsage) {
        match usage {
            AccessUsage::Read => {}
            AccessUsage::Mutate => self.mutated = true,
            AccessUsage::Consume => self.consumed = true,
        }
    }
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax::ty) fn analyze_closure_captures(
        &self,
        stmts: &[(StmtView, Span)],
        params: &[(SymbolId, TypeId)],
        outer_locals: &HashMap<SymbolId, TypeId>,
        is_move: bool,
    ) -> CaptureAnalysis {
        let mut bound: HashSet<SymbolId> = params.iter().map(|&(s, _)| s).collect();
        let mut order: Vec<SymbolId> = Vec::new();
        let mut usages: HashMap<SymbolId, VarUsageFlags> = HashMap::new();
        for &(stmt, _) in stmts {
            self.scan_stmt_usage(stmt, outer_locals, &mut bound, &mut usages, &mut order);
        }

        let mut fn_kind = ClosureFnKind::Fn;
        let mut captures = Vec::with_capacity(order.len());
        for sym in order {
            let cap_ty = outer_locals.get(&sym).copied().unwrap_or(TypeId::I32);
            let flags = usages.get(&sym).copied().unwrap_or_default();
            let is_copy = self.is_copy_type_syntax(cap_ty);

            if flags.consumed && !is_copy {
                fn_kind = ClosureFnKind::FnOnce;
            } else if flags.mutated && fn_kind == ClosureFnKind::Fn {
                fn_kind = ClosureFnKind::FnMut;
            }

            let mode = if is_move {
                CaptureMode::ByMove
            } else if flags.consumed && !is_copy {
                CaptureMode::ByMove
            } else if flags.mutated {
                CaptureMode::ByMutRef
            } else {
                CaptureMode::ByRef
            };
            captures.push((sym, cap_ty, mode));
        }

        CaptureAnalysis { captures, fn_kind }
    }

    fn record_usage(
        outer_locals: &HashMap<SymbolId, TypeId>,
        bound: &HashSet<SymbolId>,
        usages: &mut HashMap<SymbolId, VarUsageFlags>,
        order: &mut Vec<SymbolId>,
        sym: SymbolId,
        usage: AccessUsage,
    ) {
        if bound.contains(&sym) || !outer_locals.contains_key(&sym) {
            return;
        }
        let entry = usages.entry(sym).or_insert_with(|| {
            order.push(sym);
            VarUsageFlags::default()
        });
        entry.record(usage);
    }

    fn root_var_of_expr(&self, mut eid: ExprId) -> Option<SymbolId> {
        for _ in 0..16 {
            let (view, _) = self.table.pod.expr_node(eid)?;
            match view {
                ExprView::Var(s) | ExprView::Borrow { target: s, .. } => return Some(s),
                ExprView::BorrowField { base, .. } | ExprView::ArrayIndex { base, .. } => {
                    return Some(base);
                }
                ExprView::Deref(inner)
                | ExprView::FieldAccess { base: inner, .. }
                | ExprView::SliceIndex { base: inner, .. } => eid = inner,
                _ => return None,
            }
        }
        None
    }

    fn scan_stmt_usage(
        &self,
        stmt: StmtView,
        outer_locals: &HashMap<SymbolId, TypeId>,
        bound: &mut HashSet<SymbolId>,
        usages: &mut HashMap<SymbolId, VarUsageFlags>,
        order: &mut Vec<SymbolId>,
    ) {
        match stmt {
            StmtView::Let { name, init, .. } => {
                self.scan_expr_usage(
                    init,
                    AccessUsage::Consume,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
                bound.insert(name);
            }
            StmtView::Assign { target, value }
            | StmtView::DerefAssign { target, value }
            | StmtView::FieldAssign {
                base: target,
                value,
                ..
            } => {
                Self::record_usage(
                    outer_locals,
                    bound,
                    usages,
                    order,
                    target,
                    AccessUsage::Mutate,
                );
                self.scan_expr_usage(
                    value,
                    AccessUsage::Consume,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
            }
            StmtView::IndexAssign { base, index, value } => {
                Self::record_usage(outer_locals, bound, usages, order, base, AccessUsage::Mutate);
                self.scan_expr_usage(index, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(
                    value,
                    AccessUsage::Consume,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
            } => {
                if let Some(root) = self.root_var_of_expr(target_expr) {
                    Self::record_usage(
                        outer_locals,
                        bound,
                        usages,
                        order,
                        root,
                        AccessUsage::Mutate,
                    );
                }
                self.scan_expr_usage(
                    target_expr,
                    AccessUsage::Mutate,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
                self.scan_expr_usage(
                    value,
                    AccessUsage::Consume,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                self.scan_expr_usage(cond, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_stmt_slice_usage(
                    body_start as usize,
                    body_len as usize,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                self.scan_expr_usage(cond, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_stmt_slice_usage(
                    then_start as usize,
                    then_len as usize,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
                if else_len > 0 {
                    self.scan_stmt_slice_usage(
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        outer_locals,
                        bound,
                        usages,
                        order,
                    );
                }
            }
            StmtView::Print { value, .. } | StmtView::Expr(value) => {
                self.scan_expr_usage(value, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            StmtView::Return(value) => {
                self.scan_expr_usage(
                    value,
                    AccessUsage::Consume,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
            }
            StmtView::Move { source, dest } => {
                Self::record_usage(
                    outer_locals,
                    bound,
                    usages,
                    order,
                    source,
                    AccessUsage::Consume,
                );
                bound.insert(dest);
            }
            StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
        }
    }

    fn scan_stmt_slice_usage(
        &self,
        start: usize,
        len: usize,
        outer_locals: &HashMap<SymbolId, TypeId>,
        bound: &mut HashSet<SymbolId>,
        usages: &mut HashMap<SymbolId, VarUsageFlags>,
        order: &mut Vec<SymbolId>,
    ) {
        for idx in start..(start + len) {
            if let Some((st, _)) = self.table.pod.stmt_node(StmtId(idx as u32)) {
                self.scan_stmt_usage(st, outer_locals, bound, usages, order);
            }
        }
    }

    fn call_arg_usage(&self, callee: SymbolId, arg_idx: usize) -> AccessUsage {
        let cname = self.table.symbols.resolve(callee);
        if arg_idx == 0 {
            if matches!(
                cname,
                "Vec::push"
                    | "Vec::pop"
                    | "Vec::clear"
                    | "Vec::set_len"
                    | "String::push_str"
                    | "String::push_byte"
                    | "String::clear"
                    | "HashMap::insert"
                    | "HashMap::remove"
                    | "HashMap::clear"
                    | "atomic::store"
                    | "atomic::swap"
                    | "atomic::fetch_add"
                    | "atomic::fetch_sub"
                    | "atomic::fetch_and"
                    | "atomic::fetch_or"
                    | "atomic::fetch_xor"
                    | "atomic::compare_exchange"
                    | "atomic::compare_exchange_weak"
            ) {
                return AccessUsage::Mutate;
            }
            if matches!(
                cname,
                "Vec::len"
                    | "String::len"
                    | "String::as_str"
                    | "String::as_bytes"
                    | "String::byte_at"
                    | "HashMap::len"
                    | "HashMap::contains_key"
                    | "HashMap::get"
                    | "HashMap::index"
                    | "atomic::load"
                    | "__rux_str_trim"
                    | "__rux_str_starts_with"
                    | "__rux_str_ends_with"
                    | "__rux_str_parse_i32"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
            ) || cname.rsplit("::").next().is_some_and(|m| {
                matches!(
                    m,
                    "clone"
                        | "len"
                        | "is_empty"
                        | "as_str"
                        | "as_bytes"
                        | "as_ptr"
                        | "lines"
                        | "chars"
                        | "split"
                        | "trim"
                        | "contains"
                        | "contains_key"
                        | "starts_with"
                        | "ends_with"
                        | "iter"
                        | "keys"
                        | "values"
                        | "get"
                        | "first"
                        | "last"
                        | "exists"
                        | "is_file"
                        | "is_dir"
                        | "to_str"
                        | "file_name"
                        | "extension"
                        | "parent"
                        | "join"
                        | "as_path"
                )
            }) {
                return AccessUsage::Read;
            }
        }
        if cname.starts_with("__rux_print") {
            return AccessUsage::Read;
        }
        if let Some(fn_idx) = self.table.functions.iter().position(|f| f.name == callee) {
            if let Some(Some(bk)) = self
                .table
                .fn_param_borrows
                .get(fn_idx)
                .and_then(|bs| bs.get(arg_idx))
                .copied()
            {
                return match bk {
                    BorrowKind::Shared => AccessUsage::Read,
                    BorrowKind::Mutable => AccessUsage::Mutate,
                };
            }
            if arg_idx == 0 {
                if let Some(bk) = self.table.functions[fn_idx].receiver_borrow {
                    return match bk {
                        BorrowKind::Shared => AccessUsage::Read,
                        BorrowKind::Mutable => AccessUsage::Mutate,
                    };
                }
            }
        }
        AccessUsage::Consume
    }

    fn scan_expr_usage(
        &self,
        eid: ExprId,
        ctx_usage: AccessUsage,
        outer_locals: &HashMap<SymbolId, TypeId>,
        bound: &HashSet<SymbolId>,
        usages: &mut HashMap<SymbolId, VarUsageFlags>,
        order: &mut Vec<SymbolId>,
    ) {
        if eid == ExprId::NONE {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(eid) else {
            return;
        };
        match view {
            ExprView::Var(sym) => {
                Self::record_usage(outer_locals, bound, usages, order, sym, ctx_usage);
            }
            ExprView::Borrow { kind, target }
            | ExprView::BorrowField {
                kind, base: target, ..
            } => {
                let u = if kind == BorrowKind::Mutable {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                Self::record_usage(outer_locals, bound, usages, order, target, u);
            }
            ExprView::RawAddrOf { is_mut, target } => {
                let u = if is_mut {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                self.scan_expr_usage(target, u, outer_locals, bound, usages, order);
            }
            ExprView::FieldAccess { base, .. } => {
                let sub_u = if ctx_usage == AccessUsage::Mutate {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                self.scan_expr_usage(base, sub_u, outer_locals, bound, usages, order);
            }
            ExprView::Deref(e) => {
                let sub_u = if ctx_usage == AccessUsage::Mutate {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                self.scan_expr_usage(e, sub_u, outer_locals, bound, usages, order);
            }
            ExprView::SliceLen(e) | ExprView::UnaryNeg(e) | ExprView::Cast { expr: e, .. } => {
                self.scan_expr_usage(e, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            ExprView::Try(e)
            | ExprView::UnsafeBlock(e)
            | ExprView::Transmute { expr: e, .. }
            | ExprView::Closure { env_init: e, .. }
            | ExprView::AsyncBlock { env_init: e, .. } => {
                self.scan_expr_usage(e, ctx_usage, outer_locals, bound, usages, order);
            }
            ExprView::Await { future_expr, .. } => {
                self.scan_expr_usage(future_expr, AccessUsage::Consume, outer_locals, bound, usages, order);
            }
            ExprView::DynCoerce {
                expr: e, is_mut, ..
            } => {
                let sub_u = if is_mut {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                self.scan_expr_usage(e, sub_u, outer_locals, bound, usages, order);
            }
            ExprView::DynCall {
                dyn_call_idx,
                receiver,
                list_start,
                arg_count,
            } => {
                let is_mut = self
                    .table
                    .cold
                    .pools()
                    .dyn_calls
                    .get(dyn_call_idx as usize)
                    .is_some_and(|m| m.receiver_borrow == crate::core::BorrowKind::Mutable);
                let recv_u = if is_mut {
                    AccessUsage::Mutate
                } else {
                    AccessUsage::Read
                };
                self.scan_expr_usage(receiver, recv_u, outer_locals, bound, usages, order);
                let list = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for a in list {
                    self.scan_expr_usage(a, AccessUsage::Consume, outer_locals, bound, usages, order);
                }
            }
            ExprView::UnionInit { value: e, .. } => {
                self.scan_expr_usage(e, AccessUsage::Consume, outer_locals, bound, usages, order);
            }
            ExprView::Binary { lhs, rhs, .. } => {
                self.scan_expr_usage(lhs, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(rhs, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            ExprView::ArrayIndex { base, index } => {
                Self::record_usage(outer_locals, bound, usages, order, base, AccessUsage::Read);
                self.scan_expr_usage(index, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            ExprView::SliceIndex { base, index } => {
                self.scan_expr_usage(base, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(index, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            ExprView::SubSlice { base, start, end } => {
                self.scan_expr_usage(base, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(start, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(end, AccessUsage::Read, outer_locals, bound, usages, order);
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                self.scan_expr_usage(cond, AccessUsage::Read, outer_locals, bound, usages, order);
                self.scan_expr_usage(then_expr, ctx_usage, outer_locals, bound, usages, order);
                self.scan_expr_usage(else_expr, ctx_usage, outer_locals, bound, usages, order);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let list = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for (i, a) in list.into_iter().enumerate() {
                    let arg_u = self.call_arg_usage(callee, i);
                    self.scan_expr_usage(a, arg_u, outer_locals, bound, usages, order);
                }
            }
            ExprView::FnPtrCall {
                fn_expr,
                list_start,
                arg_count,
            } => {
                self.scan_expr_usage(
                    fn_expr,
                    AccessUsage::Read,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
                let list = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for a in list {
                    self.scan_expr_usage(
                        a,
                        AccessUsage::Consume,
                        outer_locals,
                        bound,
                        usages,
                        order,
                    );
                }
            }
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            }
            | ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                let list = self.table.pod.expr_list(list_start, list_len).to_vec();
                for a in list {
                    self.scan_expr_usage(
                        a,
                        AccessUsage::Consume,
                        outer_locals,
                        bound,
                        usages,
                        order,
                    );
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                let list = self.table.pod.expr_list(list_start, payload_len as u16).to_vec();
                for a in list {
                    self.scan_expr_usage(
                        a,
                        AccessUsage::Consume,
                        outer_locals,
                        bound,
                        usages,
                        order,
                    );
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                self.scan_expr_usage(
                    scrutinee,
                    AccessUsage::Read,
                    outer_locals,
                    bound,
                    usages,
                    order,
                );
                let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
                for arm in arms {
                    let mut sub = bound.clone();
                    for bi in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
                        if arm.bindings[bi] != SymbolId::NONE {
                            sub.insert(arm.bindings[bi]);
                        }
                    }
                    self.scan_expr_usage(arm.body, ctx_usage, outer_locals, &sub, usages, order);
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let mut sub = bound.clone();
                self.scan_stmt_slice_usage(
                    stmt_start as usize,
                    stmt_len as usize,
                    outer_locals,
                    &mut sub,
                    usages,
                    order,
                );
                self.scan_expr_usage(tail, ctx_usage, outer_locals, &sub, usages, order);
            }
            ExprView::InlineAsm(asm_idx) => {
                if let Some(spec) = self.table.cold.inline_asm(asm_idx).cloned() {
                    for op in &spec.operands {
                        self.scan_expr_usage(
                            op.expr,
                            AccessUsage::Read,
                            outer_locals,
                            bound,
                            usages,
                            order,
                        );
                        if let Some(target_sym) = op.out_target {
                            Self::record_usage(
                                outer_locals,
                                bound,
                                usages,
                                order,
                                target_sym,
                                AccessUsage::Mutate,
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
