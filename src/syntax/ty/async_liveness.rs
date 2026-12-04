//! Across-`.await` liveness analysis and greedy interval slot aliasing for
//! stackless `async` state machines in `rux::syntax`.
//!
//! Boundary invariant: depends solely on `crate::core`.

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{ExprId, Span, StmtId, SymbolId, TypeId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub(in crate::syntax::ty) struct AsyncLiveVar {
    pub(in crate::syntax::ty) name: SymbolId,
    pub(in crate::syntax::ty) ty: TypeId,
    pub(in crate::syntax::ty) def_stage: u16,
    pub(in crate::syntax::ty) last_use_stage: u16,
    pub(in crate::syntax::ty) slot_group: u32,
    pub(in crate::syntax::ty) span: Span,
}

#[derive(Debug, Clone)]
pub(in crate::syntax::ty) struct AsyncSlotGroup {
    pub(in crate::syntax::ty) group_idx: u32,
    pub(in crate::syntax::ty) rep_ty: TypeId,
    pub(in crate::syntax::ty) size_bytes: u32,
    pub(in crate::syntax::ty) align_bytes: u32,
    pub(in crate::syntax::ty) max_end_stage: u16,
    pub(in crate::syntax::ty) allow_alias: bool,
}

#[derive(Debug, Clone, Default)]
pub(in crate::syntax::ty) struct AsyncLivenessPlan {
    pub(in crate::syntax::ty) live_vars: Vec<AsyncLiveVar>,
    pub(in crate::syntax::ty) slot_groups: Vec<AsyncSlotGroup>,
    pub(in crate::syntax::ty) entry_last_uses: HashMap<SymbolId, u16>,
}

struct DeclRecord {
    name: SymbolId,
    ty: TypeId,
    def_stage: u16,
    last_use_stage: u16,
    span: Span,
}

struct LivenessWalker<'a> {
    table: &'a AstTable,
    local_var_types: &'a HashMap<SymbolId, TypeId>,
    resolve_expr_ty: &'a dyn Fn(ExprId) -> Option<TypeId>,
    param_set: HashSet<SymbolId>,
    decls: Vec<DeclRecord>,
    active_decl: HashMap<SymbolId, usize>,
    entry_last_uses: HashMap<SymbolId, u16>,
    entry_use_trace: Vec<SymbolId>,
    cur_stage: u16,
}

impl<'a> LivenessWalker<'a> {
    fn record_use(&mut self, sym: SymbolId) {
        if let Some(&idx) = self.active_decl.get(&sym) {
            if self.cur_stage > self.decls[idx].last_use_stage {
                self.decls[idx].last_use_stage = self.cur_stage;
            }
        } else if let Some(last) = self.entry_last_uses.get_mut(&sym) {
            if self.cur_stage > *last {
                *last = self.cur_stage;
            }
            self.entry_use_trace.push(sym);
        }
    }

    fn declare_local(&mut self, name: SymbolId, decl_ty: TypeId, init: ExprId, sp: Span) {
        if self.param_set.contains(&name) && self.active_decl.get(&name).is_none() {
            // Unreachable normal case; keep local shadow distinct from param set.
        }
        let resolved_ty = if decl_ty != TypeId::UNKNOWN {
            decl_ty
        } else {
            (self.resolve_expr_ty)(init)
                .or_else(|| self.local_var_types.get(&name).copied())
                .unwrap_or(TypeId::I32)
        };
        let idx = self.decls.len();
        self.decls.push(DeclRecord {
            name,
            ty: resolved_ty,
            def_stage: self.cur_stage,
            last_use_stage: self.cur_stage,
            span: sp,
        });
        self.active_decl.insert(name, idx);
    }

    fn walk_stmt_list(&mut self, stmts: &[(StmtView, Span)], used_in_scope: &mut HashSet<usize>) {
        for &(stmt, sp) in stmts {
            self.walk_stmt(stmt, sp, used_in_scope);
        }
    }

    fn walk_stmt_slice(
        &mut self,
        start: u32,
        len: usize,
        used_in_scope: &mut HashSet<usize>,
    ) {
        for off in 0..len {
            if let Some((stmt, sp)) = self.table.pod.stmt_node(StmtId(start + off as u32)) {
                self.walk_stmt(stmt, sp, used_in_scope);
            }
        }
    }

    fn walk_stmt(&mut self, stmt: StmtView, sp: Span, used_in_scope: &mut HashSet<usize>) {
        match stmt {
            StmtView::Let {
                name,
                ty,
                init,
                ..
            } => {
                self.walk_expr(init, used_in_scope);
                self.declare_local(name, ty, init, sp);
            }
            StmtView::Assign { target, value }
            | StmtView::DerefAssign { target, value }
            | StmtView::FieldAssign {
                base: target,
                value,
                ..
            } => {
                self.walk_expr(value, used_in_scope);
                if let Some(&idx) = self.active_decl.get(&target) {
                    used_in_scope.insert(idx);
                }
                self.record_use(target);
            }
            StmtView::IndexAssign { base, index, value } => {
                self.walk_expr(index, used_in_scope);
                self.walk_expr(value, used_in_scope);
                if let Some(&idx) = self.active_decl.get(&base) {
                    used_in_scope.insert(idx);
                }
                self.record_use(base);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
            } => {
                self.walk_expr(target_expr, used_in_scope);
                self.walk_expr(value, used_in_scope);
            }
            StmtView::Return(e) | StmtView::Expr(e) | StmtView::Print { value: e, .. } => {
                self.walk_expr(e, used_in_scope);
            }
            StmtView::Move { source, dest } => {
                if let Some(&idx) = self.active_decl.get(&source) {
                    used_in_scope.insert(idx);
                }
                self.record_use(source);
                if let Some(&idx) = self.active_decl.get(&dest) {
                    used_in_scope.insert(idx);
                }
                self.record_use(dest);
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                let entry_stage = self.cur_stage;
                let decl_len_before_loop = self.decls.len();
                let entry_trace_mark = self.entry_use_trace.len();
                let mut loop_used = HashSet::new();
                self.walk_expr(cond, &mut loop_used);
                self.walk_stmt_slice(body_start, body_len as usize, &mut loop_used);
                let exit_stage = self.cur_stage;
                if exit_stage > entry_stage {
                    for &idx in &loop_used {
                        if idx < decl_len_before_loop
                            && exit_stage > self.decls[idx].last_use_stage
                        {
                            self.decls[idx].last_use_stage = exit_stage;
                        }
                    }
                    for &sym in &self.entry_use_trace[entry_trace_mark..] {
                        if let Some(last) = self.entry_last_uses.get_mut(&sym) {
                            if exit_stage > *last {
                                *last = exit_stage;
                            }
                        }
                    }
                }
                used_in_scope.extend(loop_used);
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                self.walk_expr(cond, used_in_scope);
                let branch_entry = self.cur_stage;
                self.walk_stmt_slice(then_start, then_len as usize, used_in_scope);
                let after_then = self.cur_stage;
                self.cur_stage = branch_entry;
                self.walk_stmt_slice(
                    then_start + then_len as u32,
                    else_len as usize,
                    used_in_scope,
                );
                let after_else = self.cur_stage;
                self.cur_stage = after_then.max(after_else);
            }
            StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
        }
    }

    fn walk_expr(&mut self, eid: ExprId, used_in_scope: &mut HashSet<usize>) {
        if eid == ExprId::NONE {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(eid) else {
            return;
        };
        match view {
            ExprView::Var(sym)
            | ExprView::Borrow { target: sym, .. }
            | ExprView::BorrowField { base: sym, .. } => {
                if let Some(&idx) = self.active_decl.get(&sym) {
                    used_in_scope.insert(idx);
                }
                self.record_use(sym);
            }
            ExprView::ArrayIndex { base, index } => {
                if let Some(&idx) = self.active_decl.get(&base) {
                    used_in_scope.insert(idx);
                }
                self.record_use(base);
                self.walk_expr(index, used_in_scope);
            }
            ExprView::Deref(inner)
            | ExprView::FieldAccess { base: inner, .. }
            | ExprView::SliceLen(inner)
            | ExprView::Try(inner)
            | ExprView::UnaryNeg(inner)
            | ExprView::UnsafeBlock(inner)
            | ExprView::RawAddrOf { target: inner, .. }
            | ExprView::UnionInit { value: inner, .. }
            | ExprView::Cast { expr: inner, .. }
            | ExprView::Transmute { expr: inner, .. }
            | ExprView::Closure {
                env_init: inner, ..
            }
            | ExprView::AsyncBlock {
                env_init: inner, ..
            }
            | ExprView::DynCoerce { expr: inner, .. } => {
                self.walk_expr(inner, used_in_scope);
            }
            ExprView::Await {
                future_expr,
                suspend_id,
            } => {
                self.walk_expr(future_expr, used_in_scope);
                let next_stage = suspend_id.saturating_add(1);
                if next_stage > self.cur_stage {
                    self.cur_stage = next_stage;
                }
            }
            ExprView::Binary { lhs, rhs, .. } | ExprView::SliceIndex { base: lhs, index: rhs } => {
                self.walk_expr(lhs, used_in_scope);
                self.walk_expr(rhs, used_in_scope);
            }
            ExprView::SubSlice { base, start, end } => {
                self.walk_expr(base, used_in_scope);
                self.walk_expr(start, used_in_scope);
                self.walk_expr(end, used_in_scope);
            }
            ExprView::Call {
                list_start,
                arg_count,
                ..
            } => {
                let args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for arg in args {
                    self.walk_expr(arg, used_in_scope);
                }
            }
            ExprView::FnPtrCall {
                fn_expr,
                list_start,
                arg_count,
            } => {
                self.walk_expr(fn_expr, used_in_scope);
                let args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for arg in args {
                    self.walk_expr(arg, used_in_scope);
                }
            }
            ExprView::DynCall {
                receiver,
                list_start,
                arg_count,
                ..
            } => {
                self.walk_expr(receiver, used_in_scope);
                let args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                for arg in args {
                    self.walk_expr(arg, used_in_scope);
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
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                for item in items {
                    self.walk_expr(item, used_in_scope);
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                let items = self
                    .table
                    .pod
                    .expr_list(list_start, payload_len as u16)
                    .to_vec();
                for item in items {
                    self.walk_expr(item, used_in_scope);
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                self.walk_stmt_slice(stmt_start, stmt_len as usize, used_in_scope);
                self.walk_expr(tail, used_in_scope);
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                self.walk_expr(cond, used_in_scope);
                let branch_entry = self.cur_stage;
                self.walk_expr(then_expr, used_in_scope);
                let after_then = self.cur_stage;
                self.cur_stage = branch_entry;
                if has_else {
                    self.walk_expr(else_expr, used_in_scope);
                }
                let after_else = self.cur_stage;
                self.cur_stage = after_then.max(after_else);
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                self.walk_expr(scrutinee, used_in_scope);
                let entry_stage = self.cur_stage;
                let mut max_arm_stage = entry_stage;
                let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
                for arm in arms {
                    self.cur_stage = entry_stage;
                    for &bsym in arm.bindings.iter().take(arm.binding_count as usize) {
                        if bsym != SymbolId::NONE {
                            let bty = self
                                .local_var_types
                                .get(&bsym)
                                .copied()
                                .unwrap_or(TypeId::I32);
                            let idx = self.decls.len();
                            self.decls.push(DeclRecord {
                                name: bsym,
                                ty: bty,
                                def_stage: entry_stage,
                                last_use_stage: entry_stage,
                                span: arm.span,
                            });
                            self.active_decl.insert(bsym, idx);
                        }
                    }
                    self.walk_expr(arm.body, used_in_scope);
                    if self.cur_stage > max_arm_stage {
                        max_arm_stage = self.cur_stage;
                    }
                }
                self.cur_stage = max_arm_stage;
            }
            ExprView::IntLit(_)
            | ExprView::Int64Lit { .. }
            | ExprView::FloatLit { .. }
            | ExprView::BoolLit(_)
            | ExprView::StrLit(_)
            | ExprView::ByteStrLit(_)
            | ExprView::SizeOf(_)
            | ExprView::AlignOf(_)
            | ExprView::InlineAsm(_)
            | ExprView::Tombstone => {}
        }
    }
}

/// Computes across-`.await` live intervals `[def_stage, last_use_stage]` and assigns
/// greedy non-overlapping `slot_group` indices to minimize state-machine struct size.
pub(in crate::syntax::ty) fn analyze_async_liveness(
    table: &AstTable,
    stmts: &[(StmtView, Span)],
    params: &[(SymbolId, TypeId)],
    extra_entries: &[SymbolId],
    local_var_types: &HashMap<SymbolId, TypeId>,
    resolve_expr_ty: &dyn Fn(ExprId) -> Option<TypeId>,
    resolve_size_align: &dyn Fn(TypeId) -> (u32, u32),
    needs_drop: &dyn Fn(TypeId) -> bool,
) -> AsyncLivenessPlan {
    let param_set: HashSet<SymbolId> = params.iter().map(|&(s, _)| s).collect();
    let mut entry_last_uses = HashMap::new();
    for &(s, _) in params {
        entry_last_uses.insert(s, 0);
    }
    for &s in extra_entries {
        entry_last_uses.insert(s, 0);
    }
    let mut walker = LivenessWalker {
        table,
        local_var_types,
        resolve_expr_ty,
        param_set,
        decls: Vec::new(),
        active_decl: HashMap::new(),
        entry_last_uses,
        entry_use_trace: Vec::new(),
        cur_stage: 0,
    };
    let mut used = HashSet::new();
    walker.walk_stmt_list(stmts, &mut used);
    let entry_last_uses = walker.entry_last_uses;

    // Exclude variables whose entire lifetime [def_stage, last_use_stage] fits inside a single stage.
    let mut candidates: Vec<(usize, DeclRecord, u32, u32, bool)> = walker
        .decls
        .into_iter()
        .enumerate()
        .filter(|(_, d)| d.last_use_stage > d.def_stage)
        .map(|(order, d)| {
            let (sz, al) = resolve_size_align(d.ty);
            let drop_needed = needs_drop(d.ty);
            (order, d, sz.max(1), al.max(1), drop_needed)
        })
        .collect();

    candidates.sort_by(|a, b| {
        a.1.def_stage
            .cmp(&b.1.def_stage)
            .then_with(|| a.1.last_use_stage.cmp(&b.1.last_use_stage))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut slot_groups: Vec<AsyncSlotGroup> = Vec::new();
    let mut assigned: Vec<(usize, AsyncLiveVar)> = Vec::with_capacity(candidates.len());

    for (orig_order, decl, sz, al, drop_needed) in candidates {
        let best_group = if !drop_needed {
            slot_groups
                .iter()
                .enumerate()
                .filter(|(_, g)| g.allow_alias && g.max_end_stage < decl.def_stage)
                .min_by_key(|(_, g)| {
                    (
                        g.size_bytes.abs_diff(sz),
                        g.max_end_stage,
                        g.group_idx,
                    )
                })
                .map(|(gi, _)| gi)
        } else {
            None
        };

        let group_idx = if let Some(gi) = best_group {
            let g = &mut slot_groups[gi];
            if decl.last_use_stage > g.max_end_stage {
                g.max_end_stage = decl.last_use_stage;
            }
            if sz > g.size_bytes {
                g.size_bytes = sz;
                g.rep_ty = decl.ty;
            }
            if al > g.align_bytes {
                g.align_bytes = al;
            }
            g.group_idx
        } else {
            let gidx = slot_groups.len() as u32;
            slot_groups.push(AsyncSlotGroup {
                group_idx: gidx,
                rep_ty: decl.ty,
                size_bytes: sz,
                align_bytes: al,
                max_end_stage: decl.last_use_stage,
                allow_alias: !drop_needed,
            });
            gidx
        };

        assigned.push((
            orig_order,
            AsyncLiveVar {
                name: decl.name,
                ty: decl.ty,
                def_stage: decl.def_stage,
                last_use_stage: decl.last_use_stage,
                slot_group: group_idx,
                span: decl.span,
            },
        ));
    }

    assigned.sort_by_key(|(ord, _)| *ord);
    let live_vars = assigned.into_iter().map(|(_, v)| v).collect();

    AsyncLivenessPlan {
        live_vars,
        slot_groups,
        entry_last_uses,
    }
}
