//! Scoped RAII drop tracking (DropScopeTracker), branch drop reconciliation,
//! and primitive heap/HashMap cleanup emission for MIR lowering.

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashSet;
use super::sret_scan::fn_effective_return_ty;
use super::ir::{MirInst, MirVecOp};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DropResource {
    PageBuffer {
        base_slot: u16,
        elem_bytes: u16,
    },
    VecWithDrop {
        base_slot: u16,
        elem_ty: TypeId,
        elem_stride: u16,
    },
    HashMap {
        base_slot: u16,
        key_is_string: bool,
        key_owned_free: bool,
        val_ty: TypeId,
        val_stride: u16,
        bucket_stride: u16,
    },
    UserDrop {
        base_slot: u16,
        drop_fn_sym: SymbolId,
        struct_idx: usize,
    },
    StructFields {
        base_slot: u16,
        struct_idx: usize,
    },
    OptionPayload {
        tag_slot: u16,
        payload_ty: TypeId,
    },
    EnumVariants {
        tag_slot: u16,
        enum_idx: usize,
    },
    ArrayElems {
        base_slot: u16,
        len: u16,
        elem_ty: TypeId,
        elem_stride: u16,
    },
}

impl DropResource {
    #[inline]
    pub(super) fn base_slot(&self) -> u16 {
        match *self {
            DropResource::PageBuffer { base_slot, .. }
            | DropResource::VecWithDrop { base_slot, .. }
            | DropResource::HashMap { base_slot, .. }
            | DropResource::UserDrop { base_slot, .. }
            | DropResource::StructFields { base_slot, .. }
            | DropResource::OptionPayload { tag_slot: base_slot, .. }
            | DropResource::EnumVariants { tag_slot: base_slot, .. }
            | DropResource::ArrayElems { base_slot, .. } => base_slot,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DropEntry {
    pub(super) sym: SymbolId,
    pub(super) resource: DropResource,
    pub(super) slot_span: u16,
    pub(super) flag_slot: Option<u16>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct DropScopeTracker {
    pub(super) frames: Vec<Vec<DropEntry>>,
}

impl DropScopeTracker {
    pub(super) fn push_frame(&mut self) {
        self.frames.push(Vec::new());
    }

    pub(super) fn depth(&self) -> usize {
        self.frames.len()
    }

    pub(super) fn register(
        &mut self,
        sym: SymbolId,
        resource: DropResource,
        slot_span: u16,
        flag_slot: Option<u16>,
    ) {
        if self.frames.is_empty() {
            self.frames.push(Vec::new());
        }
        let depth = self.frames.len() - 1;
        self.register_at_depth(depth, sym, resource, slot_span, flag_slot);
    }

    pub(super) fn register_at_depth(
        &mut self,
        frame_depth: usize,
        sym: SymbolId,
        resource: DropResource,
        slot_span: u16,
        flag_slot: Option<u16>,
    ) {
        if self.frames.is_empty() {
            self.frames.push(Vec::new());
        }
        let target_idx = frame_depth.min(self.frames.len() - 1);
        let bslot = resource.base_slot();
        if let Some(frame) = self.frames.get_mut(target_idx) {
            frame.retain(|e| !(e.sym == sym && e.resource.base_slot() == bslot));
            frame.push(DropEntry {
                sym,
                resource,
                slot_span: slot_span.max(1),
                flag_slot,
            });
        }
    }

    pub(super) fn find_enclosing_entry(&self, sym: SymbolId, slot: u16) -> Option<DropEntry> {
        for frame in self.frames.iter().rev() {
            if let Some(entry) = frame.iter().rev().find(|e| {
                let b = e.resource.base_slot();
                let end = b.saturating_add(e.slot_span);
                e.sym == sym && slot >= b && slot < end
            }) {
                return Some(*entry);
            }
        }
        None
    }

    pub(super) fn find_entries_in_range(
        &self,
        sym: SymbolId,
        range_start: u16,
        range_end: u16,
    ) -> Vec<DropEntry> {
        for frame in self.frames.iter().rev() {
            let matches: Vec<DropEntry> = frame
                .iter()
                .rev()
                .filter(|e| {
                    let b = e.resource.base_slot();
                    let end = b.saturating_add(e.slot_span);
                    e.sym == sym && b >= range_start && end <= range_end
                })
                .copied()
                .collect();
            if !matches.is_empty() {
                return matches;
            }
        }
        Vec::new()
    }

    pub(super) fn remove_entries_in_range(
        &mut self,
        sym: SymbolId,
        range_start: u16,
        range_end: u16,
    ) {
        for frame in self.frames.iter_mut().rev() {
            if frame.iter().any(|e| {
                let b = e.resource.base_slot();
                let end = b.saturating_add(e.slot_span);
                e.sym == sym && b >= range_start && end <= range_end
            }) {
                frame.retain(|e| {
                    let b = e.resource.base_slot();
                    let end = b.saturating_add(e.slot_span);
                    !(e.sym == sym && b >= range_start && end <= range_end)
                });
                return;
            }
        }
    }

    pub(super) fn move_out_slot_range(
        &mut self,
        sym: SymbolId,
        range_start: u16,
        range_end: u16,
    ) -> Vec<DropEntry> {
        for frame in self.frames.iter_mut().rev() {
            if frame.iter().any(|e| {
                let b = e.resource.base_slot();
                let end = b.saturating_add(e.slot_span);
                e.sym == sym && b >= range_start && end <= range_end
            }) {
                let mut removed = Vec::new();
                let mut kept = Vec::with_capacity(frame.len());
                for entry in frame.drain(..) {
                    let b = entry.resource.base_slot();
                    let end = b.saturating_add(entry.slot_span);
                    if entry.sym == sym && b >= range_start && end <= range_end {
                        removed.push(entry);
                    } else {
                        kept.push(entry);
                    }
                }
                *frame = kept;
                return removed;
            }
        }
        Vec::new()
    }

    pub(super) fn pop_frame_entries(&mut self) -> Vec<DropEntry> {
        self.frames
            .pop()
            .map(|frame| frame.into_iter().rev().collect())
            .unwrap_or_default()
    }

    pub(super) fn collect_from_depth(
        &self,
        from_depth: usize,
        exclude_sym: Option<SymbolId>,
    ) -> Vec<DropEntry> {
        if from_depth >= self.frames.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for frame in self.frames[from_depth..].iter().rev() {
            for entry in frame.iter().rev() {
                if exclude_sym != Some(entry.sym) {
                    out.push(*entry);
                }
            }
        }
        out
    }

    fn frame_contains_entry(frame: &[DropEntry], sym: SymbolId, base_slot: u16) -> bool {
        frame
            .iter()
            .any(|e| e.sym == sym && e.resource.base_slot() == base_slot)
    }

    pub(super) fn reconcile_branch(
        before: Self,
        after_then: Self,
        after_else: Self,
    ) -> Self {
        Self::reconcile_multi_branch(before, &[after_then, after_else])
    }

    pub(super) fn reconcile_multi_branch(before: Self, branches: &[Self]) -> Self {
        let mut merged_frames = Vec::with_capacity(before.frames.len());
        for (depth, bframe) in before.frames.into_iter().enumerate() {
            let mut merged = Vec::with_capacity(bframe.len());
            for entry in bframe {
                let bslot = entry.resource.base_slot();
                let alive_in_any = branches.iter().any(|br| {
                    br.frames
                        .get(depth)
                        .map(|f| Self::frame_contains_entry(f, entry.sym, bslot))
                        .unwrap_or(false)
                });
                if alive_in_any {
                    merged.push(entry);
                }
            }
            for br in branches {
                if let Some(b_frame) = br.frames.get(depth) {
                    for &entry in b_frame {
                        let bslot = entry.resource.base_slot();
                        if !Self::frame_contains_entry(&merged, entry.sym, bslot) {
                            merged.push(entry);
                        }
                    }
                }
            }
            merged_frames.push(merged);
        }
        Self {
            frames: merged_frames,
        }
    }
}

pub(super) fn emit_set_drop_flag(
    insts: &mut Vec<MirInst>,
    next_reg: &mut u16,
    flag_slot: u16,
    val: i32,
) {
    let r = *next_reg;
    *next_reg = next_reg.saturating_add(1);
    insts.push(MirInst::LoadImm { dst: r, imm: val });
    insts.push(MirInst::StackStore {
        base_slot: flag_slot,
        index_reg: 0,
        has_index: false,
        src: r,
    });
}

pub(super) fn emit_primitive_drop_resource(
    insts: &mut Vec<MirInst>,
    resource: DropResource,
) {
    if let DropResource::PageBuffer {
        base_slot,
        elem_bytes,
    } = resource
    {
        insts.push(MirInst::VecOp(MirVecOp::Free {
            base_slot,
            elem_bytes: elem_bytes.max(1),
        }));
    }
}

fn ty_contains_mut_ref(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    let ty = crate::mir::agg_help::resolve_mir_type(table, ty);
    if depth >= 16 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(e) | TypeKind::Array(e, _) => ty_contains_mut_ref(table, e, depth + 1),
        TypeKind::Map(_, v) => ty_contains_mut_ref(table, v, depth + 1),
        TypeKind::Struct(sidx) => table.structs.get(sidx).is_some_and(|s| {
            s.fields.iter().enumerate().any(|(fi, f)| {
                table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable)
                    || ty_contains_mut_ref(table, f.ty, depth + 1)
            })
        }),
        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|e| {
            e.variants.iter().any(|v| {
                v.payload_types
                    .iter()
                    .any(|&p| ty_contains_mut_ref(table, p, depth + 1))
            })
        }),
        _ => false,
    }
}

fn scan_expr_for_reassigned(
    table: &AstTable,
    expr_id: ExprId,
    out: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 32 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        } => {
            out.insert(target);
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_for_reassigned(
                table,
                stmt_start as usize,
                stmt_len as usize,
                out,
                depth + 1,
            );
            scan_expr_for_reassigned(table, tail, out, depth + 1);
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_for_reassigned(table, cond, out, depth + 1);
            scan_expr_for_reassigned(table, then_expr, out, depth + 1);
            if has_else {
                scan_expr_for_reassigned(table, else_expr, out, depth + 1);
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_for_reassigned(table, scrutinee, out, depth + 1);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_for_reassigned(table, arm.body, out, depth + 1);
            }
        }
        ExprView::Call {
            list_start,
            arg_count,
            ..
        }
        | ExprView::StructInit {
            list_start,
            list_len: arg_count,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len: arg_count,
        } => {
            for &e in table.pod.expr_list(list_start, arg_count) {
                scan_expr_for_reassigned(table, e, out, depth + 1);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_for_reassigned(table, e, out, depth + 1);
            }
        }
        ExprView::UnsafeBlock(value)
        | ExprView::UnionInit { value, .. }
        | ExprView::RawAddrOf { target: value, .. }
        | ExprView::Cast { expr: value, .. }
        | ExprView::Transmute { expr: value, .. }
        | ExprView::Deref(value) => {
            scan_expr_for_reassigned(table, value, out, depth + 1);
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx) {
                for op in &spec.operands {
                    if matches!(
                        op.dir,
                        crate::core::cold_meta::AsmDir::Out
                            | crate::core::cold_meta::AsmDir::InOut
                            | crate::core::cold_meta::AsmDir::LateOut
                    ) {
                        if let Some(sym) = op.out_target {
                            out.insert(sym);
                        } else if let Some((ExprView::Var(sym), _)) =
                            table.pod.expr_node(op.expr)
                        {
                            out.insert(sym);
                        }
                    }
                    if op.expr != ExprId::NONE {
                        scan_expr_for_reassigned(table, op.expr, out, depth + 1);
                    }
                }
            }
        }
        _ => {}
    }
}

fn scan_stmts_for_reassigned(
    table: &AstTable,
    start: usize,
    len: usize,
    out: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if depth >= 32 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Assign { target, value } => {
                out.insert(target);
                scan_expr_for_reassigned(table, value, out, depth + 1);
            }
            StmtView::Let { init, .. }
            | StmtView::FieldAssign { value: init, .. }
            | StmtView::PathFieldAssign { value: init, .. }
            | StmtView::DerefAssign { value: init, .. }
            | StmtView::IndexAssign { value: init, .. }
            | StmtView::Print { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Expr(init) => {
                scan_expr_for_reassigned(table, init, out, depth + 1);
            }
            StmtView::RawDerefAssign { ptr_expr, value } => {
                scan_expr_for_reassigned(table, ptr_expr, out, depth + 1);
                scan_expr_for_reassigned(table, value, out, depth + 1);
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_reassigned(table, cond, out, depth + 1);
                scan_stmts_for_reassigned(
                    table,
                    then_start as usize,
                    then_len as usize,
                    out,
                    depth + 1,
                );
                if else_len > 0 {
                    scan_stmts_for_reassigned(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        out,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_reassigned(table, cond, out, depth + 1);
                scan_stmts_for_reassigned(
                    table,
                    body_start as usize,
                    body_len as usize,
                    out,
                    depth + 1,
                );
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue => {}
        }
    }
}

pub(super) fn collect_reassigned_vars(
    table: &AstTable,
    stmt_start: usize,
    stmt_len: usize,
) -> HashSet<SymbolId> {
    let mut out = HashSet::new();
    scan_stmts_for_reassigned(table, stmt_start, stmt_len, &mut out, 0);
    out
}

fn scan_expr_mut_capture(
    table: &AstTable,
    expr_id: ExprId,
    in_value_ctx: bool,
    include_bare_var: bool,
    reassigned: &HashSet<SymbolId>,
    captured: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 32 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        }
        | ExprView::BorrowField {
            kind: BorrowKind::Mutable,
            base: target,
            ..
        } => {
            if in_value_ctx {
                captured.insert(target);
            }
        }
        ExprView::Var(sym) => {
            if in_value_ctx && include_bare_var {
                captured.insert(sym);
            }
        }
        ExprView::Deref(inner) => {
            scan_expr_mut_capture(
                table,
                inner,
                false,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::ArrayLit {
            list_start,
            list_len,
        }
        | ExprView::StructInit {
            list_start,
            list_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, list_len) {
                scan_expr_mut_capture(
                    table,
                    e,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &e in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_mut_capture(
                    table,
                    e,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_mut_capture(
                table,
                cond,
                false,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
            scan_expr_mut_capture(
                table,
                then_expr,
                true,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
            if has_else {
                scan_expr_mut_capture(
                    table,
                    else_expr,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_mut_capture(
                table,
                scrutinee,
                false,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_mut_capture(
                    table,
                    arm.body,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_mut_capture(
                table,
                stmt_start as usize,
                stmt_len as usize,
                include_bare_var,
                in_value_ctx,
                reassigned,
                captured,
                depth + 1,
            );
            scan_expr_mut_capture(
                table,
                tail,
                in_value_ctx,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::UnsafeBlock(inner) => {
            scan_expr_mut_capture(
                table,
                inner,
                in_value_ctx,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::RawAddrOf { target, .. } => {
            let mut cur = target;
            for _ in 0..16 {
                match table.pod.expr_node(cur).map(|(v, _)| v) {
                    Some(ExprView::Var(sym)) => {
                        captured.insert(sym);
                        break;
                    }
                    Some(ExprView::FieldAccess { base, .. } | ExprView::Deref(base)) => {
                        cur = base;
                    }
                    _ => break,
                }
            }
            scan_expr_mut_capture(
                table,
                target,
                false,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::Cast { expr, ty } | ExprView::Transmute { expr, target_ty: ty } => {
            if ty.is_raw_ptr() {
                if let Some((
                    ExprView::Borrow { target, .. } | ExprView::BorrowField { base: target, .. },
                    _,
                )) = table.pod.expr_node(expr)
                {
                    captured.insert(target);
                }
            }
            scan_expr_mut_capture(
                table,
                expr,
                in_value_ctx,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::UnionInit { value, .. } => {
            scan_expr_mut_capture(
                table,
                value,
                true,
                include_bare_var,
                reassigned,
                captured,
                depth + 1,
            );
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            let args = table.pod.expr_list(list_start, arg_count);
            if cname == "Vec::push" && args.len() >= 2 {
                scan_expr_mut_capture(
                    table,
                    args[1],
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            } else if cname == "HashMap::insert" && args.len() >= 3 {
                scan_expr_mut_capture(
                    table,
                    args[2],
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            } else {
                let mut_ctx_base = matches!(cname, "__elem_borrow") && in_value_ctx;
                let callee_fn_opt = if !include_bare_var {
                    table
                        .functions
                        .iter()
                        .find(|f| table.symbols.resolve(f.name) == cname)
                } else {
                    None
                };
                let callee_ret_mut = callee_fn_opt.is_some_and(|f| {
                    ty_contains_mut_ref(table, fn_effective_return_ty(table, f), 0)
                });
                let callee_esc = if let Some(cf) = callee_fn_opt {
                    if !callee_ret_mut {
                        Some(collect_escaping_mut_params(table, cf))
                    } else {
                        None
                    }
                } else {
                    None
                };
                for (ai, &a) in args.iter().enumerate() {
                    let arg_esc = callee_ret_mut
                        || callee_esc.as_ref().is_some_and(|esc| {
                            callee_fn_opt
                                .and_then(|cf| cf.params.get(ai))
                                .is_some_and(|(psym, _)| esc.contains(psym))
                        });
                    scan_expr_mut_capture(
                        table,
                        a,
                        mut_ctx_base || arg_esc,
                        include_bare_var,
                        reassigned,
                        captured,
                        depth + 1,
                    );
                }
            }
        }
        _ => {}
    }
}

fn scan_stmts_mut_capture(
    table: &AstTable,
    start: usize,
    len: usize,
    include_bare_var: bool,
    ret_has_mut: bool,
    reassigned: &HashSet<SymbolId>,
    captured: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if depth >= 32 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, init, .. } => {
                let is_branch_or_agg = reassigned.contains(&name)
                    || matches!(
                        table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::If { .. } | ExprView::Match { .. })
                    );
                scan_expr_mut_capture(
                    table,
                    init,
                    is_branch_or_agg,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::Assign { target, value } => {
                captured.insert(target);
                scan_expr_mut_capture(
                    table,
                    value,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::DerefAssign { target, value } => {
                captured.insert(target);
                scan_expr_mut_capture(
                    table,
                    value,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::FieldAssign { value, .. }
            | StmtView::PathFieldAssign { value, .. }
            | StmtView::IndexAssign { value, .. } => {
                scan_expr_mut_capture(
                    table,
                    value,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::RawDerefAssign { ptr_expr, value } => {
                scan_expr_mut_capture(
                    table,
                    ptr_expr,
                    false,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
                scan_expr_mut_capture(
                    table,
                    value,
                    true,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::Return(value) => {
                scan_expr_mut_capture(
                    table,
                    value,
                    ret_has_mut,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::Expr(e) | StmtView::Print { value: e, .. } => {
                scan_expr_mut_capture(
                    table,
                    e,
                    false,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_mut_capture(
                    table,
                    cond,
                    false,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
                scan_stmts_mut_capture(
                    table,
                    then_start as usize,
                    then_len as usize,
                    include_bare_var,
                    ret_has_mut,
                    reassigned,
                    captured,
                    depth + 1,
                );
                if else_len > 0 {
                    scan_stmts_mut_capture(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        include_bare_var,
                        ret_has_mut,
                        reassigned,
                        captured,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_mut_capture(
                    table,
                    cond,
                    false,
                    include_bare_var,
                    reassigned,
                    captured,
                    depth + 1,
                );
                scan_stmts_mut_capture(
                    table,
                    body_start as usize,
                    body_len as usize,
                    include_bare_var,
                    ret_has_mut,
                    reassigned,
                    captured,
                    depth + 1,
                );
            }
            _ => {}
        }
    }
}

fn collect_local_mut_aliases(
    table: &AstTable,
    start: usize,
    len: usize,
    aliases: &mut Vec<(SymbolId, SymbolId)>,
    depth: usize,
) {
    if depth >= 32 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, init, .. } => {
                if let Some((
                    ExprView::Borrow {
                        kind: BorrowKind::Mutable,
                        target,
                    },
                    _,
                )) = table.pod.expr_node(init)
                {
                    aliases.push((name, target));
                }
            }
            StmtView::IfStmt {
                then_start,
                then_len,
                else_len,
                ..
            } => {
                collect_local_mut_aliases(
                    table,
                    then_start as usize,
                    then_len as usize,
                    aliases,
                    depth + 1,
                );
                if else_len > 0 {
                    collect_local_mut_aliases(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        aliases,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                body_start,
                body_len,
                ..
            } => {
                collect_local_mut_aliases(
                    table,
                    body_start as usize,
                    body_len as usize,
                    aliases,
                    depth + 1,
                );
            }
            _ => {}
        }
    }
}

pub(super) fn collect_addr_taken_scalar_vars(
    table: &AstTable,
    stmt_start: usize,
    stmt_len: usize,
) -> HashSet<SymbolId> {
    let reassigned = collect_reassigned_vars(table, stmt_start, stmt_len);
    let mut out = HashSet::new();
    scan_stmts_mut_capture(
        table,
        stmt_start,
        stmt_len,
        false,
        true,
        &reassigned,
        &mut out,
        0,
    );
    let mut with_bare = HashSet::new();
    scan_stmts_mut_capture(
        table,
        stmt_start,
        stmt_len,
        true,
        true,
        &reassigned,
        &mut with_bare,
        0,
    );
    let mut aliases = Vec::new();
    collect_local_mut_aliases(table, stmt_start, stmt_len, &mut aliases, 0);
    let mut changed = true;
    while changed {
        changed = false;
        for &(alias, target) in &aliases {
            if (with_bare.contains(&alias) || out.contains(&alias)) && out.insert(target) {
                changed = true;
            }
        }
    }
    out
}

pub(super) fn collect_escaping_mut_params(
    table: &AstTable,
    func: &FunctionDef,
) -> HashSet<SymbolId> {
    let eff_ret = fn_effective_return_ty(table, func);
    let ret_has_mut = ty_contains_mut_ref(table, eff_ret, 0);
    let reassigned = collect_reassigned_vars(table, func.stmt_start as usize, func.stmt_len as usize);
    let mut captured = HashSet::new();
    scan_stmts_mut_capture(
        table,
        func.stmt_start as usize,
        func.stmt_len as usize,
        true,
        ret_has_mut,
        &reassigned,
        &mut captured,
        0,
    );
    let mut out = HashSet::new();
    let fn_idx = table.functions.iter().position(|f| std::ptr::eq(f, func));
    for (i, &(psym, pty)) in func.params.iter().enumerate() {
        let pbor = fn_idx.and_then(|idx| table.param_borrow(idx, i));
        let is_mut = pbor == Some(BorrowKind::Mutable)
            || pty.borrow_kind() == Some(BorrowKind::Mutable)
            || (i == 0 && func.receiver_borrow == Some(BorrowKind::Mutable));
        if is_mut && (ret_has_mut || captured.contains(&psym)) {
            out.insert(psym);
        }
    }
    out
}
