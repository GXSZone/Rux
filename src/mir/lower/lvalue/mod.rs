//! Place resolution, container-element borrow writeback, and indirect l-value lowering
//! methods for [super::super::super::fn_ctx::FnLowerer].

mod a3_atomic;
mod assign;
mod raw_ptr;
mod static_var;

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    resolve_mir_type, resolve_nested_agg_slot, resolve_struct_field_layout, strip_mut_ref_target,
};
use crate::mir::sret_scan::fn_effective_return_ty;
use crate::mir::fn_ctx::{ElemBorrowHop, ElemBorrowOrigin, FnLowerer, PtrOrigin};
use crate::mir::ir::{MirInst, MirPtrOp, MirVecOp};

#[derive(Debug, Clone, Copy)]
enum PlaceLoc {
    StackSlot(u16, TypeId),
    IndirectPtr(u16, TypeId),
}

impl<'a> FnLowerer<'a> {
    pub(super) fn resolve_elem_borrow_path(
        &mut self,
        expr_id: ExprId,
    ) -> Option<ElemBorrowOrigin> {
        let expr_id = self.unwrap_pin_expr(expr_id);
        let orig = self.resolve_elem_borrow_inner(expr_id)?;
        if orig.hops.is_empty() {
            None
        } else {
            Some(orig)
        }
    }

    fn resolve_elem_borrow_inner(&mut self, expr_id: ExprId) -> Option<ElemBorrowOrigin> {
        let expr_id = self.unwrap_pin_expr(expr_id);
        let view = self.table.pod.expr_node(expr_id).map(|(v, _)| v)?;
        match view {
            ExprView::Var(sym) => {
                if let Some(orig) = self.elem_borrow_origins.get(&sym) {
                    return Some(orig.clone());
                }
                let &(bslot, bty) = self.agg_vars.get(&sym)?;
                Some(ElemBorrowOrigin {
                    hops: Vec::new(),
                    target_slot: bslot,
                    target_ty: bty,
                    is_mutable: false,
                    host_writeback: None,
                })
            }
            ExprView::Borrow { kind, target } => {
                let mut orig = if let Some(existing) = self.elem_borrow_origins.get(&target) {
                    existing.clone()
                } else {
                    let &(bslot, bty) = self.agg_vars.get(&target)?;
                    ElemBorrowOrigin {
                        hops: Vec::new(),
                        target_slot: bslot,
                        target_ty: bty,
                        is_mutable: false,
                        host_writeback: None,
                    }
                };
                orig.is_mutable = kind == BorrowKind::Mutable;
                Some(orig)
            }
            ExprView::BorrowField { kind, base, field } => {
                let mut orig = if let Some(existing) = self.elem_borrow_origins.get(&base) {
                    existing.clone()
                } else {
                    let &(bslot, bty) = self.agg_vars.get(&base)?;
                    ElemBorrowOrigin {
                        hops: Vec::new(),
                        target_slot: bslot,
                        target_ty: bty,
                        is_mutable: false,
                        host_writeback: None,
                    }
                };
                self.project_elem_borrow_field(&mut orig, field);
                orig.is_mutable = kind == BorrowKind::Mutable;
                Some(orig)
            }
            ExprView::Deref(inner) => self.resolve_elem_borrow_inner(inner),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let mut_flag = exprs
                    .first()
                    .map(|&e| self.expr_is_mut_elem_loan(e))
                    .unwrap_or(false);
                let last_arg = *exprs.last()?;
                let mut orig = self.resolve_elem_borrow_inner(last_arg)?;
                if mut_flag {
                    orig.is_mutable = true;
                }
                Some(orig)
            }
            ExprView::FieldAccess { base, field } => {
                let mut orig = self.resolve_elem_borrow_inner(base)?;
                self.project_elem_borrow_field(&mut orig, field);
                Some(orig)
            }
            ExprView::ArrayIndex { base, index } => {
                let orig = if let Some(existing) = self.elem_borrow_origins.get(&base) {
                    existing.clone()
                } else {
                    let &(bslot, bty) = self.agg_vars.get(&base)?;
                    ElemBorrowOrigin {
                        hops: Vec::new(),
                        target_slot: bslot,
                        target_ty: bty,
                        is_mutable: false,
                        host_writeback: None,
                    }
                };
                self.push_elem_borrow_hop(orig, index)
            }
            ExprView::SliceIndex { base, index } => {
                let orig = self.resolve_elem_borrow_inner(base)?;
                self.push_elem_borrow_hop(orig, index)
            }
            _ => None,
        }
    }

    fn expr_is_mut_elem_loan(&self, mut expr_id: ExprId) -> bool {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
                Some(ExprView::Borrow { kind, target }) => {
                    return kind == BorrowKind::Mutable
                        || self
                            .elem_borrow_origins
                            .get(&target)
                            .map(|o| o.is_mutable)
                            .unwrap_or(false);
                }
                Some(ExprView::BorrowField { kind, base, .. }) => {
                    return kind == BorrowKind::Mutable
                        || self
                            .elem_borrow_origins
                            .get(&base)
                            .map(|o| o.is_mutable)
                            .unwrap_or(false);
                }
                Some(ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                }) if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                    let args = self.table.pod.expr_list(list_start, arg_count);
                    expr_id = args[0];
                }
                _ => return false,
            }
        }
        false
    }

    fn project_elem_borrow_field(&self, orig: &mut ElemBorrowOrigin, field: SymbolId) {
        let (fslot, fty) =
            resolve_struct_field_layout(self.table, self.all_modules, orig.target_ty, field);
        orig.target_slot = orig.target_slot.saturating_add(fslot);
        orig.target_ty = fty;
        if let Some(last_hop) = orig.hops.last_mut() {
            last_hop.field_offset = last_hop.field_offset.saturating_add(fslot);
        }
    }

    fn push_elem_borrow_hop(
        &mut self,
        mut orig: ElemBorrowOrigin,
        index: ExprId,
    ) -> Option<ElemBorrowOrigin> {
        let (elem_ty, is_stack_array) = match orig.target_ty.classify() {
            TypeKind::Vec(elem_ty) => (elem_ty, false),
            TypeKind::Array(elem_ty, _) => (elem_ty, true),
            _ => return None,
        };
        let raw_index_reg = (self.eval_expr_cb)(self, index);
        let snap_idx = self.alloc_reg();
        self.insts.push(MirInst::MoveReg {
            dst: snap_idx,
            src: raw_index_reg,
        });
        let elem_stride = self.vec_elem_stride(elem_ty);
        let elem_shadow_slot = self.alloc_agg(elem_stride);
        if is_stack_array {
            self.load_stack_array_elem(orig.target_slot, snap_idx, elem_stride, elem_shadow_slot);
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: elem_shadow_slot,
                base_slot: orig.target_slot,
                index_reg: snap_idx,
                stride_slots: elem_stride,
            }));
        }
        orig.hops.push(ElemBorrowHop {
            vec_base_slot: orig.target_slot,
            index_reg: snap_idx,
            elem_stride,
            elem_shadow_slot,
            field_offset: 0,
            is_stack_array,
        });
        orig.target_slot = elem_shadow_slot;
        orig.target_ty = elem_ty;
        Some(orig)
    }

    pub(super) fn emit_elem_borrow_writeback(&mut self, orig: &ElemBorrowOrigin) {
        for hop in orig.hops.iter().rev() {
            if hop.is_stack_array {
                self.store_stack_array_elem(
                    hop.vec_base_slot,
                    hop.index_reg,
                    hop.elem_stride,
                    hop.elem_shadow_slot,
                );
            } else {
                self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                    base_slot: hop.vec_base_slot,
                    index_reg: hop.index_reg,
                    src_slot: hop.elem_shadow_slot,
                    stride_slots: hop.elem_stride,
                }));
            }
        }
    }

    pub(super) fn emit_elem_borrow_writeback_for_sym(&mut self, sym: SymbolId) {
        if let Some(orig) = self.elem_borrow_origins.get(&sym).cloned() {
            self.emit_elem_borrow_writeback(&orig);
        }
    }

    fn place_ty_only(&self, expr_id: ExprId, depth: usize) -> Option<(TypeId, bool)> {
        if expr_id == ExprId::NONE || depth >= 16 {
            return None;
        }
        let expr_id = self.unwrap_pin_expr(expr_id);
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) => {
                if let Some(&(_, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    return Some((bare_ty, true));
                }
                if let Some(&(_, sty)) = self.agg_vars.get(&sym) {
                    return Some((sty, false));
                }
                if self.scalar_addr_slots.contains_key(&sym) {
                    return Some((TypeId::I32, false));
                }
                if let Some(info) = self.resolve_local_static_info(sym) {
                    return Some((info.ty, true));
                }
                None
            }
            ExprView::Borrow { target: sym, kind } => {
                if let Some(&(_, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    return Some((TypeId::ref_of_elem(bare_ty, BorrowKind::Mutable), false));
                }
                if let Some(&(_, sty)) = self.agg_vars.get(&sym) {
                    return Some((sty, false));
                }
                if self.scalar_addr_slots.contains_key(&sym) {
                    return Some((TypeId::I32, false));
                }
                if let Some(info) = self.resolve_local_static_info(sym) {
                    return Some((TypeId::ref_of_elem(info.ty, kind), true));
                }
                None
            }
            ExprView::BorrowField { base, field, .. } => {
                let (bty, touches) = if let Some(&(_, bare_ty)) = self.mut_ptr_vars.get(&base) {
                    (bare_ty, true)
                } else if let Some(&(_, sty)) = self.agg_vars.get(&base) {
                    (sty, false)
                } else {
                    return None;
                };
                let (_, fty) = resolve_struct_field_layout(self.table, self.all_modules, bty, field);
                let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(bty, field, fty);
                let target_ty = if is_mut_f {
                    TypeId::ref_of_elem(pointee_ty, BorrowKind::Mutable)
                } else {
                    fty
                };
                Some((target_ty, touches))
            }
            ExprView::Deref(inner) => {
                let (ty, touches) = self.place_ty_only(inner, depth + 1)?;
                let clean = resolve_mir_type(self.table, ty);
                if let Some((pointee, _)) = clean.strip_one_raw_ptr() {
                    return Some((pointee, true));
                }
                let inner_is_deref = matches!(
                    self.table.pod.expr_node(inner).map(|(v, _)| v),
                    Some(ExprView::Deref(_))
                );
                if inner_is_deref && ty.is_explicit_ref() {
                    Some((strip_mut_ref_target(ty), touches))
                } else {
                    Some((ty, touches))
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                let last_arg = *self.table.pod.expr_list(list_start, arg_count).last()?;
                self.place_ty_only(last_arg, depth + 1)
            }
            ExprView::FieldAccess { base, field } => {
                let (bty, touches) = self.place_ty_only(base, depth + 1)?;
                let (_, fty) = resolve_struct_field_layout(self.table, self.all_modules, bty, field);
                let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(bty, field, fty);
                Some((pointee_ty, touches || is_mut_f))
            }
            ExprView::ArrayIndex { base, .. } => {
                let (bty, touches) = if let Some(&(_, bare_ty)) = self.mut_ptr_vars.get(&base) {
                    (bare_ty, true)
                } else if let Some(&(_, sty)) = self.agg_vars.get(&base) {
                    (sty, false)
                } else {
                    return None;
                };
                let elem_ty = match bty.classify() {
                    TypeKind::Array(e, _) | TypeKind::Vec(e) => e,
                    TypeKind::ArrayI32(_) => TypeId::I32,
                    _ => return None,
                };
                let is_mut_e = elem_ty.borrow_kind() == Some(BorrowKind::Mutable);
                Some((
                    if is_mut_e { strip_mut_ref_target(elem_ty) } else { elem_ty },
                    touches || is_mut_e,
                ))
            }
            ExprView::SliceIndex { base, .. } => {
                let (bty, touches) = self.place_ty_only(base, depth + 1)?;
                let elem_ty = match bty.classify() {
                    TypeKind::Array(e, _) | TypeKind::Vec(e) => e,
                    TypeKind::ArrayI32(_) => TypeId::I32,
                    _ => return None,
                };
                let is_mut_e = elem_ty.borrow_kind() == Some(BorrowKind::Mutable);
                Some((
                    if is_mut_e { strip_mut_ref_target(elem_ty) } else { elem_ty },
                    touches || is_mut_e,
                ))
            }
            _ => None,
        }
    }

    fn field_mut_borrow_pointee(
        &self,
        struct_ty: TypeId,
        field: SymbolId,
        fty: TypeId,
    ) -> (bool, TypeId) {
        if fty.is_dyn_fat_ptr() {
            return (false, fty);
        }
        if let TypeKind::Struct(sidx) = struct_ty.classify() {
            if let Some(sdef) = self.table.structs.get(sidx) {
                if let Some(fi) = sdef.fields.iter().position(|f| f.name == field) {
                    if self.table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable) {
                        return (true, fty);
                    }
                }
            }
        }
        if fty.borrow_kind() == Some(BorrowKind::Mutable) {
            (true, strip_mut_ref_target(fty))
        } else {
            (false, fty)
        }
    }

    pub(super) fn field_is_mut_borrow(&self, struct_ty: TypeId, field: SymbolId, fty: TypeId) -> bool {
        self.field_mut_borrow_pointee(struct_ty, field, fty).0
    }

    pub(super) fn expr_touches_mut_ptr(&self, expr_id: ExprId) -> bool {
        self.place_ty_only(expr_id, 0).is_some_and(|(_, touches)| touches)
    }

    pub(super) fn expr_yields_mut_ptr(&self, expr_id: ExprId, depth: usize) -> Option<TypeId> {
        if expr_id == ExprId::NONE || depth >= 16 {
            return None;
        }
        let expr_id = self.unwrap_pin_expr(expr_id);
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self
                .expr_yields_mut_ptr(then_expr, depth + 1)
                .or_else(|| if has_else { self.expr_yields_mut_ptr(else_expr, depth + 1) } else { None }),
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                for arm in arms {
                    if let Some(t) = self.expr_yields_mut_ptr(arm.body, depth + 1) {
                        return Some(t);
                    }
                }
                None
            }
            ExprView::Block { tail, .. } | ExprView::UnsafeBlock(tail) => {
                self.expr_yields_mut_ptr(tail, depth + 1)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    let args = self.table.pod.expr_list(list_start, arg_count);
                    let last = *args.last()?;
                    if let Some(t) = self.expr_yields_mut_ptr(last, depth + 1) {
                        return Some(t);
                    }
                    if self.expr_is_mut_elem_loan(args[0]) {
                        if let Some((ty, true)) = self.place_ty_only(last, 0) {
                            return Some(ty);
                        }
                    }
                    return None;
                }
                if Self::is_pin_passthrough_callee(cname) && arg_count >= 1 {
                    let first = self.table.pod.expr_list(list_start, arg_count)[0];
                    return self.expr_yields_mut_ptr(first, depth + 1);
                }
                if let Some((ctable, _, f)) = self.resolve_ast_callee(callee) {
                    let eff_ret = fn_effective_return_ty(ctable, f);
                    let mapped = self
                        .map_callee_agg_type(ctable, eff_ret)
                        .map(|(t, _)| t)
                        .unwrap_or(eff_ret);
                    return (mapped.borrow_kind() == Some(BorrowKind::Mutable))
                        .then(|| strip_mut_ref_target(mapped));
                }
                None
            }
            ExprView::Borrow {
                kind: BorrowKind::Mutable,
                target,
            } => self
                .mut_ptr_vars
                .get(&target)
                .map(|&(_, bt)| TypeId::ref_of_elem(bt, BorrowKind::Mutable))
                .or_else(|| self.agg_vars.get(&target).map(|&(_, ty)| ty))
                .or_else(|| self.scalar_addr_slots.contains_key(&target).then_some(TypeId::I32)),
            ExprView::BorrowField {
                kind: BorrowKind::Mutable,
                base,
                field,
            } => {
                let bty = self
                    .mut_ptr_vars
                    .get(&base)
                    .map(|&(_, bt)| bt)
                    .or_else(|| self.agg_vars.get(&base).map(|&(_, ty)| ty))?;
                let (_, fty) = resolve_struct_field_layout(self.table, self.all_modules, bty, field);
                let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(bty, field, fty);
                Some(if is_mut_f {
                    TypeId::ref_of_elem(pointee_ty, BorrowKind::Mutable)
                } else {
                    fty
                })
            }
            ExprView::Var(sym) => self.mut_ptr_vars.get(&sym).map(|&(_, bt)| bt),
            ExprView::Deref(inner) => {
                let inner_target = self.expr_yields_mut_ptr(inner, depth + 1)?;
                (inner_target.borrow_kind() == Some(BorrowKind::Mutable))
                    .then(|| strip_mut_ref_target(inner_target))
            }
            ExprView::FieldAccess { base, field }
                if self
                    .place_ty_only(base, 0)
                    .is_some_and(|(bty, _)| self.is_pin_pointer_field_access(bty, field)) =>
            {
                self.expr_yields_mut_ptr(base, depth + 1)
            }
            ExprView::FieldAccess { .. }
            | ExprView::ArrayIndex { .. }
            | ExprView::SliceIndex { .. } => {
                let (ty, touches) = self.place_ty_only(expr_id, 0)?;
                if touches {
                    // Check if the leaf itself is a `&mut` slot.
                    let is_leaf_mut = match view {
                        ExprView::FieldAccess { base, field } => {
                            self.place_ty_only(base, 0).is_some_and(|(bty, _)| {
                                let (_, fty) = resolve_struct_field_layout(
                                    self.table,
                                    self.all_modules,
                                    bty,
                                    field,
                                );
                                self.field_is_mut_borrow(bty, field, fty)
                            })
                        }
                        ExprView::ArrayIndex { base, .. } => self
                            .mut_ptr_vars
                            .get(&base)
                            .map(|&(_, t)| t)
                            .or_else(|| self.agg_vars.get(&base).map(|&(_, t)| t))
                            .is_some_and(|bty| match bty.classify() {
                                TypeKind::Array(e, _) | TypeKind::Vec(e) => {
                                    e.borrow_kind() == Some(BorrowKind::Mutable)
                                }
                                _ => false,
                            }),
                        ExprView::SliceIndex { base, .. } => {
                            self.place_ty_only(base, 0).is_some_and(|(bty, _)| match bty.classify() {
                                TypeKind::Array(e, _) | TypeKind::Vec(e) => {
                                    e.borrow_kind() == Some(BorrowKind::Mutable)
                                }
                                _ => false,
                            })
                        }
                        _ => false,
                    };
                    is_leaf_mut.then_some(ty)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn resolve_place_loc(&mut self, expr_id: ExprId) -> Option<PlaceLoc> {
        let expr_id = self.unwrap_pin_expr(expr_id);
        let view = self.table.pod.expr_node(expr_id).map(|(v, _)| v)?;
        match view {
            ExprView::Var(sym) => {
                if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    return Some(PlaceLoc::IndirectPtr(pslot, bare_ty));
                }
                if let Some(&(bslot, bty)) = self.agg_vars.get(&sym) {
                    return Some(PlaceLoc::StackSlot(bslot, bty));
                }
                if let Some(&sslot) = self.scalar_addr_slots.get(&sym) {
                    return Some(PlaceLoc::StackSlot(sslot, TypeId::I32));
                }
                if let Some(PtrOrigin::AggSlot(slot)) = self.ptr_origins.get(&sym).copied() {
                    return Some(PlaceLoc::StackSlot(slot, TypeId::I32));
                }
                if let Some((pslot, bty)) = self.resolve_local_static_ptr_slot_and_ty(sym) {
                    return Some(PlaceLoc::IndirectPtr(pslot, bty));
                }
                None
            }
            ExprView::Borrow { target: sym, .. } => {
                if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    return Some(PlaceLoc::StackSlot(
                        pslot,
                        TypeId::ref_of_elem(bare_ty, BorrowKind::Mutable),
                    ));
                }
                if let Some(&(bslot, bty)) = self.agg_vars.get(&sym) {
                    return Some(PlaceLoc::StackSlot(bslot, bty));
                }
                if let Some(&sslot) = self.scalar_addr_slots.get(&sym) {
                    return Some(PlaceLoc::StackSlot(sslot, TypeId::I32));
                }
                if let Some(PtrOrigin::AggSlot(slot)) = self.ptr_origins.get(&sym).copied() {
                    return Some(PlaceLoc::StackSlot(slot, TypeId::I32));
                }
                if let Some((pslot, bty)) = self.resolve_local_static_ptr_slot_and_ty(sym) {
                    return Some(PlaceLoc::IndirectPtr(pslot, bty));
                }
                None
            }
            ExprView::BorrowField { base, field, .. } => {
                if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&base) {
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, bare_ty, field);
                    let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(bare_ty, field, fty);
                    let target_ty = if is_mut_f {
                        TypeId::ref_of_elem(pointee_ty, BorrowKind::Mutable)
                    } else {
                        fty
                    };
                    let field_p = if fslot == 0 {
                        pslot
                    } else {
                        let np = self.alloc_agg(2);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetPtr {
                            dst_ptr_slot: np,
                            src_ptr_slot: pslot,
                            word_offset: fslot,
                            index_reg: 0,
                            has_index: false,
                        }));
                        np
                    };
                    Some(PlaceLoc::IndirectPtr(field_p, target_ty))
                } else if let Some(&(bslot, bty)) = self.agg_vars.get(&base) {
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, bty, field);
                    let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(bty, field, fty);
                    let target_ty = if is_mut_f {
                        TypeId::ref_of_elem(pointee_ty, BorrowKind::Mutable)
                    } else {
                        fty
                    };
                    Some(PlaceLoc::StackSlot(bslot.saturating_add(fslot), target_ty))
                } else {
                    None
                }
            }
            ExprView::Deref(inner) => {
                let loc = self.resolve_place_loc(inner)?;
                let loc_ty = match loc {
                    PlaceLoc::StackSlot(_, t) | PlaceLoc::IndirectPtr(_, t) => t,
                };
                if let Some((pointee, _)) = resolve_mir_type(self.table, loc_ty).strip_one_raw_ptr() {
                    return match loc {
                        PlaceLoc::StackSlot(slot, _) => Some(PlaceLoc::IndirectPtr(slot, pointee)),
                        PlaceLoc::IndirectPtr(pslot, _) => {
                            let deref_p = self.alloc_agg(2);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: deref_p,
                                ptr_slot: pslot,
                                slot_count: 2,
                            }));
                            Some(PlaceLoc::IndirectPtr(deref_p, pointee))
                        }
                    };
                }
                let inner_is_deref = matches!(
                    self.table.pod.expr_node(inner).map(|(v, _)| v),
                    Some(ExprView::Deref(_))
                );
                if inner_is_deref {
                    if let PlaceLoc::IndirectPtr(pslot, ty) = loc {
                        if ty.is_explicit_ref() {
                            let deref_p = self.alloc_agg(2);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: deref_p,
                                ptr_slot: pslot,
                                slot_count: 2,
                            }));
                            return Some(PlaceLoc::IndirectPtr(
                                deref_p,
                                strip_mut_ref_target(ty),
                            ));
                        }
                    }
                }
                Some(loc)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                let last_arg = *self.table.pod.expr_list(list_start, arg_count).last()?;
                self.resolve_place_loc(last_arg)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if Self::is_pin_passthrough_callee(self.table.symbols.resolve(callee))
                && arg_count >= 1 =>
            {
                let first_arg = self.table.pod.expr_list(list_start, arg_count)[0];
                self.resolve_place_loc(first_arg)
            }
            ExprView::UnsafeBlock(inner) => self.resolve_place_loc(inner),
            ExprView::FieldAccess { base, field } => {
                let loc = self.resolve_place_loc(base)?;
                let bty = match loc {
                    PlaceLoc::StackSlot(_, t) | PlaceLoc::IndirectPtr(_, t) => t,
                };
                if self.is_pin_pointer_field_access(bty, field) {
                    return Some(loc);
                }
                self.advance_place_field(loc, field)
            }
            ExprView::ArrayIndex { base, index } => {
                let loc = if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&base) {
                    PlaceLoc::IndirectPtr(pslot, bare_ty)
                } else if let Some(&(bslot, bty)) = self.agg_vars.get(&base) {
                    PlaceLoc::StackSlot(bslot, bty)
                } else {
                    return None;
                };
                self.advance_place_index(loc, index)
            }
            ExprView::SliceIndex { base, index } => {
                let loc = self.resolve_place_loc(base)?;
                self.advance_place_index(loc, index)
            }
            _ => None,
        }
    }

    fn advance_place_field(&mut self, loc: PlaceLoc, field: SymbolId) -> Option<PlaceLoc> {
        let base_ty = match loc {
            PlaceLoc::StackSlot(_, t) | PlaceLoc::IndirectPtr(_, t) => t,
        };
        let (fslot, fty) =
            resolve_struct_field_layout(self.table, self.all_modules, base_ty, field);
        let (is_mut_f, pointee_ty) = self.field_mut_borrow_pointee(base_ty, field, fty);
        match loc {
            PlaceLoc::StackSlot(bslot, _) => {
                if is_mut_f {
                    Some(PlaceLoc::IndirectPtr(
                        bslot.saturating_add(fslot),
                        pointee_ty,
                    ))
                } else {
                    Some(PlaceLoc::StackSlot(bslot.saturating_add(fslot), fty))
                }
            }
            PlaceLoc::IndirectPtr(pslot, _) => {
                let field_p = if fslot == 0 {
                    pslot
                } else {
                    let np = self.alloc_agg(2);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetPtr {
                        dst_ptr_slot: np,
                        src_ptr_slot: pslot,
                        word_offset: fslot,
                        index_reg: 0,
                        has_index: false,
                    }));
                    np
                };
                if is_mut_f {
                    let deref_p = self.alloc_agg(2);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: deref_p,
                        ptr_slot: field_p,
                        slot_count: 2,
                    }));
                    Some(PlaceLoc::IndirectPtr(deref_p, pointee_ty))
                } else {
                    Some(PlaceLoc::IndirectPtr(field_p, fty))
                }
            }
        }
    }

    fn advance_place_index(&mut self, loc: PlaceLoc, index: ExprId) -> Option<PlaceLoc> {
        let base_ty = match loc {
            PlaceLoc::StackSlot(_, t) | PlaceLoc::IndirectPtr(_, t) => t,
        };
        let ir = (self.eval_expr_cb)(self, index);
        match base_ty.classify() {
            TypeKind::Array(..) | TypeKind::ArrayI32(_) => {
                let elem_ty = match base_ty.classify() {
                    TypeKind::Array(e, _) => e,
                    _ => TypeId::I32,
                };
                let stride = self.vec_elem_stride(elem_ty).max(1);
                let word_reg = if stride == 1 {
                    ir
                } else {
                    let sr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm {
                        dst: sr,
                        imm: stride as i32,
                    });
                    let wr = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Mul,
                        dst: wr,
                        lhs: ir,
                        rhs: sr,
                    });
                    wr
                };
                let elem_p = self.alloc_agg(2);
                match loc {
                    PlaceLoc::StackSlot(bslot, _) => {
                        self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                            ptr_slot: elem_p,
                            base_slot: bslot,
                            index_reg: word_reg,
                            has_index: true,
                        }));
                    }
                    PlaceLoc::IndirectPtr(pslot, _) => {
                        self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetPtr {
                            dst_ptr_slot: elem_p,
                            src_ptr_slot: pslot,
                            word_offset: 0,
                            index_reg: word_reg,
                            has_index: true,
                        }));
                    }
                }
                if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) && !elem_ty.is_dyn_fat_ptr() {
                    let deref_p = self.alloc_agg(2);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: deref_p,
                        ptr_slot: elem_p,
                        slot_count: 2,
                    }));
                    Some(PlaceLoc::IndirectPtr(deref_p, strip_mut_ref_target(elem_ty)))
                } else {
                    Some(PlaceLoc::IndirectPtr(elem_p, elem_ty))
                }
            }
            TypeKind::Vec(elem_ty) => {
                let stride = self.vec_elem_stride(elem_ty).max(1);
                let vec_slot = match loc {
                    PlaceLoc::StackSlot(bslot, _) => bslot,
                    PlaceLoc::IndirectPtr(pslot, _) => {
                        let tmp = self.alloc_agg(4);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: tmp,
                            ptr_slot: pslot,
                            slot_count: 4,
                        }));
                        tmp
                    }
                };
                let elem_p = self.alloc_agg(2);
                self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfVecElem {
                    ptr_slot: elem_p,
                    vec_slot,
                    index_reg: ir,
                    stride_slots: stride,
                }));
                if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) && !elem_ty.is_dyn_fat_ptr() {
                    let deref_p = self.alloc_agg(2);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: deref_p,
                        ptr_slot: elem_p,
                        slot_count: 2,
                    }));
                    Some(PlaceLoc::IndirectPtr(deref_p, strip_mut_ref_target(elem_ty)))
                } else {
                    Some(PlaceLoc::IndirectPtr(elem_p, elem_ty))
                }
            }
            _ => None,
        }
    }

    pub(in crate::mir) fn resolve_indirect_target(&mut self, expr_id: ExprId) -> Option<(u16, TypeId)> {
        let expr_id = self.unwrap_pin_expr(expr_id);
        if !self.expr_touches_mut_ptr(expr_id) {
            return None;
        }
        match self.resolve_place_loc(expr_id)? {
            PlaceLoc::IndirectPtr(pslot, bare_ty) => Some((pslot, bare_ty)),
            PlaceLoc::StackSlot(_, _) => None,
        }
    }

    fn mut_ptr_eval_dest_ty(&self, expr_id: ExprId) -> TypeId {
        self.infer_expr_agg_info(expr_id)
            .map(|(ty, _)| ty)
            .filter(|t| t.is_raw_ptr() && !t.is_dyn_fat_ptr())
            .unwrap_or_else(|| TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Mutable))
    }

    pub(in crate::mir::lower) fn emit_store_mut_ptr(&mut self, expr_id: ExprId, dst_ptr_slot: u16) {
        let expr_id = self.unwrap_pin_expr(expr_id);
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::UnsafeBlock(inner) => {
                self.emit_store_mut_ptr(inner, dst_ptr_slot);
            }
            ExprView::If { .. } | ExprView::Match { .. } | ExprView::Block { .. } => {
                if self.expr_yields_any_ref(expr_id, 0) {
                    let dest_ty = self.mut_ptr_eval_dest_ty(expr_id);
                    let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, dest_ty);
                } else {
                    self.emit_rvalue_temp_addr(expr_id, dst_ptr_slot);
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    let last = *self.table.pod.expr_list(list_start, arg_count).last().unwrap();
                    self.emit_store_mut_ptr(last, dst_ptr_slot);
                } else if self.expr_yields_any_ref(expr_id, 0) {
                    let dest_ty = self.mut_ptr_eval_dest_ty(expr_id);
                    let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, dest_ty);
                } else {
                    self.emit_rvalue_temp_addr(expr_id, dst_ptr_slot);
                }
            }
            ExprView::Deref(inner) => {
                if let Some(loc) = self.resolve_place_loc(expr_id) {
                    let inner_is_raw_ptr = self
                        .place_ty_only(inner, 0)
                        .is_some_and(|(t, _)| resolve_mir_type(self.table, t).is_raw_ptr());
                    match loc {
                        PlaceLoc::IndirectPtr(pslot, pointee_ty) => {
                            // `resolve_place_loc` already dereferences raw pointers and chained derefs.
                            // Only dereference once more when `pslot` still holds an un-dereferenced `&mut T`.
                            if !inner_is_raw_ptr && pointee_ty.is_explicit_ref() {
                                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                    dst_slot: dst_ptr_slot,
                                    ptr_slot: pslot,
                                    slot_count: 2,
                                }));
                            } else {
                                let _ = self.copy_agg_slots(pslot, dst_ptr_slot, 2);
                            }
                        }
                        PlaceLoc::StackSlot(bslot, _) => {
                            let _ = self.copy_agg_slots(bslot, dst_ptr_slot, 2);
                        }
                    }
                } else if self
                    .infer_expr_agg_info(inner)
                    .is_some_and(|(pty, _)| pty.is_raw_ptr() && !pty.is_dyn_fat_ptr())
                    || matches!(
                        self.table.pod.expr_node(inner).map(|(v, _)| v),
                        Some(ExprView::Call { callee, .. })
                            if self
                                .resolve_ast_callee(callee)
                                .is_some_and(|(_, _, f)| f.return_ty.is_raw_ptr())
                    )
                {
                    let _ = self.lower_raw_ptr_into_slot(inner, dst_ptr_slot);
                } else {
                    self.emit_store_mut_ptr(inner, dst_ptr_slot);
                }
            }
            ExprView::Transmute { expr: inner, target_ty }
                if self.resolve_mir_ty(target_ty).borrow_kind() == Some(BorrowKind::Mutable) =>
            {
                let _ = self.lower_raw_ptr_into_slot(inner, dst_ptr_slot);
            }
            _ => {
                if let Some(loc) = self.resolve_place_loc(expr_id) {
                    match loc {
                        PlaceLoc::IndirectPtr(pslot, _) => {
                            let _ = self.copy_agg_slots(pslot, dst_ptr_slot, 2);
                        }
                        PlaceLoc::StackSlot(bslot, _) => {
                            self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                                ptr_slot: dst_ptr_slot,
                                base_slot: bslot,
                                index_reg: 0,
                                has_index: false,
                            }));
                        }
                    }
                } else if !self.try_store_rvalue_temp_mut_ptr(expr_id, dst_ptr_slot) {
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: dst_ptr_slot,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                    self.insts.push(MirInst::StackStore {
                        base_slot: dst_ptr_slot + 1,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                }
            }
        }
    }

    pub(in crate::mir::lower) fn resolve_mut_agg_target(
        &mut self,
        expr_id: ExprId,
    ) -> Option<(u16, TypeId, Option<ElemBorrowOrigin>)> {
        if let Some((mut ptr_slot, mut bare_ty)) = self.resolve_indirect_target(expr_id) {
            for _ in 0..8 {
                if bare_ty.borrow_kind() != Some(BorrowKind::Mutable) {
                    break;
                }
                let deref_p = self.alloc_agg(2);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: deref_p,
                    ptr_slot,
                    slot_count: 2,
                }));
                ptr_slot = deref_p;
                bare_ty = strip_mut_ref_target(bare_ty);
            }
            let slots = self.agg_type_slots(bare_ty).max(1);
            let shadow = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: shadow,
                ptr_slot,
                slot_count: slots,
            }));
            let wb = ElemBorrowOrigin {
                hops: Vec::new(),
                target_slot: shadow,
                target_ty: bare_ty,
                is_mutable: true,
                host_writeback: Some((SymbolId::NONE, ptr_slot)),
            };
            return Some((shadow, bare_ty, Some(wb)));
        }
        if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
        {
            let writeback = self
                .root_var_sym_with_borrow(expr_id)
                .and_then(|sym| self.elem_borrow_origins.get(&sym).cloned());
            return Some((slot, ty, writeback));
        }
        if let Some(orig) = self.resolve_elem_borrow_path(expr_id) {
            return Some((orig.target_slot, orig.target_ty, Some(orig)));
        }
        None
    }

    pub(in crate::mir::lower) fn emit_indirect_or_elem_writeback(&mut self, orig: &ElemBorrowOrigin) {
        if let Some((sym, ptr_slot)) = orig.host_writeback {
            if sym == SymbolId::NONE {
                let slots = self.agg_type_slots(orig.target_ty).max(1);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot,
                    src_slot: orig.target_slot,
                    slot_count: slots,
                }));
                return;
            }
        }
        self.emit_elem_borrow_writeback(orig);
    }

    pub(in crate::mir::lower) fn emit_subword_array_load_from_ptr(
        &mut self,
        base_p: u16,
        index_reg: u16,
        width_bytes: u8,
        signed: bool,
    ) -> u16 {
        let elem_p = self.alloc_agg(2);
        self.emit_offset_bytes(elem_p, base_p, 0, index_reg, width_bytes as u32, true);
        let d = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: d,
            ptr_slot: elem_p,
            byte_offset: 0,
            width_bytes,
            signed,
        }));
        d
    }

}
