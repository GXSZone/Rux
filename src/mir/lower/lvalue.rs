//! L-value assignment and container-element borrow writeback MIR lowering methods
//! for [`super::fn_ctx::FnLowerer`].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    fn_effective_return_ty, resolve_agg_path_with_ancestors, resolve_nested_agg_slot,
    resolve_struct_field_layout,
};
use super::super::drop_lower::{emit_set_drop_flag, DropResource};
use super::super::fn_ctx::{ElemBorrowHop, ElemBorrowOrigin, FnLowerer, PtrOrigin};
use super::super::ir::{MirInst, MirPtrOp, MirVecOp};
use std::collections::HashSet;

#[inline]
pub(super) fn strip_mut_ref_target(ty: TypeId) -> TypeId {
    ty.strip_one_ref()
}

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
        let orig = self.resolve_elem_borrow_inner(expr_id)?;
        if orig.hops.is_empty() {
            None
        } else {
            Some(orig)
        }
    }

    fn resolve_elem_borrow_inner(&mut self, expr_id: ExprId) -> Option<ElemBorrowOrigin> {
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
                None
            }
            ExprView::Borrow { target: sym, .. } => {
                if let Some(&(_, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    return Some((TypeId::ref_of_elem(bare_ty, BorrowKind::Mutable), false));
                }
                if let Some(&(_, sty)) = self.agg_vars.get(&sym) {
                    return Some((sty, false));
                }
                if self.scalar_addr_slots.contains_key(&sym) {
                    return Some((TypeId::I32, false));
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
            ExprView::Block { tail, .. } => self.expr_yields_mut_ptr(tail, depth + 1),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 {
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
                self.resolve_ast_callee(callee).and_then(|(ctable, _, f)| {
                    let eff_ret = fn_effective_return_ty(ctable, f);
                    let mapped = self
                        .map_callee_agg_type(ctable, eff_ret)
                        .map(|(t, _)| t)
                        .unwrap_or(eff_ret);
                    (mapped.borrow_kind() == Some(BorrowKind::Mutable))
                        .then(|| strip_mut_ref_target(mapped))
                })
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
            ExprView::FieldAccess { base, field } => {
                let loc = self.resolve_place_loc(base)?;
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
                if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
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
                if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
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

    pub(super) fn resolve_indirect_target(&mut self, expr_id: ExprId) -> Option<(u16, TypeId)> {
        if !self.expr_touches_mut_ptr(expr_id) {
            return None;
        }
        match self.resolve_place_loc(expr_id)? {
            PlaceLoc::IndirectPtr(pslot, bare_ty) => Some((pslot, bare_ty)),
            PlaceLoc::StackSlot(_, _) => None,
        }
    }

    pub(super) fn emit_store_mut_ptr(&mut self, expr_id: ExprId, dst_ptr_slot: u16) {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::If { .. } | ExprView::Match { .. } | ExprView::Block { .. } => {
                let sent = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Mutable);
                let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, sent);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 {
                    let last = *self.table.pod.expr_list(list_start, arg_count).last().unwrap();
                    self.emit_store_mut_ptr(last, dst_ptr_slot);
                } else {
                    let sent = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Mutable);
                    let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, sent);
                }
            }
            ExprView::Deref(inner) => {
                if let Some(loc) = self.resolve_place_loc(expr_id) {
                    match loc {
                        PlaceLoc::IndirectPtr(pslot, _) => {
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: dst_ptr_slot,
                                ptr_slot: pslot,
                                slot_count: 2,
                            }));
                        }
                        PlaceLoc::StackSlot(bslot, _) => {
                            let _ = self.copy_agg_slots(bslot, dst_ptr_slot, 2);
                        }
                    }
                } else {
                    self.emit_store_mut_ptr(inner, dst_ptr_slot);
                }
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
                } else {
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

    pub(super) fn resolve_mut_agg_target(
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

    pub(super) fn emit_indirect_or_elem_writeback(&mut self, orig: &ElemBorrowOrigin) {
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

    pub(super) fn lower_assign_stmt(&mut self, target: SymbolId, value: ExprId) -> u16 {
        if let Some(&(ptr_slot, _bare_ty)) = self.mut_ptr_vars.get(&target) {
            self.emit_store_mut_ptr(value, ptr_slot);
            return 0;
        }
        if let Some(&sslot) = self.scalar_addr_slots.get(&target) {
            let vr = (self.eval_expr_cb)(self, value);
            self.insts.push(MirInst::StackStore {
                base_slot: sslot,
                index_reg: 0,
                has_index: false,
                src: vr,
            });
            return vr;
        }
        if let Some(&(bslot, sty)) = self.agg_vars.get(&target) {
            if self.static_only_slice_vars.contains(&target) {
                return self.lower_owned_agg_into_slots(value, bslot, sty);
            }
            let is_owned = !self.ref_agg_vars.contains(&target)
                && (self.drop_resource_for_var(target, bslot, sty).is_some()
                    || self.infer_init_enum_payload_ty(value).is_some());
            if is_owned {
                let val_view = self.table.pod.expr_node(value).map(|(v, _)| v);
                if matches!(val_view, Some(ExprView::Var(vs)) if vs == target) {
                    return 0;
                }
                let slots = self
                    .agg_var_slots
                    .get(&target)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(sty));
                let existing = self.drop_tracker.find_entries_in_range(
                    target,
                    bslot,
                    bslot.saturating_add(slots),
                );
                let tmp = self.alloc_agg(slots);
                let last = self.lower_owned_agg_into_slots(value, tmp, sty);
                for old_entry in &existing {
                    self.emit_drop_entry(*old_entry);
                }
                let _ = self.copy_agg_slots(tmp, bslot, slots);
                if self.drop_resource_for_ty(0, sty).is_none() {
                    if let Some(new_pty) = self.infer_init_enum_payload_ty(value) {
                        self.enum_payload_tys.insert(target, new_pty);
                    }
                } else {
                    self.enum_payload_tys.remove(&target);
                }
                let has_opt_entry = existing
                    .iter()
                    .any(|e| matches!(e.resource, DropResource::OptionPayload { .. }));
                let expected_entries = self.count_var_drop_entries(sty, 0);
                if !has_opt_entry
                    && !self.enum_payload_tys.contains_key(&target)
                    && existing.len() == expected_entries
                    && !existing.is_empty()
                {
                    for old_entry in existing {
                        if let Some(fslot) = old_entry.flag_slot {
                            emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 1);
                        }
                    }
                } else {
                    self.drop_tracker.remove_entries_in_range(
                        target,
                        bslot,
                        bslot.saturating_add(slots),
                    );
                    self.register_var_drops_with_flags(target, bslot, sty);
                }
                return last;
            }
            let last = self.lower_temp_agg_with_ownership(value, bslot, sty, false);
            if self.drop_resource_for_ty(bslot, sty).is_none() {
                if let Some(new_pty) = self.infer_init_enum_payload_ty(value) {
                    self.enum_payload_tys.insert(target, new_pty);
                } else {
                    self.enum_payload_tys.remove(&target);
                }
            } else {
                self.enum_payload_tys.remove(&target);
            }
            if self.elem_borrow_origins.contains_key(&target) {
                self.emit_elem_borrow_writeback_for_sym(target);
            }
            return last;
        }
        let vr = (self.eval_expr_cb)(self, value);
        let dr = self.get_or_alloc_var(target);
        if dr != vr {
            self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
        }
        dr
    }

    fn assign_resolved_field(
        &mut self,
        root_sym: SymbolId,
        field_start: u16,
        accum_rel_off: u16,
        fty: TypeId,
        is_mut_field: bool,
        has_ancestor_user_drop: bool,
        is_ref: bool,
        value: ExprId,
    ) -> u16 {
        if is_mut_field || fty.borrow_kind() == Some(BorrowKind::Mutable) {
            self.emit_store_mut_ptr(value, field_start);
            return 0;
        }
        if self.is_agg_ty(fty) {
            let fslots = self.agg_type_slots(fty);
            let tmp = self.alloc_agg(fslots);
            let last = self.lower_owned_agg_into_slots(value, tmp, fty);
            if is_ref {
                if let Some(old_res) = self.drop_resource_for_ty(field_start, fty) {
                    self.emit_drop_resource(old_res, 0);
                }
                let _ = self.copy_agg_slots(tmp, field_start, fslots);
            } else if has_ancestor_user_drop {
                let parent_entry = self.drop_tracker.find_enclosing_entry(root_sym, field_start);
                if let Some(old_res) = self.drop_resource_for_ty(field_start, fty) {
                    if let Some(pe) = parent_entry {
                        if let Some(f_flag) = pe.flag_slot {
                            let r = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: r,
                                base_slot: f_flag,
                                index_reg: 0,
                                has_index: false,
                            });
                            let skip_lbl = self.alloc_label();
                            self.insts.push(MirInst::JumpIfZero {
                                cond_reg: r,
                                target_label: skip_lbl,
                            });
                            self.emit_drop_resource(old_res, 0);
                            self.insts.push(MirInst::Label(skip_lbl));
                        } else {
                            self.emit_drop_resource(old_res, 0);
                        }
                    }
                }
                let _ = self.copy_agg_slots(tmp, field_start, fslots);
            } else {
                let field_end = field_start.saturating_add(fslots);
                let existing =
                    self.drop_tracker
                        .find_entries_in_range(root_sym, field_start, field_end);
                for old_entry in &existing {
                    self.emit_drop_entry(*old_entry);
                }
                let _ = self.copy_agg_slots(tmp, field_start, fslots);
                let has_opt_entry = existing
                    .iter()
                    .any(|e| matches!(e.resource, DropResource::OptionPayload { .. }));
                let expected_entries = self.count_var_drop_entries(fty, 0);
                if !has_opt_entry && existing.len() == expected_entries && !existing.is_empty() {
                    for old_entry in existing {
                        if let Some(fl) = old_entry.flag_slot {
                            emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fl, 1);
                        }
                    }
                } else {
                    self.drop_tracker
                        .remove_entries_in_range(root_sym, field_start, field_end);
                    self.register_var_drops_depth(root_sym, field_start, accum_rel_off, fty, 0);
                }
            }
            if self.elem_borrow_origins.contains_key(&root_sym) {
                self.emit_elem_borrow_writeback_for_sym(root_sym);
            }
            return last;
        }
        let vr = (self.eval_expr_cb)(self, value);
        self.insts.push(MirInst::StackStore {
            base_slot: field_start,
            index_reg: 0,
            has_index: false,
            src: vr,
        });
        if self.elem_borrow_origins.contains_key(&root_sym) {
            self.emit_elem_borrow_writeback_for_sym(root_sym);
        }
        vr
    }

    pub(super) fn lower_field_assign_stmt(
        &mut self,
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    ) -> u16 {
        if let Some(&(ptr_slot, sty)) = self.mut_ptr_vars.get(&base) {
            let (fslot, fty) =
                resolve_struct_field_layout(self.table, self.all_modules, sty, field);
            let f_ptr = if fslot == 0 {
                ptr_slot
            } else {
                let np = self.alloc_agg(2);
                self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetPtr {
                    dst_ptr_slot: np,
                    src_ptr_slot: ptr_slot,
                    word_offset: fslot,
                    index_reg: 0,
                    has_index: false,
                }));
                np
            };
            return self.assign_indirect_slot(f_ptr, fty, value);
        }
        if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
            let (fslot, fty) =
                resolve_struct_field_layout(self.table, self.all_modules, sty, field);
            let is_mut_field = self.field_is_mut_borrow(sty, field, fty);
            let has_ancestor_user_drop = match sty.classify() {
                TypeKind::Struct(sidx) => self.struct_has_direct_drop(sidx),
                _ => false,
            };
            let is_ref = self.ref_agg_vars.contains(&base);
            return self.assign_resolved_field(
                base,
                bslot + fslot,
                fslot,
                fty,
                is_mut_field,
                has_ancestor_user_drop,
                is_ref,
                value,
            );
        }
        (self.eval_expr_cb)(self, value)
    }

    fn assign_indirect_slot(&mut self, ptr_slot: u16, fty: TypeId, value: ExprId) -> u16 {
        if fty.borrow_kind() == Some(BorrowKind::Mutable) {
            let tmp_p = self.alloc_agg(2);
            self.emit_store_mut_ptr(value, tmp_p);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot: tmp_p,
                slot_count: 2,
            }));
            return 0;
        }
        if self.is_agg_ty(fty) {
            let fslots = self.agg_type_slots(fty).max(1);
            let new_tmp = self.alloc_agg(fslots);
            let is_bor = fty.is_explicit_ref();
            let last = self.lower_temp_agg_with_ownership(value, new_tmp, fty, !is_bor);
            if self.drop_resource_for_ty(0, fty).is_some() {
                let old_tmp = self.alloc_agg(fslots);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: old_tmp,
                    ptr_slot,
                    slot_count: fslots,
                }));
                if let Some(old_res) = self.drop_resource_for_ty(old_tmp, fty) {
                    self.emit_drop_resource(old_res, 0);
                }
            }
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot: new_tmp,
                slot_count: fslots,
            }));
            return last;
        }
        let vr = (self.eval_expr_cb)(self, value);
        let tmp = self.alloc_agg(1);
        self.insts.push(MirInst::StackStore {
            base_slot: tmp,
            index_reg: 0,
            has_index: false,
            src: vr,
        });
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot: tmp,
            slot_count: 1,
        }));
        vr
    }

    pub(super) fn lower_path_field_assign_stmt(
        &mut self,
        target_expr: ExprId,
        value: ExprId,
    ) -> u16 {
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(target_expr) {
            return self.assign_indirect_slot(ptr_slot, bare_ty, value);
        }
        if let Some((field_start, fty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, target_expr)
        {
            if let Some((root_sym, root_base, _root_ty, ancestors)) = resolve_agg_path_with_ancestors(
                self.table,
                self.all_modules,
                &self.agg_vars,
                target_expr,
            ) {
                let accum_rel_off = field_start.saturating_sub(root_base);
                let is_mut_field = match self.table.pod.expr_node(target_expr).map(|(v, _)| v) {
                    Some(ExprView::FieldAccess { base, field }) => resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        base,
                    )
                    .is_some_and(|(_, bty)| self.field_is_mut_borrow(bty, field, fty)),
                    _ => false,
                };
                let has_ancestor_user_drop = ancestors
                    .iter()
                    .any(|&sidx| self.struct_has_direct_drop(sidx));
                let is_ref = self.ref_agg_vars.contains(&root_sym);
                return self.assign_resolved_field(
                    root_sym,
                    field_start,
                    accum_rel_off,
                    fty,
                    is_mut_field,
                    has_ancestor_user_drop,
                    is_ref,
                    value,
                );
            }
        }
        if let Some(orig) = self.resolve_elem_borrow_path(target_expr) {
            let field_start = orig.target_slot;
            let fty = orig.target_ty;
            let last = if fty.borrow_kind() == Some(BorrowKind::Mutable) {
                self.emit_store_mut_ptr(value, field_start);
                0
            } else if self.is_agg_ty(fty) {
                let fslots = self.agg_type_slots(fty);
                let tmp = self.alloc_agg(fslots);
                let r = self.lower_owned_agg_into_slots(value, tmp, fty);
                if let Some(old_res) = self.drop_resource_for_ty(field_start, fty) {
                    self.emit_drop_resource(old_res, 0);
                }
                let _ = self.copy_agg_slots(tmp, field_start, fslots);
                r
            } else {
                let vr = (self.eval_expr_cb)(self, value);
                self.insts.push(MirInst::StackStore {
                    base_slot: field_start,
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
                vr
            };
            self.emit_elem_borrow_writeback(&orig);
            return last;
        }
        if let Some((ExprView::SliceIndex { base, index }, _)) =
            self.table.pod.expr_node(target_expr)
        {
            if let Some((arr_slot, arr_ty)) =
                resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
            {
                match arr_ty.classify() {
                    TypeKind::ArrayI32(_) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let vr = (self.eval_expr_cb)(self, value);
                        self.insts.push(MirInst::StackStore {
                            base_slot: arr_slot,
                            index_reg: ir,
                            has_index: true,
                            src: vr,
                        });
                        if let Some(root_sym) = self.root_var_sym_with_borrow(base) {
                            self.emit_elem_borrow_writeback_for_sym(root_sym);
                        }
                        return vr;
                    }
                    TypeKind::Array(elem_ty, len) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let arr_sym = self
                            .root_var_sym_with_borrow(base)
                            .unwrap_or(SymbolId::NONE);
                        let last = self.assign_stack_array_elem(
                            arr_sym, arr_slot, ir, elem_ty, len, index, value,
                        );
                        if arr_sym != SymbolId::NONE {
                            self.emit_elem_borrow_writeback_for_sym(arr_sym);
                        }
                        return last;
                    }
                    TypeKind::Vec(elem_ty) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let last = self.assign_vec_elem(arr_slot, ir, elem_ty, value);
                        if let Some(root_sym) = self.root_var_sym_with_borrow(base) {
                            self.emit_elem_borrow_writeback_for_sym(root_sym);
                        }
                        return last;
                    }
                    _ => {}
                }
            } else if let Some(orig) = self.resolve_elem_borrow_path(base) {
                match orig.target_ty.classify() {
                    TypeKind::ArrayI32(_) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let vr = (self.eval_expr_cb)(self, value);
                        self.insts.push(MirInst::StackStore {
                            base_slot: orig.target_slot,
                            index_reg: ir,
                            has_index: true,
                            src: vr,
                        });
                        self.emit_elem_borrow_writeback(&orig);
                        return vr;
                    }
                    TypeKind::Array(elem_ty, len) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let last = self.assign_stack_array_elem(
                            SymbolId::NONE,
                            orig.target_slot,
                            ir,
                            elem_ty,
                            len,
                            index,
                            value,
                        );
                        self.emit_elem_borrow_writeback(&orig);
                        return last;
                    }
                    TypeKind::Vec(elem_ty) => {
                        let ir = (self.eval_expr_cb)(self, index);
                        let last = self.assign_vec_elem(orig.target_slot, ir, elem_ty, value);
                        self.emit_elem_borrow_writeback(&orig);
                        return last;
                    }
                    _ => {}
                }
            }
        }
        let _ = (self.eval_expr_cb)(self, target_expr);
        (self.eval_expr_cb)(self, value)
    }

    fn eval_const_array_index(&self, expr_id: ExprId) -> Option<usize> {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v)? {
            ExprView::IntLit(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    fn emit_drop_array_elem_filtering_borrowed(
        &mut self,
        arr_sym: SymbolId,
        elem_slot: u16,
        rel_off: u16,
        ty: TypeId,
        stride: u16,
        const_idx: Option<usize>,
        depth: usize,
    ) {
        if depth >= 16 || ty.is_explicit_ref() {
            return;
        }
        let is_borrowed_at = match const_idx {
            Some(idx) => {
                let abs_off = (idx as u16).saturating_mul(stride).saturating_add(rel_off);
                self.borrowed_struct_fields.contains(&(arr_sym, abs_off, ty))
            }
            None => self.borrowed_struct_fields.iter().any(|&(s, off, fty)| {
                s == arr_sym && fty == ty && (stride == 0 || off % stride == rel_off)
            }),
        };
        if is_borrowed_at {
            return;
        }
        let Some(res) = self.drop_resource_for_ty_depth(elem_slot, ty, depth) else {
            return;
        };
        if let DropResource::StructFields { struct_idx, .. } = res {
            let fields: Vec<(u16, TypeId)> = self
                .table
                .structs
                .get(struct_idx)
                .map(|s| {
                    s.fields
                        .iter()
                        .enumerate()
                        .rev()
                        .filter(|&(fi, f)| !self.struct_field_skips_drop(struct_idx, fi, f.ty))
                        .map(|(_, f)| (f.slot_index as u16, f.ty))
                        .collect()
                })
                .unwrap_or_default();
            for (foff, fty) in fields {
                self.emit_drop_array_elem_filtering_borrowed(
                    arr_sym,
                    elem_slot.saturating_add(foff),
                    rel_off.saturating_add(foff),
                    fty,
                    stride,
                    const_idx,
                    depth + 1,
                );
            }
        } else {
            self.emit_drop_resource(res, depth);
        }
    }

    fn assign_stack_array_elem(
        &mut self,
        arr_sym: SymbolId,
        arr_slot: u16,
        index_reg: u16,
        elem_ty: TypeId,
        arr_len: usize,
        index_expr: ExprId,
        value: ExprId,
    ) -> u16 {
        let stride = self.vec_elem_stride(elem_ty);
        if stride > 1 || self.is_agg_ty(elem_ty) || elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
            let tmp = self.alloc_agg(stride);
            let is_borrowed_val = elem_ty.is_explicit_ref()
                || (!self.is_type_copy_mir(elem_ty) && self.infer_expr_is_borrowed_agg(value));
            let last = if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                self.emit_store_mut_ptr(value, tmp);
                0
            } else {
                self.lower_temp_agg_with_ownership(value, tmp, elem_ty, !is_borrowed_val)
            };
            let const_idx = self.eval_const_array_index(index_expr);
            if self.drop_resource_for_ty(0, elem_ty).is_some() {
                let old_tmp = self.alloc_agg(stride);
                self.load_stack_array_elem(arr_slot, index_reg, stride, old_tmp);
                if self.borrowed_struct_fields.iter().any(|&(s, _, _)| s == arr_sym) {
                    self.emit_drop_array_elem_filtering_borrowed(
                        arr_sym, old_tmp, 0, elem_ty, stride, const_idx, 0,
                    );
                } else if let Some(old_res) = self.drop_resource_for_ty(old_tmp, elem_ty) {
                    self.emit_drop_resource(old_res, 0);
                }
            }
            self.store_stack_array_elem(arr_slot, index_reg, stride, tmp);
            if let Some(idx) = const_idx {
                let eoff = (idx as u16).saturating_mul(stride);
                self.borrowed_struct_fields.retain(|&(s, off, _)| {
                    s != arr_sym || off < eoff || off >= eoff.saturating_add(stride)
                });
                let mut new_bf = HashSet::new();
                if !self.is_type_copy_mir(elem_ty) && is_borrowed_val {
                    new_bf.insert((arr_sym, eoff, elem_ty));
                } else {
                    self.collect_borrowed_struct_fields(value, eoff, arr_sym, &mut new_bf, 0);
                }
                self.borrowed_struct_fields.extend(new_bf);
            } else {
                let mut raw_bf = HashSet::new();
                if !self.is_type_copy_mir(elem_ty) && is_borrowed_val {
                    raw_bf.insert((arr_sym, 0u16, elem_ty));
                } else {
                    self.collect_borrowed_struct_fields(value, 0, arr_sym, &mut raw_bf, 0);
                }
                for i in 0..arr_len {
                    let eoff = (i as u16).saturating_mul(stride);
                    for &(_, off, fty) in &raw_bf {
                        self.borrowed_struct_fields
                            .insert((arr_sym, eoff.saturating_add(off), fty));
                    }
                }
            }
            last
        } else {
            let vr = (self.eval_expr_cb)(self, value);
            self.insts.push(MirInst::StackStore {
                base_slot: arr_slot,
                index_reg,
                has_index: true,
                src: vr,
            });
            vr
        }
    }

    fn assign_vec_elem(
        &mut self,
        bslot: u16,
        ir: u16,
        elem_ty: TypeId,
        value: ExprId,
    ) -> u16 {
        let stride = self.vec_elem_stride(elem_ty);
        if stride > 1
            || self.is_agg_ty(elem_ty)
            || elem_ty.borrow_kind() == Some(BorrowKind::Mutable)
        {
            let tmp = self.alloc_agg(stride);
            let is_borrowed_val = elem_ty.is_explicit_ref()
                || (!self.is_type_copy_mir(elem_ty) && self.infer_expr_is_borrowed_agg(value));
            let last = if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                self.emit_store_mut_ptr(value, tmp);
                0
            } else {
                self.lower_temp_agg_with_ownership(value, tmp, elem_ty, !is_borrowed_val)
            };
            if self.drop_resource_for_ty(0, elem_ty).is_some() {
                let old_tmp = self.alloc_agg(stride);
                self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                    dst_slot: old_tmp,
                    base_slot: bslot,
                    index_reg: ir,
                    stride_slots: stride,
                }));
                if let Some(old_res) = self.drop_resource_for_ty(old_tmp, elem_ty) {
                    self.emit_drop_resource(old_res, 0);
                }
            }
            self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                base_slot: bslot,
                index_reg: ir,
                src_slot: tmp,
                stride_slots: stride,
            }));
            last
        } else {
            let vr = (self.eval_expr_cb)(self, value);
            self.insts.push(MirInst::VecOp(MirVecOp::Set {
                base_slot: bslot,
                index_reg: ir,
                val_reg: vr,
            }));
            vr
        }
    }

    pub(super) fn lower_index_assign_stmt(
        &mut self,
        base: SymbolId,
        index: ExprId,
        value: ExprId,
    ) -> u16 {
        let ir = (self.eval_expr_cb)(self, index);
        let mut last = 0u16;
        let resolved = if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&base) {
            let slots = self.agg_type_slots(bare_ty).max(1);
            let shadow = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: shadow,
                ptr_slot: pslot,
                slot_count: slots,
            }));
            Some((shadow, bare_ty, Some((pslot, slots))))
        } else {
            self.agg_vars.get(&base).map(|&(s, t)| (s, t, None))
        };
        if let Some((bslot, sty, indirect_wb)) = resolved {
            if let TypeKind::Vec(elem_ty) = sty.classify() {
                last = self.assign_vec_elem(bslot, ir, elem_ty, value);
            } else if let TypeKind::Array(elem_ty, len) = sty.classify() {
                last = self.assign_stack_array_elem(base, bslot, ir, elem_ty, len, index, value);
            } else {
                let vr = (self.eval_expr_cb)(self, value);
                self.insts.push(MirInst::StackStore {
                    base_slot: bslot,
                    index_reg: ir,
                    has_index: true,
                    src: vr,
                });
                last = vr;
            }
            if let Some((pslot, slots)) = indirect_wb {
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: pslot,
                    src_slot: bslot,
                    slot_count: slots,
                }));
            } else if self.elem_borrow_origins.contains_key(&base) {
                self.emit_elem_borrow_writeback_for_sym(base);
            }
        }
        last
    }

    pub(super) fn lower_deref_assign_stmt(&mut self, target: SymbolId, value: ExprId) -> u16 {
        if let Some(&(ptr_slot, bare_ty)) = self.mut_ptr_vars.get(&target) {
            return self.assign_indirect_slot(ptr_slot, bare_ty, value);
        }
        if let Some(&(bslot, sty)) = self.agg_vars.get(&target) {
            if self.is_agg_ty(sty) {
                let slots = self
                    .agg_var_slots
                    .get(&target)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(sty));
                let tmp = self.alloc_agg(slots);
                let is_bor = sty.is_explicit_ref();
                let last = self.lower_temp_agg_with_ownership(value, tmp, sty, !is_bor);
                if let Some(old_res) = self.drop_resource_for_ty(bslot, sty) {
                    self.emit_drop_resource(old_res, 0);
                }
                let _ = self.copy_agg_slots(tmp, bslot, slots);
                if self.elem_borrow_origins.contains_key(&target) {
                    self.emit_elem_borrow_writeback_for_sym(target);
                }
                for &(pslot, lbase, scount) in &self.mut_ref_param_writebacks.clone() {
                    if lbase == bslot {
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                            ptr_slot: pslot,
                            src_slot: lbase,
                            slot_count: scount,
                        }));
                    }
                }
                return last;
            }
        }
        let vr = (self.eval_expr_cb)(self, value);
        if let Some(&sslot) = self.scalar_addr_slots.get(&target) {
            self.insts.push(MirInst::StackStore {
                base_slot: sslot,
                index_reg: 0,
                has_index: false,
                src: vr,
            });
            return vr;
        }
        match self.ptr_origins.get(&target).copied() {
            Some(PtrOrigin::AggSlot(slot)) => {
                self.insts.push(MirInst::StackStore {
                    base_slot: slot,
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
            }
            Some(PtrOrigin::VReg(dr)) => {
                self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
            }
            None => {
                if let Some(&dr) = self.var_regs.get(&target) {
                    self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                }
            }
        }
        if self.elem_borrow_origins.contains_key(&target) {
            self.emit_elem_borrow_writeback_for_sym(target);
        }
        vr
    }

    pub(super) fn lower_indirect_scalar_field(
        &mut self,
        base: ExprId,
        field: SymbolId,
    ) -> Option<u16> {
        let (ptr_slot, sty) = self.resolve_indirect_target(base)?;
        let (fslot, _) = resolve_struct_field_layout(self.table, self.all_modules, sty, field);
        let eff_ptr = if fslot > 0 {
            let p = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetPtr {
                dst_ptr_slot: p,
                src_ptr_slot: ptr_slot,
                word_offset: fslot,
                index_reg: 0,
                has_index: false,
            }));
            p
        } else {
            ptr_slot
        };
        let tmp = self.alloc_agg(1);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: tmp,
            ptr_slot: eff_ptr,
            slot_count: 1,
        }));
        let d = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: d,
            base_slot: tmp,
            index_reg: 0,
            has_index: false,
        });
        Some(d)
    }

    pub(super) fn lower_indirect_scalar_index(
        &mut self,
        base: SymbolId,
        index: ExprId,
    ) -> Option<u16> {
        let (ptr_slot, bty) = self.mut_ptr_vars.get(&base).copied()?;
        let ir = (self.eval_expr_cb)(self, index);
        let slots = self.agg_type_slots(bty);
        let tmp = self.alloc_agg(slots);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: tmp,
            ptr_slot,
            slot_count: slots,
        }));
        let d = self.alloc_reg();
        if matches!(bty.classify(), TypeKind::Vec(_)) {
            self.insts.push(MirInst::VecOp(MirVecOp::Get {
                dst: d,
                base_slot: tmp,
                index_reg: ir,
            }));
        } else {
            self.insts.push(MirInst::StackLoad {
                dst: d,
                base_slot: tmp,
                index_reg: ir,
                has_index: true,
            });
        }
        Some(d)
    }

    pub(super) fn lower_indirect_scalar_deref(&mut self, inner: ExprId) -> Option<u16> {
        let (mut ptr_slot, mut target_ty) = self.resolve_indirect_target(inner)?;
        for _ in 0..8 {
            if target_ty.borrow_kind() != Some(BorrowKind::Mutable) {
                break;
            }
            let deref_p = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: deref_p,
                ptr_slot,
                slot_count: 2,
            }));
            ptr_slot = deref_p;
            target_ty = strip_mut_ref_target(target_ty);
        }
        let tmp = self.alloc_agg(1);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: tmp,
            ptr_slot,
            slot_count: 1,
        }));
        let d = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: d,
            base_slot: tmp,
            index_reg: 0,
            has_index: false,
        });
        Some(d)
    }
}
