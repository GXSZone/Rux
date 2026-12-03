//! Statement-level assignment lowering (=, field assign, index assign, deref assign)
//! for [super::super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    resolve_agg_path_with_ancestors, resolve_composite_field_layout, resolve_nested_agg_slot,
    strip_mut_ref_target, subword_array_elem_bytes,
};
use crate::mir::drop_lower::{emit_set_drop_flag, DropResource};
use crate::mir::fn_ctx::{FnLowerer, PtrOrigin};
use crate::mir::ir::{MirInst, MirPtrOp, MirVecOp};
use std::collections::HashSet;

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn lower_assign_stmt(&mut self, target: SymbolId, value: ExprId) -> u16 {
        if let Some(&(ptr_slot, _bare_ty)) = self.mut_ptr_vars.get(&target) {
            self.emit_store_mut_ptr(value, ptr_slot);
            return 0;
        }
        if let Some(&sslot) = self.scalar_addr_slots.get(&target) {
            let vr = (self.eval_expr_cb)(self, value);
            let vty = self.var_tys.get(&target).copied().unwrap_or(TypeId::I32);
            self.emit_scalar_stack_store(sslot, 0, false, vr, vty);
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
        if let Some(vty) = self
            .var_tys
            .get(&target)
            .copied()
            .filter(|t| t.strip_ref().is_float() || t.strip_ref().is_64bit_int())
        {
            let slots = self.scalar_slot_count(vty);
            let sslot = self.alloc_agg(slots);
            self.emit_scalar_stack_store(sslot, 0, false, vr, vty);
            self.var_regs.remove(&target);
            self.scalar_addr_slots.insert(target, sslot);
            return vr;
        }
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
        self.emit_scalar_stack_store(field_start, 0, false, vr, fty);
        if self.elem_borrow_origins.contains_key(&root_sym) {
            self.emit_elem_borrow_writeback_for_sym(root_sym);
        }
        vr
    }

    pub(in crate::mir::lower) fn lower_field_assign_stmt(
        &mut self,
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    ) -> u16 {
        if let Some(&(ptr_slot, sty)) = self.mut_ptr_vars.get(&base) {
            let layout =
                resolve_composite_field_layout(self.table, self.all_modules, sty, field);
            return self.assign_indirect_slot_at_offset(
                ptr_slot,
                layout.offset_bytes,
                layout.ty,
                value,
            );
        }
        if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
            let layout =
                resolve_composite_field_layout(self.table, self.all_modules, sty, field);
            let is_mut_field = self.field_is_mut_borrow(sty, field, layout.ty);
            let has_ancestor_user_drop = match sty.classify() {
                TypeKind::Struct(sidx) => self.struct_has_direct_drop(sidx),
                _ => false,
            };
            let is_ref = self.ref_agg_vars.contains(&base);
            if !layout.is_packed_or_union
                && layout.offset_bytes.is_multiple_of(4)
                && !layout.ty.is_raw_ptr()
                && (self.is_agg_ty(layout.ty) || !matches!(layout.ty.strip_ref(), TypeId::I8 | TypeId::U8 | TypeId::I16 | TypeId::U16 | TypeId::BOOL))
            {
                let fslot = layout.slot_index;
                return self.assign_resolved_field(
                    base,
                    bslot + fslot,
                    fslot,
                    layout.ty,
                    is_mut_field,
                    has_ancestor_user_drop,
                    is_ref,
                    value,
                );
            }
            return self.assign_resolved_field_bytes(
                base,
                bslot,
                layout.offset_bytes,
                layout.ty,
                layout.is_packed_or_union,
                value,
            );
        }
        (self.eval_expr_cb)(self, value)
    }

    fn assign_resolved_field_bytes(
        &mut self,
        root_sym: SymbolId,
        root_base: u16,
        offset_bytes: u32,
        fty: TypeId,
        force_bytes: bool,
        value: ExprId,
    ) -> u16 {
        if fty.is_raw_ptr() {
            if offset_bytes.is_multiple_of(4) {
                let _ = self.lower_raw_ptr_into_slot(value, root_base + (offset_bytes / 4) as u16);
            } else {
                let tmp_p = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(value, tmp_p);
                let addr_r = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: addr_r,
                    ptr_slot: tmp_p,
                }));
                self.emit_stack_store_bytes_exact(root_base, offset_bytes, addr_r, fty, true);
            }
            if self.elem_borrow_origins.contains_key(&root_sym) {
                self.emit_elem_borrow_writeback_for_sym(root_sym);
            }
            return 0;
        }
        if self.is_agg_ty(fty) {
            let fslots = self.agg_type_slots(fty).max(1);
            let tmp = self.alloc_agg(fslots);
            let last = self.lower_owned_agg_into_slots(value, tmp, fty);
            if offset_bytes.is_multiple_of(4) {
                let _ = self.copy_agg_slots(tmp, root_base + (offset_bytes / 4) as u16, fslots);
            } else {
                let base_p = self.alloc_agg(2);
                self.emit_addr_of_slot(base_p, root_base);
                let off_p = self.offset_ptr_slot_by_bytes(base_p, offset_bytes);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: off_p,
                    src_slot: tmp,
                    slot_count: fslots,
                }));
            }
            if self.elem_borrow_origins.contains_key(&root_sym) {
                self.emit_elem_borrow_writeback_for_sym(root_sym);
            }
            return last;
        }
        let vr = (self.eval_expr_cb)(self, value);
        self.emit_stack_store_bytes_exact(root_base, offset_bytes, vr, fty, force_bytes);
        if self.elem_borrow_origins.contains_key(&root_sym) {
            self.emit_elem_borrow_writeback_for_sym(root_sym);
        }
        vr
    }

    pub(super) fn assign_indirect_slot(&mut self, ptr_slot: u16, fty: TypeId, value: ExprId) -> u16 {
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
        let fslots = self.scalar_slot_count(fty);
        let tmp = self.alloc_agg(fslots);
        self.emit_scalar_stack_store(tmp, 0, false, vr, fty);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot: tmp,
            slot_count: fslots,
        }));
        vr
    }

    pub(in crate::mir::lower) fn lower_path_field_assign_stmt(
        &mut self,
        target_expr: ExprId,
        value: ExprId,
    ) -> u16 {
        let mut chain = Vec::new();
        let mut cur = target_expr;
        for _ in 0..16 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::FieldAccess { base, field }) => {
                    chain.push(field);
                    cur = base;
                }
                _ => break,
            }
        }
        if !chain.is_empty() {
            if let Some((ptr_slot, mut cur_ty)) = self.resolve_raw_deref_base_ptr(cur) {
                let mut total_bytes = 0u32;
                for &fname in chain.iter().rev() {
                    let layout = resolve_composite_field_layout(
                        self.table,
                        self.all_modules,
                        cur_ty,
                        fname,
                    );
                    total_bytes = total_bytes.saturating_add(layout.offset_bytes);
                    cur_ty = layout.ty;
                }
                return self.assign_indirect_slot_at_offset(ptr_slot, total_bytes, cur_ty, value);
            }
            if let Some((ExprView::Var(root_sym), _)) = self.table.pod.expr_node(cur) {
                if let Some(&(root_base, mut cur_ty)) = self.agg_vars.get(&root_sym) {
                    let mut total_bytes = 0u32;
                    let mut force_bytes = false;
                    for &fname in chain.iter().rev() {
                        let layout = resolve_composite_field_layout(
                            self.table,
                            self.all_modules,
                            cur_ty,
                            fname,
                        );
                        total_bytes = total_bytes.saturating_add(layout.offset_bytes);
                        force_bytes |= layout.is_packed_or_union;
                        cur_ty = layout.ty;
                    }
                    if force_bytes
                        || !total_bytes.is_multiple_of(4)
                        || cur_ty.is_raw_ptr()
                        || (!self.is_agg_ty(cur_ty)
                            && matches!(
                                cur_ty.strip_ref(),
                                TypeId::I8 | TypeId::U8 | TypeId::I16 | TypeId::U16 | TypeId::BOOL
                            ))
                    {
                        return self.assign_resolved_field_bytes(
                            root_sym,
                            root_base,
                            total_bytes,
                            cur_ty,
                            force_bytes,
                            value,
                        );
                    }
                }
            }
        }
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
                self.emit_scalar_stack_store(field_start, 0, false, vr, fty);
                vr
            };
            self.emit_elem_borrow_writeback(&orig);
            return last;
        }
        if let Some((ExprView::SliceIndex { base, index }, _)) =
            self.table.pod.expr_node(target_expr)
        {
            if let Some((bty, _)) = self.infer_expr_agg_info(base) {
                if let TypeKind::Array(elem_ty, _) = bty.classify() {
                    if let Some((w, _)) = subword_array_elem_bytes(elem_ty) {
                        let base_p = self.alloc_agg(2);
                        if self.lower_lvalue_addr_into_slot(base, base_p).is_some() {
                            let ir = (self.eval_expr_cb)(self, index);
                            let elem_p = self.alloc_agg(2);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetBytes {
                                dst_ptr_slot: elem_p,
                                src_ptr_slot: base_p,
                                static_bytes: 0,
                                index_reg: ir,
                                elem_bytes: w as u32,
                                has_index: true,
                            }));
                            let vr = (self.eval_expr_cb)(self, value);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                                ptr_slot: elem_p,
                                byte_offset: 0,
                                src: vr,
                                width_bytes: w,
                            }));
                            if let Some(root_sym) = self.root_var_sym_with_borrow(base) {
                                self.emit_elem_borrow_writeback_for_sym(root_sym);
                            }
                            return vr;
                        }
                    }
                }
            }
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
        if elem_ty.strip_ref().is_float() || elem_ty.strip_ref().is_64bit_int() {
            let slot_off = self.compute_stack_array_slot_off(index_reg, stride);
            let vr = (self.eval_expr_cb)(self, value);
            self.emit_scalar_stack_store(arr_slot, slot_off, true, vr, elem_ty);
            return vr;
        }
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
        } else if let Some((w, _)) = subword_array_elem_bytes(elem_ty) {
            let base_p = self.alloc_agg(2);
            self.emit_addr_of_slot(base_p, arr_slot);
            let elem_p = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetBytes {
                dst_ptr_slot: elem_p,
                src_ptr_slot: base_p,
                static_bytes: 0,
                index_reg,
                elem_bytes: w as u32,
                has_index: true,
            }));
            let vr = (self.eval_expr_cb)(self, value);
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: elem_p,
                byte_offset: 0,
                src: vr,
                width_bytes: w,
            }));
            vr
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
            || elem_ty.strip_ref().is_float()
            || elem_ty.strip_ref().is_64bit_int()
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

    pub(in crate::mir::lower) fn lower_index_assign_stmt(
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

    pub(in crate::mir::lower) fn lower_deref_assign_stmt(&mut self, target: SymbolId, value: ExprId) -> u16 {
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
        let val_ty = self
            .var_tys
            .get(&target)
            .map(|t| t.strip_ref())
            .or_else(|| self.infer_expr_scalar_ty(value, 0))
            .unwrap_or(TypeId::I32);
        let vr = (self.eval_expr_cb)(self, value);
        if let Some(&sslot) = self.scalar_addr_slots.get(&target) {
            self.emit_scalar_stack_store(sslot, 0, false, vr, val_ty);
            return vr;
        }
        match self.ptr_origins.get(&target).copied() {
            Some(PtrOrigin::AggSlot(slot)) => {
                self.emit_scalar_stack_store(slot, 0, false, vr, val_ty);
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

    pub(in crate::mir::lower) fn lower_indirect_scalar_field(
        &mut self,
        base: ExprId,
        field: SymbolId,
    ) -> Option<u16> {
        let (ptr_slot, sty) = self.resolve_indirect_target(base)?;
        let layout = resolve_composite_field_layout(self.table, self.all_modules, sty, field);
        Some(self.emit_ptr_load_bytes_exact(ptr_slot, layout.offset_bytes, layout.ty))
    }

    pub(in crate::mir::lower) fn lower_indirect_scalar_index(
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
        match bty.classify() {
            TypeKind::Vec(elem_ty) => {
                if elem_ty.strip_ref().is_float() || elem_ty.strip_ref().is_64bit_int() {
                    let stride = self.vec_elem_stride(elem_ty);
                    let etmp = self.alloc_agg(stride);
                    self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                        dst_slot: etmp,
                        base_slot: tmp,
                        index_reg: ir,
                        stride_slots: stride,
                    }));
                    Some(self.emit_scalar_stack_load(etmp, 0, false, elem_ty))
                } else {
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::VecOp(MirVecOp::Get {
                        dst: d,
                        base_slot: tmp,
                        index_reg: ir,
                    }));
                    Some(d)
                }
            }
            TypeKind::Array(elem_ty, _)
                if elem_ty.strip_ref().is_float() || elem_ty.strip_ref().is_64bit_int() =>
            {
                let stride = self.vec_elem_stride(elem_ty);
                let slot_off = self.compute_stack_array_slot_off(ir, stride);
                Some(self.emit_scalar_stack_load(tmp, slot_off, true, elem_ty))
            }
            _ => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: tmp,
                    index_reg: ir,
                    has_index: true,
                });
                Some(d)
            }
        }
    }

    pub(in crate::mir::lower) fn lower_indirect_scalar_deref(&mut self, inner: ExprId) -> Option<u16> {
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
        Some(self.emit_ptr_load_bytes_exact(ptr_slot, 0, target_ty))
    }

    pub(in crate::mir::lower) fn assign_indirect_slot_at_offset(
        &mut self,
        ptr_slot: u16,
        offset_bytes: u32,
        fty: TypeId,
        value: ExprId,
    ) -> u16 {
        if fty.borrow_kind() == Some(BorrowKind::Mutable) {
            let eff_ptr = self.offset_ptr_slot_by_bytes(ptr_slot, offset_bytes);
            return self.assign_indirect_slot(eff_ptr, fty, value);
        }
        if fty.is_raw_ptr() {
            let tmp_p = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(value, tmp_p);
            let eff_ptr = self.offset_ptr_slot_by_bytes(ptr_slot, offset_bytes);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: eff_ptr,
                src_slot: tmp_p,
                slot_count: 2,
            }));
            return 0;
        }
        if self.is_agg_ty(fty) {
            let eff_ptr = self.offset_ptr_slot_by_bytes(ptr_slot, offset_bytes);
            return self.assign_indirect_slot(eff_ptr, fty, value);
        }
        let vr = (self.eval_expr_cb)(self, value);
        self.emit_ptr_store_bytes_exact(ptr_slot, offset_bytes, vr, fty);
        vr
    }

    pub(in crate::mir::lower) fn lower_raw_deref_lvalue_assign(
        &mut self,
        lhs: ExprId,
        value: ExprId,
    ) -> u16 {
        let mut fields = Vec::new();
        let mut cur = lhs;
        for _ in 0..16 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::FieldAccess { base, field }) => {
                    fields.push(field);
                    cur = base;
                }
                _ => break,
            }
        }
        if !fields.is_empty() {
            if let Some((ptr_slot, mut cur_ty)) = self.resolve_raw_deref_base_ptr(cur) {
                let mut total_bytes = 0u32;
                for &fname in fields.iter().rev() {
                    let layout = resolve_composite_field_layout(
                        self.table,
                        self.all_modules,
                        cur_ty,
                        fname,
                    );
                    total_bytes = total_bytes.saturating_add(layout.offset_bytes);
                    cur_ty = layout.ty;
                }
                return self.assign_indirect_slot_at_offset(ptr_slot, total_bytes, cur_ty, value);
            }
        }
        if let Some((ExprView::Deref(ptr_expr), _)) = self.table.pod.expr_node(lhs) {
            if self
                .infer_expr_agg_info(ptr_expr)
                .is_some_and(|(t, _)| t.is_raw_ptr())
            {
                let ptr_slot = self.alloc_agg(2);
                if let Some(pty) = self.lower_raw_ptr_into_slot(ptr_expr, ptr_slot) {
                    let elem_ty = pty
                        .strip_one_raw_ptr()
                        .map(|(t, _)| t)
                        .unwrap_or(TypeId::I32);
                    return self.assign_indirect_slot_at_offset(ptr_slot, 0, elem_ty, value);
                }
            }
            return self.lower_path_field_assign_stmt(lhs, value);
        }
        if self
            .infer_expr_agg_info(lhs)
            .is_some_and(|(t, _)| t.is_raw_ptr())
        {
            let ptr_slot = self.alloc_agg(2);
            if let Some(pty) = self.lower_raw_ptr_into_slot(lhs, ptr_slot) {
                let elem_ty = pty
                    .strip_one_raw_ptr()
                    .map(|(t, _)| t)
                    .unwrap_or(TypeId::I32);
                return self.assign_indirect_slot_at_offset(ptr_slot, 0, elem_ty, value);
            }
        }
        self.lower_path_field_assign_stmt(lhs, value)
    }
}
