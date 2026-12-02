//! RAII aggregate, struct-field, container, enum-variant, and user-drop emission
//! methods for [super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{is_str_like_ty, resolve_agg_root_and_rel_offset};
use super::super::drop_lower::{
    emit_primitive_drop_resource, emit_set_drop_flag, DropEntry, DropResource,
};
use super::super::fn_ctx::{FnLowerer, InlineBoundParam};
use super::super::ir::{MirInst, MirVecOp, MAX_CALL_ARGS};
use super::super::vec_str::{MirEmitView, StrSource};
use std::collections::HashSet;

impl<'a> FnLowerer<'a> {
    fn compute_stack_array_slot_off(&mut self, index_reg: u16, stride: u16) -> u16 {
        if stride <= 1 {
            index_reg
        } else {
            let sr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: sr,
                imm: stride as i32,
            });
            let off_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: off_r,
                lhs: index_reg,
                rhs: sr,
            });
            off_r
        }
    }

    pub(super) fn load_stack_array_elem(
        &mut self,
        arr_base: u16,
        index_reg: u16,
        stride: u16,
        dst_slot: u16,
    ) {
        let slot_off = self.compute_stack_array_slot_off(index_reg, stride);
        for s in 0..stride.max(1) {
            let r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: arr_base + s,
                index_reg: slot_off,
                has_index: true,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: dst_slot + s,
                index_reg: 0,
                has_index: false,
                src: r,
            });
        }
    }

    pub(super) fn store_stack_array_elem(
        &mut self,
        arr_base: u16,
        index_reg: u16,
        stride: u16,
        src_slot: u16,
    ) {
        let slot_off = self.compute_stack_array_slot_off(index_reg, stride);
        for s in 0..stride.max(1) {
            let r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: src_slot + s,
                index_reg: 0,
                has_index: false,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: arr_base + s,
                index_reg: slot_off,
                has_index: true,
                src: r,
            });
        }
    }

    pub(super) fn clone_borrowed_str_slot(
        &mut self,
        src_base: u16,
        dest_base: u16,
        allow_zero_cap_alias: bool,
    ) -> u16 {
        if src_base == dest_base {
            return 0;
        }
        if allow_zero_cap_alias {
            let cap_r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: cap_r,
                base_slot: src_base + 3,
                index_reg: 0,
                has_index: false,
            });
            let l_static = self.alloc_label();
            let l_done = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: cap_r,
                target_label: l_static,
            });
            let len_r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: len_r,
                base_slot: src_base + 2,
                index_reg: 0,
                has_index: false,
            });
            let zero_r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zero_r, imm: 0 });
            MirEmitView {
                insts: &mut self.insts,
                next_reg: &mut self.next_reg,
                next_lbl: &mut self.next_lbl,
            }
            .emit_copy_str_range_to_dyn(
                StrSource::DynStringSlot(src_base),
                zero_r,
                len_r,
                dest_base,
            );
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_static));
            let _ = self.copy_agg_slots(src_base, dest_base, 4);
            self.insts.push(MirInst::Label(l_done));
            return len_r;
        }
        let len_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_r,
            base_slot: src_base + 2,
            index_reg: 0,
            has_index: false,
        });
        let zero_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero_r, imm: 0 });
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_copy_str_range_to_dyn(
            StrSource::DynStringSlot(src_base),
            zero_r,
            len_r,
            dest_base,
        );
        len_r
    }

    pub(super) fn copy_agg_with_str_clone(
        &mut self,
        src_base: u16,
        dst_base: u16,
        ty: TypeId,
        depth: usize,
    ) {
        if src_base == dst_base {
            return;
        }
        if depth == 0 {
            let slots = self.agg_type_slots(ty);
            let _ = self.copy_agg_slots(src_base, dst_base, slots);
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            let _ = self.clone_borrowed_str_slot(src_base, dst_base, true);
            return;
        }
        if depth >= 16 || !self.agg_contains_str_like(ty, depth) {
            return;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => {
                let fields: Vec<(u16, TypeId)> = self
                    .table
                    .structs
                    .get(sidx)
                    .map(|s| {
                        s.fields
                            .iter()
                            .filter(|f| self.agg_contains_str_like(f.ty, depth + 1))
                            .map(|f| (f.slot_index as u16, f.ty))
                            .collect()
                    })
                    .unwrap_or_default();
                for (foff, fty) in fields {
                    self.copy_agg_with_str_clone(src_base + foff, dst_base + foff, fty, depth + 1);
                }
            }
            TypeKind::Enum(eidx) => {
                let variants: Vec<(i32, Vec<(u16, TypeId)>)> = self
                    .table
                    .enums
                    .get(eidx)
                    .map(|edef| {
                        edef.variants
                            .iter()
                            .filter_map(|v| {
                                let mut off = 1u16;
                                let mut fields = Vec::new();
                                for &pty in &v.payload_types {
                                    let step = self.vec_elem_stride(pty);
                                    if self.agg_contains_str_like(pty, depth + 1) {
                                        fields.push((off, pty));
                                    }
                                    off = off.saturating_add(step);
                                }
                                if fields.is_empty() {
                                    None
                                } else {
                                    Some((v.discriminant, fields))
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if variants.is_empty() {
                    return;
                }
                let tag_r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: tag_r,
                    base_slot: src_base,
                    index_reg: 0,
                    has_index: false,
                });
                let done_lbl = self.alloc_label();
                for (discr, fields) in variants {
                    let next_lbl = self.alloc_label();
                    let exp_r = self.alloc_reg();
                    self.insts
                        .push(MirInst::LoadImm { dst: exp_r, imm: discr });
                    let eq_r = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Eq,
                        dst: eq_r,
                        lhs: tag_r,
                        rhs: exp_r,
                    });
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: eq_r,
                        target_label: next_lbl,
                    });
                    for (foff, fty) in fields {
                        self.copy_agg_with_str_clone(
                            src_base + foff,
                            dst_base + foff,
                            fty,
                            depth + 1,
                        );
                    }
                    self.insts.push(MirInst::Jump(done_lbl));
                    self.insts.push(MirInst::Label(next_lbl));
                }
                self.insts.push(MirInst::Label(done_lbl));
            }
            TypeKind::Array(elem, len) => {
                let stride = self.vec_elem_stride(elem);
                for i in 0..len {
                    let off = (i as u16).saturating_mul(stride);
                    self.copy_agg_with_str_clone(src_base + off, dst_base + off, elem, depth + 1);
                }
            }
            _ => {}
        }
    }
    pub(super) fn emit_zero_moved_agg(&mut self, base_slot: u16, ty: TypeId, depth: usize) {
        if depth >= 16 || ty.is_explicit_ref() {
            return;
        }
        if is_str_like_ty(ty) || matches!(ty.classify(), TypeKind::Vec(_)) {
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot }));
            return;
        }
        if matches!(ty.classify(), TypeKind::Map(_, _)) {
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot }));
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            for off in 4..6u16 {
                self.insts.push(MirInst::StackStore {
                    base_slot: base_slot + off,
                    index_reg: 0,
                    has_index: false,
                    src: zr,
                });
            }
            return;
        }
        if let TypeKind::Struct(sidx) = ty.classify() {
            let fields: Vec<(u16, TypeId)> = self
                .table
                .structs
                .get(sidx)
                .map(|s| {
                    s.fields
                        .iter()
                        .map(|f| (f.slot_index as u16, f.ty))
                        .collect()
                })
                .unwrap_or_default();
            for (foff, fty) in fields {
                self.emit_zero_moved_agg(base_slot + foff, fty, depth + 1);
            }
            return;
        }
        if let TypeKind::Array(elem, len) = ty.classify() {
            let stride = self.vec_elem_stride(elem);
            for i in 0..len {
                let off = (i as u16).saturating_mul(stride);
                self.emit_zero_moved_agg(base_slot + off, elem, depth + 1);
            }
            return;
        }
        if let TypeKind::Enum(eidx) = ty.classify() {
            let total = self
                .table
                .enums
                .get(eidx)
                .filter(|e| e.max_payload_slots > 0)
                .map(|e| e.total_slots as u16)
                .unwrap_or(0);
            if total > 0 {
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                for off in 0..total {
                    self.insts.push(MirInst::StackStore {
                        base_slot: base_slot + off,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                }
            }
        }
    }

    pub(super) fn mark_sym_moved_and_zero(
        &mut self,
        sym: SymbolId,
        src_base: u16,
        ty: TypeId,
    ) {
        if self.ref_agg_vars.contains(&sym)
            || self.drop_resource_for_var(sym, src_base, ty).is_none()
        {
            return;
        }
        let slots = self
            .agg_var_slots
            .get(&sym)
            .copied()
            .unwrap_or_else(|| self.agg_type_slots(ty));
        let moved = self
            .drop_tracker
            .move_out_slot_range(sym, src_base, src_base.saturating_add(slots));
        for entry in moved {
            if let Some(fslot) = entry.flag_slot {
                emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 0);
            }
        }
        if let Some(pty) = self.enum_payload_tys.get(&sym).copied() {
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: src_base,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
            self.emit_zero_moved_agg(src_base + 1, pty, 0);
            return;
        }
        self.emit_zero_moved_agg(src_base, ty, 0);
    }

    pub(super) fn mark_field_moved_and_zero(
        &mut self,
        root_sym: SymbolId,
        field_base: u16,
        field_ty: TypeId,
    ) {
        if self.ref_agg_vars.contains(&root_sym)
            || self.drop_resource_for_ty(field_base, field_ty).is_none()
        {
            return;
        }
        let field_slots = self.agg_type_slots(field_ty);
        let moved = self.drop_tracker.move_out_slot_range(
            root_sym,
            field_base,
            field_base.saturating_add(field_slots),
        );
        for entry in moved {
            if let Some(fslot) = entry.flag_slot {
                emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 0);
            }
        }
        let root_has_direct_drop = self
            .agg_vars
            .get(&root_sym)
            .and_then(|&(_, rty)| match rty.classify() {
                TypeKind::Struct(sidx) => Some(self.struct_has_direct_drop(sidx)),
                _ => None,
            })
            .unwrap_or(false);
        if !root_has_direct_drop {
            self.emit_zero_moved_agg(field_base, field_ty, 0);
        }
    }

    pub(super) fn push_stmt_temp_drop(
        &mut self,
        slot: u16,
        ty: TypeId,
        init_expr: Option<ExprId>,
    ) {
        let res_opt = self.drop_resource_for_ty(slot, ty).or_else(|| {
            init_expr.and_then(|eid| {
                self.infer_init_enum_payload_ty(eid).and_then(|pty| {
                    if self.drop_resource_for_ty(slot + 1, pty).is_some() {
                        Some(DropResource::OptionPayload {
                            tag_slot: slot,
                            payload_ty: pty,
                        })
                    } else {
                        None
                    }
                })
            })
        });
        if let Some(res) = res_opt {
            if self.stmt_temp_drop_frames.is_empty() {
                self.stmt_temp_drop_frames.push(Vec::new());
            }
            if let Some(top) = self.stmt_temp_drop_frames.last_mut() {
                top.push((slot, res));
            }
        }
    }

    pub(super) fn flush_top_stmt_temp_drops(&mut self) {
        let items: Vec<(u16, DropResource)> = self
            .stmt_temp_drop_frames
            .last_mut()
            .map(|top| top.drain(..).rev().collect())
            .unwrap_or_default();
        for (_slot, res) in items {
            self.emit_drop_resource(res, 0);
        }
    }

    pub(super) fn emit_drops_from(&mut self, depth: usize) {
        self.emit_drops_from_excluding(depth, None);
    }

    pub(super) fn emit_drops_from_excluding(&mut self, depth: usize, exclude_sym: Option<SymbolId>) {
        if depth == 0 {
            let pending: Vec<DropResource> = self
                .stmt_temp_drop_frames
                .iter()
                .rev()
                .flat_map(|frame| frame.iter().rev().map(|&(_, res)| res))
                .collect();
            for res in pending {
                self.emit_drop_resource(res, 0);
            }
        }
        let entries = self.drop_tracker.collect_from_depth(depth, exclude_sym);
        for entry in entries {
            self.emit_drop_entry(entry);
        }
    }

    pub(super) fn pop_drops(&mut self) {
        let entries = self.drop_tracker.pop_frame_entries();
        for entry in entries {
            self.emit_drop_entry(entry);
        }
    }

    pub(super) fn emit_drop_entry(&mut self, entry: DropEntry) {
        if let Some(fslot) = entry.flag_slot {
            let r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: fslot,
                index_reg: 0,
                has_index: false,
            });
            let skip_lbl = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: r,
                target_label: skip_lbl,
            });
            self.emit_drop_resource(entry.resource, 0);
            emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 0);
            self.insts.push(MirInst::Label(skip_lbl));
        } else {
            self.emit_drop_resource(entry.resource, 0);
        }
    }

    pub(super) fn emit_drop_resource(&mut self, resource: DropResource, depth: usize) {
        if depth >= 16 {
            return;
        }
        match resource {
            DropResource::PageBuffer { .. } => {
                emit_primitive_drop_resource(&mut self.insts, resource);
            }
            DropResource::HashMap {
                base_slot,
                key_is_string,
                key_owned_free,
                val_ty,
                val_stride: _,
                bucket_stride,
            } => {
                let key_stride: u16 = if key_is_string { 4 } else { 1 };
                let val_off: u16 = 2 + key_stride;
                let has_val_drop = self
                    .drop_resource_for_ty_depth(0, val_ty, depth + 1)
                    .is_some();
                if key_owned_free || has_val_drop {
                    let tmp_bucket = self.alloc_agg(bucket_stride.max(6));
                    let cap_r = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: cap_r,
                        base_slot: base_slot + 3,
                        index_reg: 0,
                        has_index: false,
                    });
                    let idx_r = self.alloc_reg();
                    let one_r = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: idx_r, imm: 0 });
                    self.insts.push(MirInst::LoadImm { dst: one_r, imm: 1 });
                    let lh = self.alloc_label();
                    let lx = self.alloc_label();
                    self.insts.push(MirInst::Label(lh));
                    let cond = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Lt,
                        dst: cond,
                        lhs: idx_r,
                        rhs: cap_r,
                    });
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cond,
                        target_label: lx,
                    });
                    self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                        dst_slot: tmp_bucket,
                        base_slot,
                        index_reg: idx_r,
                        stride_slots: bucket_stride,
                    }));
                    let st_r = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: st_r,
                        base_slot: tmp_bucket,
                        index_reg: 0,
                        has_index: false,
                    });
                    let is_occ = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Eq,
                        dst: is_occ,
                        lhs: st_r,
                        rhs: one_r,
                    });
                    let lskip = self.alloc_label();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: is_occ,
                        target_label: lskip,
                    });
                    if key_owned_free {
                        self.insts.push(MirInst::VecOp(MirVecOp::Free {
                            base_slot: tmp_bucket + 2,
                            elem_bytes: 1,
                        }));
                    }
                    if has_val_drop {
                        if let Some(val_res) =
                            self.drop_resource_for_ty_depth(tmp_bucket + val_off, val_ty, depth + 1)
                        {
                            self.emit_drop_resource(val_res, depth + 1);
                        }
                    }
                    self.insts.push(MirInst::Label(lskip));
                    let next_idx = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Add,
                        dst: next_idx,
                        lhs: idx_r,
                        rhs: one_r,
                    });
                    self.insts.push(MirInst::MoveReg {
                        dst: idx_r,
                        src: next_idx,
                    });
                    self.insts.push(MirInst::Jump(lh));
                    self.insts.push(MirInst::Label(lx));
                }
                self.insts.push(MirInst::VecOp(MirVecOp::Free {
                    base_slot,
                    elem_bytes: (bucket_stride.max(1)) * 4,
                }));
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                for off in 4..6u16 {
                    self.insts.push(MirInst::StackStore {
                        base_slot: base_slot + off,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                }
            }
            DropResource::VecWithDrop {
                base_slot,
                elem_ty,
                elem_stride,
            } => {
                self.emit_drop_vec_elements(base_slot, elem_ty, elem_stride, depth);
                self.insts.push(MirInst::VecOp(MirVecOp::Free {
                    base_slot,
                    elem_bytes: elem_stride.max(1) * 4,
                }));
            }
            DropResource::UserDrop {
                base_slot,
                drop_fn_sym,
                struct_idx,
            } => {
                if !self.active_drop_slots.contains(&(base_slot, struct_idx)) {
                    let resolved = self
                        .resolve_ast_callee(drop_fn_sym)
                        .or_else(|| self.resolve_drop_fn_for_struct(struct_idx));
                    if self.inline_ret_stack.len() < 8 {
                        if let Some((ctable, cprefix, drop_fn)) = resolved {
                            self.active_drop_slots.insert((base_slot, struct_idx));
                            let struct_ty = TypeId::struct_type(struct_idx as u32);
                            let _ = (self.inline_drop_cb)(
                                self,
                                ctable,
                                cprefix,
                                drop_fn,
                                vec![InlineBoundParam::Agg(base_slot, struct_ty, true, None, Vec::new())],
                                None,
                            );
                            self.active_drop_slots.remove(&(base_slot, struct_idx));
                        }
                    } else if let Some((ctable, cprefix, drop_fn)) = resolved {
                        let raw_name = ctable.symbols.resolve(drop_fn.name);
                        let callee_sym_name = match cprefix {
                            Some(pfx) if !pfx.is_empty() => format!("{}::{}", pfx, raw_name),
                            _ => raw_name.to_string(),
                        };
                        let callee_idx = self.intern_callee(&callee_sym_name);
                        let dst = self.alloc_reg();
                        let mut args = [0u16; MAX_CALL_ARGS];
                        args[0] = base_slot;
                        self.insts.push(MirInst::Call {
                            dst,
                            callee_idx,
                            args,
                            arg_count: 1,
                            ptr_arg_mask: 1,
                            deref_arg_mask: 0,
                        });
                    }
                }
                self.emit_struct_fields_drop(base_slot, struct_idx, depth);
            }
            DropResource::StructFields {
                base_slot,
                struct_idx,
            } => {
                self.emit_struct_fields_drop(base_slot, struct_idx, depth);
            }
            DropResource::OptionPayload {
                tag_slot,
                payload_ty,
            } => {
                if let Some(pres) =
                    self.drop_resource_for_ty_depth(tag_slot + 1, payload_ty, depth + 1)
                {
                    let tag_r = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: tag_r,
                        base_slot: tag_slot,
                        index_reg: 0,
                        has_index: false,
                    });
                    let lskip = self.alloc_label();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: tag_r,
                        target_label: lskip,
                    });
                    self.emit_drop_resource(pres, depth + 1);
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: tag_slot,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                    self.insts.push(MirInst::Label(lskip));
                }
            }
            DropResource::EnumVariants {
                tag_slot,
                enum_idx,
            } => {
                let Some(edef) = self.table.enums.get(enum_idx) else {
                    return;
                };
                let mut droppable_variants: Vec<(i32, Vec<(u16, TypeId)>)> = Vec::new();
                for v in &edef.variants {
                    let mut off = 1u16;
                    let mut fields = Vec::new();
                    for &pty in &v.payload_types {
                        let fslots = self.vec_elem_stride(pty);
                        if self.drop_resource_for_ty_depth(0, pty, depth + 1).is_some() {
                            fields.push((off, pty));
                        }
                        off = off.saturating_add(fslots);
                    }
                    if !fields.is_empty() {
                        droppable_variants.push((v.discriminant, fields));
                    }
                }
                if droppable_variants.is_empty() {
                    return;
                }
                let tag_r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: tag_r,
                    base_slot: tag_slot,
                    index_reg: 0,
                    has_index: false,
                });
                let done_lbl = self.alloc_label();
                for (discr, fields) in droppable_variants {
                    let next_lbl = self.alloc_label();
                    let exp_r = self.alloc_reg();
                    self.insts
                        .push(MirInst::LoadImm { dst: exp_r, imm: discr });
                    let eq_r = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Eq,
                        dst: eq_r,
                        lhs: tag_r,
                        rhs: exp_r,
                    });
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: eq_r,
                        target_label: next_lbl,
                    });
                    for (foff, fty) in fields {
                        if let Some(fres) =
                            self.drop_resource_for_ty_depth(tag_slot + foff, fty, depth + 1)
                        {
                            self.emit_drop_resource(fres, depth + 1);
                        }
                    }
                    self.insts.push(MirInst::Jump(done_lbl));
                    self.insts.push(MirInst::Label(next_lbl));
                }
                self.insts.push(MirInst::Label(done_lbl));
            }
            DropResource::ArrayElems {
                base_slot,
                len,
                elem_ty,
                elem_stride,
            } => {
                let stride = elem_stride.max(1);
                for i in 0..len {
                    let slot = base_slot.saturating_add(i.saturating_mul(stride));
                    if let Some(elem_res) =
                        self.drop_resource_for_ty_depth(slot, elem_ty, depth + 1)
                    {
                        self.emit_drop_resource(elem_res, depth + 1);
                    }
                }
            }
        }
    }

    pub(super) fn emit_drop_vec_elements(
        &mut self,
        base_slot: u16,
        elem_ty: TypeId,
        elem_stride: u16,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let len_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_r,
            base_slot: base_slot + 2,
            index_reg: 0,
            has_index: false,
        });
        let zero_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero_r, imm: 0 });
        let one_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one_r, imm: 1 });
        let l_head = self.alloc_label();
        let l_done = self.alloc_label();
        let has_elems = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Gt,
            dst: has_elems,
            lhs: len_r,
            rhs: zero_r,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: has_elems,
            target_label: l_done,
        });
        let idx_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: idx_r, imm: 0 });
        let stride = elem_stride.max(1);
        let tmp_elem = self.alloc_agg(stride);
        self.insts.push(MirInst::Label(l_head));
        let cond_r = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: cond_r,
            lhs: idx_r,
            rhs: len_r,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond_r,
            target_label: l_done,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_elem,
            base_slot,
            index_reg: idx_r,
            stride_slots: stride,
        }));
        if let Some(elem_res) = self.drop_resource_for_ty_depth(tmp_elem, elem_ty, depth + 1) {
            self.emit_drop_resource(elem_res, depth + 1);
        }
        let next_idx = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: next_idx,
            lhs: idx_r,
            rhs: one_r,
        });
        self.insts.push(MirInst::MoveReg {
            dst: idx_r,
            src: next_idx,
        });
        self.insts.push(MirInst::Jump(l_head));
        self.insts.push(MirInst::Label(l_done));
    }

    #[inline]
    pub(super) fn struct_field_skips_drop(&self, sidx: usize, fi: usize, fty: TypeId) -> bool {
        let bor = self.table.struct_field_borrow(sidx, fi);
        bor.is_some()
            && !(bor == Some(BorrowKind::Shared)
                && is_str_like_ty(fty)
                && fty != TypeId::STRING)
    }

    pub(super) fn emit_struct_fields_drop(
        &mut self,
        base_slot: u16,
        struct_idx: usize,
        depth: usize,
    ) {
        let Some(sdef) = self.table.structs.get(struct_idx) else {
            return;
        };
        let fields: Vec<(u16, TypeId)> = sdef
            .fields
            .iter()
            .enumerate()
            .filter(|&(fi, f)| !self.struct_field_skips_drop(struct_idx, fi, f.ty))
            .map(|(_, f)| (f.slot_index as u16, f.ty))
            .collect();
        for (fslot, fty) in fields {
            if let Some(fres) = self.drop_resource_for_ty_depth(base_slot + fslot, fty, depth + 1)
            {
                self.emit_drop_resource(fres, depth + 1);
            }
        }
    }

    pub(super) fn is_placeholder_enum_ty(&self, ty: TypeId) -> bool {
        if let TypeKind::Enum(eidx) = ty.classify() {
            if let Some(edef) = self.table.enums.get(eidx) {
                let ename = self.table.symbols.resolve(edef.name);
                return ename == "Option" || ename == "Result";
            }
        }
        false
    }

    pub(super) fn is_expr_var_copy_mir(&self, sym: SymbolId, sty: TypeId) -> bool {
        if self.is_placeholder_enum_ty(sty) {
            if let Some(&pty) = self.enum_payload_tys.get(&sym) {
                return self.is_type_copy_mir(pty);
            }
        }
        self.is_type_copy_mir(sty)
    }

    pub(super) fn resolve_var_effective_agg(
        &self,
        sym: SymbolId,
        src_ty: TypeId,
        target_ty: TypeId,
    ) -> (u16, TypeId, Option<TypeId>, bool) {
        let sym_slots = self
            .agg_var_slots
            .get(&sym)
            .copied()
            .unwrap_or_else(|| self.agg_type_slots(src_ty));
        let payload_ty_opt = self.enum_payload_tys.get(&sym).copied();
        let target_slots = if target_ty != TypeId::UNKNOWN && self.is_agg_ty(target_ty) {
            self.agg_type_slots(target_ty)
        } else {
            0
        };
        let payload_slots = payload_ty_opt
            .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
            .unwrap_or(0);
        let actual_slots = sym_slots
            .max(self.agg_type_slots(src_ty))
            .max(target_slots)
            .max(payload_slots)
            .max(1);
        if self.is_placeholder_enum_ty(src_ty) {
            if !self.is_placeholder_enum_ty(target_ty)
                && matches!(target_ty.classify(), TypeKind::Enum(_))
            {
                return (actual_slots, target_ty, None, self.is_type_copy_mir(target_ty));
            }
            if let Some(pty) = payload_ty_opt {
                return (actual_slots, src_ty, Some(pty), self.is_type_copy_mir(pty));
            }
        }
        (actual_slots, src_ty, None, self.is_type_copy_mir(src_ty))
    }

    pub(super) fn copy_placeholder_or_agg_with_str_clone(
        &mut self,
        src_base: u16,
        dst_base: u16,
        slots: u16,
        copy_ty: TypeId,
        placeholder_pty: Option<TypeId>,
    ) {
        if let Some(pty) = placeholder_pty {
            let _ = self.copy_agg_slots(src_base, dst_base, slots);
            if self.agg_contains_str_like(pty, 0) {
                let tag_r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: tag_r,
                    base_slot: src_base,
                    index_reg: 0,
                    has_index: false,
                });
                let lskip = self.alloc_label();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: tag_r,
                    target_label: lskip,
                });
                self.copy_agg_with_str_clone(src_base + 1, dst_base + 1, pty, 0);
                self.insts.push(MirInst::Label(lskip));
            }
            return;
        }
        if slots > self.agg_type_slots(copy_ty) {
            let _ = self.copy_agg_slots(src_base, dst_base, slots);
        }
        self.copy_agg_with_str_clone(src_base, dst_base, copy_ty, 0);
    }

    pub(in super::super) fn count_var_drop_entries(&self, ty: TypeId, depth: usize) -> usize {
        if depth >= 16 {
            return 0;
        }
        match self.drop_resource_for_ty_depth(0, ty, depth) {
            Some(DropResource::StructFields { struct_idx, .. }) => self
                .table
                .structs
                .get(struct_idx)
                .map(|s| {
                    s.fields
                        .iter()
                        .enumerate()
                        .filter(|&(fi, f)| !self.struct_field_skips_drop(struct_idx, fi, f.ty))
                        .map(|(_, f)| self.count_var_drop_entries(f.ty, depth + 1))
                        .sum()
                })
                .unwrap_or(0),
            Some(_) => 1,
            None => 0,
        }
    }

    pub(in super::super) fn register_var_drops_depth(
        &mut self,
        sym: SymbolId,
        slot: u16,
        rel_off: u16,
        ty: TypeId,
        depth: usize,
    ) {
        if depth >= 16 || (depth > 0 && self.borrowed_struct_fields.contains(&(sym, rel_off, ty))) {
            return;
        }
        let Some(res) = self.drop_resource_for_ty_depth(slot, ty, depth) else {
            return;
        };
        let target_depth = self
            .var_scope_depths
            .get(&sym)
            .copied()
            .unwrap_or_else(|| self.drop_tracker.depth().saturating_sub(1));
        match res {
            DropResource::StructFields { struct_idx, .. } => {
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
                    self.register_var_drops_depth(
                        sym,
                        slot + foff,
                        rel_off + foff,
                        fty,
                        depth + 1,
                    );
                }
            }
            DropResource::UserDrop { struct_idx, .. } => {
                let span = self
                    .table
                    .structs
                    .get(struct_idx)
                    .map(|s| s.total_slots as u16)
                    .unwrap_or(1);
                let key = (sym, slot, rel_off);
                let fslot = if let Some(&existing) = self.var_drop_flags.get(&key) {
                    existing
                } else {
                    let s = self.alloc_agg(1);
                    self.var_drop_flags.insert(key, s);
                    s
                };
                emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 1);
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, span, Some(fslot));
            }
            DropResource::PageBuffer { .. } | DropResource::VecWithDrop { .. } => {
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, 4, None);
            }
            DropResource::HashMap { .. } => {
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, 6, None);
            }
            DropResource::OptionPayload { payload_ty, .. } => {
                let span = 1u16.saturating_add(self.vec_elem_stride(payload_ty));
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, span, None);
            }
            DropResource::EnumVariants { enum_idx, .. } => {
                let span = self
                    .table
                    .enums
                    .get(enum_idx)
                    .map(|e| e.total_slots as u16)
                    .unwrap_or(2);
                let key = (sym, slot, rel_off);
                let fslot = if let Some(&existing) = self.var_drop_flags.get(&key) {
                    existing
                } else {
                    let s = self.alloc_agg(1);
                    self.var_drop_flags.insert(key, s);
                    s
                };
                emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 1);
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, span, Some(fslot));
            }
            DropResource::ArrayElems {
                len,
                elem_ty,
                elem_stride,
                ..
            } => {
                if self.borrowed_struct_fields.iter().any(|&(s, _, _)| s == sym) {
                    let stride = elem_stride.max(1);
                    for i in (0..len).rev() {
                        let eoff = i.saturating_mul(stride);
                        self.register_var_drops_depth(
                            sym,
                            slot.saturating_add(eoff),
                            rel_off.saturating_add(eoff),
                            elem_ty,
                            depth + 1,
                        );
                    }
                } else {
                    let span = len.max(1).saturating_mul(elem_stride.max(1));
                    self.drop_tracker
                        .register_at_depth(target_depth, sym, res, span, None);
                }
            }
        }
    }

    pub(in super::super) fn drop_resource_for_ty(&self, base_slot: u16, ty: TypeId) -> Option<DropResource> {
        self.drop_resource_for_ty_depth(base_slot, ty, 0)
    }

    pub(in super::super) fn drop_resource_for_ty_depth(
        &self,
        base_slot: u16,
        ty: TypeId,
        depth: usize,
    ) -> Option<DropResource> {
        if depth >= 16 || ty.is_explicit_ref() {
            return None;
        }
        if is_str_like_ty(ty) {
            return Some(DropResource::PageBuffer {
                base_slot,
                elem_bytes: 1,
            });
        }
        if let TypeKind::Vec(elem_ty) = ty.classify() {
            if elem_ty == TypeId::U8 {
                return Some(DropResource::PageBuffer {
                    base_slot,
                    elem_bytes: 1,
                });
            }
            let stride = self.vec_elem_stride(elem_ty);
            if self.drop_resource_for_ty_depth(0, elem_ty, depth + 1).is_some() {
                return Some(DropResource::VecWithDrop {
                    base_slot,
                    elem_ty,
                    elem_stride: stride,
                });
            }
            return Some(DropResource::PageBuffer {
                base_slot,
                elem_bytes: stride * 4,
            });
        }
        if let TypeKind::Map(k_ty, v_ty) = ty.classify() {
            let key_is_string = is_str_like_ty(k_ty);
            let key_owned_free = !k_ty.is_explicit_ref() && key_is_string;
            let ks = if key_is_string { 4 } else { 1 };
            let vs = self.vec_elem_stride(v_ty);
            return Some(DropResource::HashMap {
                base_slot,
                key_is_string,
                key_owned_free,
                val_ty: v_ty,
                val_stride: vs,
                bucket_stride: 2 + ks + vs,
            });
        }
        if let TypeKind::Array(elem_ty, len) = ty.classify() {
            if self.drop_resource_for_ty_depth(0, elem_ty, depth + 1).is_some() {
                return Some(DropResource::ArrayElems {
                    base_slot,
                    len: len as u16,
                    elem_ty,
                    elem_stride: self.vec_elem_stride(elem_ty),
                });
            }
            return None;
        }
        if let TypeKind::Struct(sidx) = ty.classify() {
            let sdef = self.table.structs.get(sidx)?;
            if self.struct_has_direct_drop(sidx) {
                if let Some((_, _, drop_fn)) = self.resolve_drop_fn_for_struct(sidx) {
                    return Some(DropResource::UserDrop {
                        base_slot,
                        drop_fn_sym: drop_fn.name,
                        struct_idx: sidx,
                    });
                }
            }
            let has_droppable_field = sdef.fields.iter().enumerate().any(|(fi, f)| {
                !self.struct_field_skips_drop(sidx, fi, f.ty)
                    && self
                        .drop_resource_for_ty_depth(
                            base_slot + f.slot_index as u16,
                            f.ty,
                            depth + 1,
                        )
                        .is_some()
            });
            if has_droppable_field {
                return Some(DropResource::StructFields {
                    base_slot,
                    struct_idx: sidx,
                });
            }
        }
        if let TypeKind::Enum(eidx) = ty.classify() {
            let edef = self.table.enums.get(eidx)?;
            let has_droppable_payload = edef.variants.iter().any(|v| {
                v.payload_types
                    .iter()
                    .any(|&pty| self.drop_resource_for_ty_depth(0, pty, depth + 1).is_some())
            });
            if has_droppable_payload {
                return Some(DropResource::EnumVariants {
                    tag_slot: base_slot,
                    enum_idx: eidx,
                });
            }
        }
        None
    }

    pub(super) fn register_var_drops_with_flags(
        &mut self,
        sym: SymbolId,
        base_slot: u16,
        ty: TypeId,
    ) {
        if self.drop_resource_for_ty(base_slot, ty).is_none() {
            if let Some(pty) = self.enum_payload_tys.get(&sym).copied() {
                if self.drop_resource_for_ty(base_slot + 1, pty).is_some() {
                    let span = 1u16.saturating_add(self.vec_elem_stride(pty));
                    self.drop_tracker.register(
                        sym,
                        DropResource::OptionPayload {
                            tag_slot: base_slot,
                            payload_ty: pty,
                        },
                        span,
                        None,
                    );
                    return;
                }
            }
        }
        self.register_var_drops_depth(sym, base_slot, 0, ty, 0);
    }

    pub(super) fn drop_resource_for_var(
        &self,
        sym: SymbolId,
        base_slot: u16,
        ty: TypeId,
    ) -> Option<DropResource> {
        if let Some(res) = self.drop_resource_for_ty(base_slot, ty) {
            return Some(res);
        }
        if let Some(&pty) = self.enum_payload_tys.get(&sym) {
            if self.drop_resource_for_ty(base_slot + 1, pty).is_some() {
                return Some(DropResource::OptionPayload {
                    tag_slot: base_slot,
                    payload_ty: pty,
                });
            }
        }
        None
    }

    pub(super) fn collect_borrowed_struct_fields(
        &self,
        expr_id: ExprId,
        base_off: u16,
        target_sym: SymbolId,
        out: &mut HashSet<(SymbolId, u16, TypeId)>,
        depth: usize,
    ) {
        if expr_id == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                if let Some((sidx, sdef)) = self.find_struct_by_name(struct_name) {
                    let items = self.table.pod.expr_list(list_start, list_len);
                    for (fi, &arg_e) in items.iter().enumerate() {
                        if let Some(fdef) = sdef.fields.get(fi) {
                            let foff = base_off + fdef.slot_index as u16;
                            let decl_bor = self.table.struct_field_borrow(sidx, fi).is_some();
                            if !self.is_type_copy_mir(fdef.ty)
                                && (decl_bor || self.infer_expr_is_borrowed_agg(arg_e))
                            {
                                out.insert((target_sym, foff, fdef.ty));
                            } else {
                                self.collect_borrowed_struct_fields(
                                    arg_e,
                                    foff,
                                    target_sym,
                                    out,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
            }
            ExprView::Var(src_sym) => {
                for &(s, off, fty) in &self.borrowed_struct_fields {
                    if s == src_sym {
                        out.insert((target_sym, base_off + off, fty));
                    }
                }
            }
            ExprView::FieldAccess { .. } => {
                if let Some((root_sym, root_off)) = resolve_agg_root_and_rel_offset(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    expr_id,
                ) {
                    let span = self
                        .infer_expr_agg_info(expr_id)
                        .map(|(_, s)| s)
                        .unwrap_or(u16::MAX);
                    for &(s, off, fty) in &self.borrowed_struct_fields {
                        if s == root_sym && off >= root_off && off < root_off.saturating_add(span)
                        {
                            out.insert((target_sym, base_off + (off - root_off), fty));
                        }
                    }
                }
            }
            ExprView::Deref(inner) => {
                self.collect_borrowed_struct_fields(inner, base_off, target_sym, out, depth + 1);
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.collect_borrowed_struct_fields(then_expr, base_off, target_sym, out, depth + 1);
                if has_else && else_expr != ExprId::NONE {
                    self.collect_borrowed_struct_fields(
                        else_expr,
                        base_off,
                        target_sym,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                for arm in self.table.pod.match_arms(arm_start, arm_count) {
                    self.collect_borrowed_struct_fields(
                        arm.body,
                        base_off,
                        target_sym,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
                let mut resolve_expr = tail;
                for off in (0..stmt_len as usize).rev() {
                    if let Some((ExprView::Var(tsym), _)) = self.table.pod.expr_node(resolve_expr) {
                        if let Some((stmt, _)) =
                            self.table.pod.stmt_node(StmtId(stmt_start + off as u32))
                        {
                            match stmt {
                                StmtView::Let { name, init, .. } if name == tsym => {
                                    resolve_expr = init;
                                }
                                StmtView::Move { source, dest } if dest == tsym => {
                                    resolve_expr = ExprId::NONE;
                                    for &(s, foff, fty) in &self.borrowed_struct_fields {
                                        if s == source {
                                            out.insert((target_sym, base_off + foff, fty));
                                        }
                                    }
                                    break;
                                }
                                _ => {}
                            }
                        }
                    } else {
                        break;
                    }
                }
                if resolve_expr != ExprId::NONE {
                    self.collect_borrowed_struct_fields(
                        resolve_expr,
                        base_off,
                        target_sym,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                if let Some((aty, _)) = self.infer_expr_agg_info(expr_id) {
                    if let TypeKind::Array(elem_ty, _) = aty.classify() {
                        let stride = self.vec_elem_stride(elem_ty);
                        let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                        for (i, eid) in items.into_iter().enumerate() {
                            let elem_off =
                                base_off.saturating_add((i as u16).saturating_mul(stride));
                            if !self.is_type_copy_mir(elem_ty)
                                && (elem_ty.is_explicit_ref()
                                    || self.infer_expr_is_borrowed_agg(eid))
                            {
                                out.insert((target_sym, elem_off, elem_ty));
                            } else {
                                self.collect_borrowed_struct_fields(
                                    eid,
                                    elem_off,
                                    target_sym,
                                    out,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
