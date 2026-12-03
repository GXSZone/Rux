//! RAII aggregate, struct-field, container, enum-variant, and user-drop emission
//! methods for [super::super::super::fn_ctx::FnLowerer].

mod scope;
mod smart_drop;
mod std_drop;

use crate::core::cold_meta::CaptureMode;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{is_str_like_ty, resolve_tuple_layout};
use crate::mir::b2_meta::resolve_closure_env_struct;
use crate::mir::drop_lower::{
    emit_primitive_drop_resource, emit_set_drop_flag, DropEntry, DropResource,
};
use crate::mir::fn_ctx::{FnLowerer, InlineBoundParam};
use crate::mir::ir::{CallArgEntry, MirInst, MirVecOp};
use crate::mir::rt::{RtEmitOp, StrSource};

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn compute_stack_array_slot_off(&mut self, index_reg: u16, stride: u16) -> u16 {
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
            self.emit_rt(RtEmitOp::CopyStrRangeToDyn {
                src: StrSource::DynStringSlot(src_base),
                start_reg: zero_r,
                end_reg: len_r,
                dest_slot: dest_base,
            });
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
        self.emit_rt(RtEmitOp::CopyStrRangeToDyn {
            src: StrSource::DynStringSlot(src_base),
            start_reg: zero_r,
            end_reg: len_r,
            dest_slot: dest_base,
        });
        len_r
    }

    pub(super) fn copy_agg_with_str_clone(
        &mut self,
        src_base: u16,
        dst_base: u16,
        ty: TypeId,
        depth: usize,
    ) {
        let ty = self.resolve_mir_ty(ty);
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
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(layout) = resolve_tuple_layout(self.table, self.all_modules, tidx, depth) {
                for elem in layout.elems {
                    if self.agg_contains_str_like(elem.ty, depth + 1) {
                        self.copy_agg_with_str_clone(
                            src_base + elem.slot_index,
                            dst_base + elem.slot_index,
                            elem.ty,
                            depth + 1,
                        );
                    }
                }
            }
            return;
        }
        if let Some(cidx) = ty.closure_idx() {
            if let Some((_, sidx, _)) =
                resolve_closure_env_struct(self.table, self.all_modules, cidx)
            {
                self.copy_agg_with_str_clone(
                    src_base,
                    dst_base,
                    TypeId::struct_type(sidx as u32),
                    depth,
                );
            }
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
        let ty = self.resolve_mir_ty(ty);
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
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(layout) = resolve_tuple_layout(self.table, self.all_modules, tidx, depth) {
                for elem in layout.elems {
                    self.emit_zero_moved_agg(base_slot + elem.slot_index, elem.ty, depth + 1);
                }
            }
            return;
        }
        if let Some(cidx) = ty.closure_idx() {
            if let Some((_, sidx, _)) =
                resolve_closure_env_struct(self.table, self.all_modules, cidx)
            {
                self.emit_zero_moved_agg(base_slot, TypeId::struct_type(sidx as u32), depth);
            }
            return;
        }
        if let Some(midx) = ty.future_sm_idx() {
            let done_r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: done_r, imm: -1 });
            self.insts.push(MirInst::StackStore { base_slot, index_reg: 0, has_index: false, src: done_r });
            let _ = midx;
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
            self.emit_unwind_pop_entry(entry);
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
            self.emit_unwind_pop_entry(entry);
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
        self.emit_unwind_pop_entry(entry);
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
                        let entry = CallArgEntry::new(
                            base_slot,
                            CallArgEntry::IS_PTR,
                            CallArgEntry::KIND_PTR,
                        );
                        self.emit_call_with_entries(dst, callee_idx, &[entry], 0);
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
            DropResource::TupleElems {
                base_slot,
                tuple_idx,
            } => {
                if let Some(layout) =
                    resolve_tuple_layout(self.table, self.all_modules, tuple_idx, depth)
                {
                    for elem in layout.elems.into_iter().rev() {
                        if !elem.ty.is_explicit_ref() {
                            if let Some(eres) = self.drop_resource_for_ty_depth(
                                base_slot.saturating_add(elem.slot_index),
                                elem.ty,
                                depth + 1,
                            ) {
                                self.emit_drop_resource(eres, depth + 1);
                            }
                        }
                    }
                }
            }
            DropResource::AsyncState {
                base_slot,
                machine_idx,
            } => {
                self.emit_drop_async_state(base_slot, machine_idx, depth);
            }
            DropResource::StdSmartPtr {
                base_slot,
                kind,
                inner_ty,
                ..
            } => {
                self.emit_std_smart_ptr_drop(base_slot, kind, inner_ty);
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
        let closure_borrowed = self.table.structs.get(sidx).is_some_and(|sd| {
            for cidx in 0u32.. {
                let Some(cm) = self.table.cold.closure_meta(cidx) else {
                    break;
                };
                if (cm.env_struct_idx == Some(sidx) || cm.env_struct_name == sd.name)
                    && cm
                        .captures
                        .get(fi)
                        .is_some_and(|c| c.mode != CaptureMode::ByMove)
                {
                    return true;
                }
            }
            false
        });
        if closure_borrowed {
            return !(is_str_like_ty(fty) && fty != TypeId::STRING);
        }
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

}
