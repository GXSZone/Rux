//! Drop-scope registration and borrowed-field collection helpers
//! for [super::super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{is_str_like_ty, resolve_agg_root_and_rel_offset};
use crate::mir::agg_help::resolve_tuple_layout;
use crate::mir::b2_meta::{
    closure_capture_is_borrowed, find_async_machine_by_struct_idx, find_async_machine_meta,
    is_async_internal_field_name, resolve_async_state_struct, resolve_closure_env_struct,
};
use crate::mir::drop_lower::{emit_set_drop_flag, DropResource};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirInst, MirVecOp};
use std::collections::HashSet;

impl<'a> FnLowerer<'a> {
    pub(in crate::mir) fn count_var_drop_entries(&self, ty: TypeId, depth: usize) -> usize {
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
            Some(DropResource::TupleElems { tuple_idx, .. }) => {
                resolve_tuple_layout(self.table, self.all_modules, tuple_idx, 0)
                    .map(|l| {
                        l.elems
                            .iter()
                            .filter(|e| !e.ty.is_explicit_ref())
                            .map(|e| self.count_var_drop_entries(e.ty, depth + 1))
                            .sum()
                    })
                    .unwrap_or(0)
            }
            Some(_) => 1,
            None => 0,
        }
    }

    pub(in crate::mir) fn register_var_drops_depth(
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
                let tok_slot = self.emit_unwind_push_for_drop(res);
                self.drop_tracker.register_at_depth_with_unwind(
                    target_depth,
                    sym,
                    res,
                    span,
                    Some(fslot),
                    tok_slot,
                );
            }
            DropResource::StdSmartPtr { .. } => {
                let tok_slot = self.emit_unwind_push_for_drop(res);
                self.drop_tracker.register_at_depth_with_unwind(
                    target_depth,
                    sym,
                    res,
                    2,
                    None,
                    tok_slot,
                );
            }
            DropResource::PageBuffer { .. } => {
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, 4, None);
            }
            DropResource::VecWithDrop {
                base_slot,
                elem_stride,
                ..
            } => {
                let sname = self.table.symbols.resolve(sym);
                let effective = if sname.starts_with("__for_owned_v") || sname.starts_with("for_owned_v") {
                    DropResource::PageBuffer {
                        base_slot,
                        elem_bytes: elem_stride.max(1) * 4,
                    }
                } else {
                    res
                };
                self.drop_tracker
                    .register_at_depth(target_depth, sym, effective, 4, None);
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
                let tok_slot = self.emit_unwind_push_for_drop(res);
                self.drop_tracker.register_at_depth_with_unwind(
                    target_depth,
                    sym,
                    res,
                    span,
                    Some(fslot),
                    tok_slot,
                );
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
            DropResource::TupleElems { tuple_idx, .. } => {
                if let Some(layout) =
                    resolve_tuple_layout(self.table, self.all_modules, tuple_idx, 0)
                {
                    for elem in layout.elems.iter().rev() {
                        if !elem.ty.is_explicit_ref() {
                            self.register_var_drops_depth(
                                sym,
                                slot.saturating_add(elem.slot_index),
                                rel_off.saturating_add(elem.slot_index),
                                elem.ty,
                                depth + 1,
                            );
                        }
                    }
                }
            }
            DropResource::AsyncState { machine_idx, .. } => {
                let span = self
                    .async_state_struct_for_ty(machine_idx)
                    .map(|(_, _, s)| s.total_slots.max(1) as u16)
                    .unwrap_or(2);
                self.drop_tracker
                    .register_at_depth(target_depth, sym, res, span, None);
            }
        }
    }

    pub(in crate::mir) fn drop_resource_for_ty(&self, base_slot: u16, ty: TypeId) -> Option<DropResource> {
        self.drop_resource_for_ty_depth(base_slot, ty, 0)
    }

    pub(in crate::mir) fn drop_resource_for_ty_depth(
        &self,
        base_slot: u16,
        ty: TypeId,
        depth: usize,
    ) -> Option<DropResource> {
        let mut seen_structs = Vec::new();
        let mut seen_enums = Vec::new();
        self.drop_resource_for_ty_inner(base_slot, ty, depth, &mut seen_structs, &mut seen_enums)
    }

    fn drop_resource_for_ty_inner(
        &self,
        base_slot: u16,
        ty: TypeId,
        depth: usize,
        seen_structs: &mut Vec<usize>,
        seen_enums: &mut Vec<usize>,
    ) -> Option<DropResource> {
        let ty = self.resolve_mir_ty(ty);
        if depth >= 16 || ty.is_explicit_ref() {
            return None;
        }
        if is_str_like_ty(ty) {
            return Some(DropResource::PageBuffer {
                base_slot,
                elem_bytes: 1,
            });
        }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(layout) = resolve_tuple_layout(self.table, self.all_modules, tidx, depth) {
                let has_droppable = layout.elems.iter().any(|e| {
                    !e.ty.is_explicit_ref()
                        && self
                            .drop_resource_for_ty_inner(
                                base_slot + e.slot_index,
                                e.ty,
                                depth + 1,
                                seen_structs,
                                seen_enums,
                            )
                            .is_some()
                });
                if has_droppable {
                    return Some(DropResource::TupleElems {
                        base_slot,
                        tuple_idx: tidx,
                    });
                }
            }
            return None;
        }
        if let Some(cidx) = ty.closure_idx() {
            if let Some((_, sidx, sdef)) =
                resolve_closure_env_struct(self.table, self.all_modules, cidx)
            {
                let has_droppable = sdef.fields.iter().enumerate().any(|(fi, f)| {
                    !closure_capture_is_borrowed(self.table, cidx, fi)
                        && !self.struct_field_skips_drop(sidx, fi, f.ty)
                        && self
                            .drop_resource_for_ty_inner(
                                base_slot + f.slot_index as u16,
                                f.ty,
                                depth + 1,
                                seen_structs,
                                seen_enums,
                            )
                            .is_some()
                });
                if has_droppable {
                    return Some(DropResource::StructFields {
                        base_slot,
                        struct_idx: sidx,
                    });
                }
            }
            return None;
        }
        if let Some(midx) = ty.future_sm_idx() {
            return self.async_state_drop_resource(base_slot, midx, depth);
        }
        if let TypeKind::Vec(elem_ty) = ty.classify() {
            if elem_ty == TypeId::U8 {
                return Some(DropResource::PageBuffer {
                    base_slot,
                    elem_bytes: 1,
                });
            }
            let stride = self.vec_elem_stride(elem_ty);
            if self
                .drop_resource_for_ty_inner(0, elem_ty, depth + 1, seen_structs, seen_enums)
                .is_some()
            {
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
            if self
                .drop_resource_for_ty_inner(0, elem_ty, depth + 1, seen_structs, seen_enums)
                .is_some()
            {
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
            if let Some(midx) = self.find_async_machine_by_struct(sidx) {
                return self.async_state_drop_resource(base_slot, midx, depth);
            }
            let sdef = self.table.structs.get(sidx)?;
            if let Some(sp_res) = self.std_smart_ptr_drop_resource(base_slot, sidx) {
                if matches!(
                    sp_res,
                    DropResource::StdSmartPtr { kind: crate::mir::drop_lower::StdSmartPtrKind::Box, inner_ty, .. }
                        if inner_ty.is_dyn_trait()
                ) {
                    return Some(sp_res);
                }
            }
            if self.struct_has_direct_drop(sidx) {
                if let Some((_, _, drop_fn)) = self.resolve_drop_fn_for_struct(sidx) {
                    return Some(DropResource::UserDrop {
                        base_slot,
                        drop_fn_sym: drop_fn.name,
                        struct_idx: sidx,
                    });
                }
            }
            if let Some(drop_fn_sym) = self.resolve_collection_ext_drop_fn(sidx) {
                return Some(DropResource::UserDrop {
                    base_slot,
                    drop_fn_sym,
                    struct_idx: sidx,
                });
            }
            if let Some(sp_res) = self.std_smart_ptr_drop_resource(base_slot, sidx) {
                return Some(sp_res);
            }
            if seen_structs.contains(&sidx) {
                return None;
            }
            seen_structs.push(sidx);
            let has_droppable_field = sdef.fields.iter().enumerate().any(|(fi, f)| {
                !self.struct_field_skips_drop(sidx, fi, f.ty)
                    && self
                        .drop_resource_for_ty_inner(
                            base_slot + f.slot_index as u16,
                            f.ty,
                            depth + 1,
                            seen_structs,
                            seen_enums,
                        )
                        .is_some()
            });
            seen_structs.pop();
            if has_droppable_field {
                return Some(DropResource::StructFields {
                    base_slot,
                    struct_idx: sidx,
                });
            }
        }
        if let TypeKind::Enum(eidx) = ty.classify() {
            if seen_enums.contains(&eidx) {
                return None;
            }
            let edef = self.table.enums.get(eidx)?;
            seen_enums.push(eidx);
            let has_droppable_payload = edef.variants.iter().any(|v| {
                v.payload_types.iter().any(|&pty| {
                    self.drop_resource_for_ty_inner(
                        0,
                        pty,
                        depth + 1,
                        seen_structs,
                        seen_enums,
                    )
                    .is_some()
                })
            });
            seen_enums.pop();
            if has_droppable_payload {
                return Some(DropResource::EnumVariants {
                    tag_slot: base_slot,
                    enum_idx: eidx,
                });
            }
        }
        None
    }

    pub(super) fn emit_drop_enum_variants(
        &mut self,
        tag_slot: u16,
        enum_idx: usize,
        depth: usize,
        active_structs: &mut Vec<usize>,
        active_enums: &mut Vec<usize>,
    ) {
        if active_enums.contains(&enum_idx) {
            return;
        }
        let Some(edef) = self.table.enums.get(enum_idx) else {
            return;
        };
        active_enums.push(enum_idx);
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
            active_enums.pop();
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
                    self.emit_drop_resource_inner(fres, depth + 1, active_structs, active_enums);
                }
            }
            self.insts.push(MirInst::Jump(done_lbl));
            self.insts.push(MirInst::Label(next_lbl));
        }
        self.insts.push(MirInst::Label(done_lbl));
        active_enums.pop();
    }

    pub(super) fn emit_drop_vec_elements_inner(
        &mut self,
        base_slot: u16,
        elem_ty: TypeId,
        elem_stride: u16,
        depth: usize,
        active_structs: &mut Vec<usize>,
        active_enums: &mut Vec<usize>,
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
            self.emit_drop_resource_inner(elem_res, depth + 1, active_structs, active_enums);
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

    pub(in crate::mir) fn register_var_drops_with_flags(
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

    pub(in crate::mir) fn drop_resource_for_var(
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

    pub(in crate::mir) fn collect_borrowed_struct_fields(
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
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                if let Some((tty, _)) = self.infer_expr_agg_info(expr_id) {
                    if let Some(tidx) = tty.tuple_idx() {
                        if let Some(layout) =
                            resolve_tuple_layout(self.table, self.all_modules, tidx, 0)
                        {
                            let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                            for (fi, eid) in items.into_iter().enumerate() {
                                if let Some(elem) = layout.elems.get(fi) {
                                    let foff = base_off + elem.slot_index;
                                    if !self.is_type_copy_mir(elem.ty)
                                        && (elem.ty.is_explicit_ref()
                                            || self.infer_expr_is_borrowed_agg(eid))
                                    {
                                        out.insert((target_sym, foff, elem.ty));
                                    } else {
                                        self.collect_borrowed_struct_fields(
                                            eid,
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
                }
            }
            ExprView::Closure { env_init, .. } if env_init != ExprId::NONE => {
                self.collect_borrowed_struct_fields(env_init, base_off, target_sym, out, depth + 1);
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

    /// Computes a state-aware `DropResource::AsyncState` for a `FutureStateMachine` or
    /// its `__AsyncState_N` struct, returning `None` when no fields/futures need drop.
    pub(in crate::mir::lower) fn async_state_drop_resource(
        &self,
        base_slot: u16,
        machine_idx: u32,
        depth: usize,
    ) -> Option<DropResource> {
        if depth >= 16 {
            return None;
        }
        let (ctable, meta) = find_async_machine_meta(self.table, self.all_modules, machine_idx)?;
        let (st_table, st_idx, sdef) =
            resolve_async_state_struct(self.table, self.all_modules, machine_idx)?;
        let has_capture_drop = sdef.fields.iter().enumerate().any(|(fi, f)| {
            let fname = ctable.symbols.resolve(f.name);
            fi > 0
                && !is_async_internal_field_name(fname)
                && !f.ty.is_explicit_ref()
                && st_table.struct_field_borrow(st_idx, fi).is_none()
                && self.drop_resource_for_ty_depth(0, f.ty, depth + 1).is_some()
        });
        let has_subfut_drop = sdef.fields.iter().any(|f| {
            let fname = ctable.symbols.resolve(f.name);
            fname.starts_with("__await_fut_")
                && !f.ty.is_explicit_ref()
                && self.drop_resource_for_ty_depth(0, f.ty, depth + 1).is_some()
        });
        let has_live_drop = meta.suspend_vars.iter().any(|sv| {
            !sv.ty.is_explicit_ref()
                && self
                    .drop_resource_for_ty_depth(0, sv.ty, depth + 1)
                    .is_some()
        });
        if has_capture_drop || has_subfut_drop || has_live_drop {
            Some(DropResource::AsyncState {
                base_slot,
                machine_idx,
            })
        } else {
            None
        }
    }

    pub(in crate::mir::lower) fn find_async_machine_by_struct(
        &self,
        struct_idx: usize,
    ) -> Option<u32> {
        find_async_machine_by_struct_idx(self.table, struct_idx)
    }

    /// Emits state-machine-safe drop logic branched by `self.__state`.
    pub(in crate::mir::lower) fn emit_drop_async_state(
        &mut self,
        base_slot: u16,
        machine_idx: u32,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let Some((ctable, meta)) =
            find_async_machine_meta(self.table, self.all_modules, machine_idx)
        else {
            return;
        };
        let meta = meta.clone();
        let Some((st_table, st_idx, sdef)) =
            resolve_async_state_struct(self.table, self.all_modules, machine_idx)
        else {
            return;
        };
        let fields = sdef.fields.clone();

        let state_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: state_r,
            base_slot,
            index_reg: 0,
            has_index: false,
        });
        let done_lbl = self.alloc_label();
        let state0_lbl = self.alloc_label();
        self.emit_jump_if_eq_imm(state_r, 0, state0_lbl);

        let mut stage_lbls = Vec::with_capacity(meta.suspend_count as usize);
        for s in 0..meta.suspend_count {
            let lbl = self.alloc_label();
            self.emit_jump_if_eq_imm(state_r, (s as i32) + 1, lbl);
            stage_lbls.push(lbl);
        }
        self.insts.push(MirInst::Jump(done_lbl));

        // State 0: drop initial owned captures (sub-futures & staged vars are uninitialized).
        self.insts.push(MirInst::Label(state0_lbl));
        for (fi, f) in fields.iter().enumerate().rev() {
            let fname = ctable.symbols.resolve(f.name);
            if fi == 0
                || is_async_internal_field_name(fname)
                || st_table.struct_field_borrow(st_idx, fi).is_some()
            {
                continue;
            }
            let fty = self.resolve_mir_ty(f.ty);
            if fty.is_explicit_ref() {
                continue;
            }
            let fslot = base_slot + (f.offset_bytes / 4) as u16;
            if let Some(res) = self.drop_resource_for_ty_depth(fslot, fty, depth + 1) {
                self.emit_drop_resource(res, depth + 1);
            }
        }
        self.insts.push(MirInst::Jump(done_lbl));

        // Suspended at `await #s` (`__state == s + 1`): drop active sub-future + live vars across `s`.
        for (s_idx, &lbl) in stage_lbls.iter().enumerate() {
            let sid = s_idx as u16;
            self.insts.push(MirInst::Label(lbl));
            let fut_name = format!("__await_fut_{}", sid);
            if let Some(ff) = fields
                .iter()
                .find(|f| ctable.symbols.resolve(f.name) == fut_name)
            {
                let fty = self.resolve_mir_ty(ff.ty);
                if !fty.is_explicit_ref() {
                    let fslot = base_slot + (ff.offset_bytes / 4) as u16;
                    if let Some(res) = self.drop_resource_for_ty_depth(fslot, fty, depth + 1) {
                        self.emit_drop_resource(res, depth + 1);
                    }
                }
            }
            for sv in meta.suspend_vars.iter().rev() {
                if sv.def_stage <= sid && sid < sv.last_use_stage {
                    let sv_ty = self.resolve_mir_ty(sv.ty);
                    if !sv_ty.is_explicit_ref() {
                        let vslot = base_slot + (sv.slot_offset / 4) as u16;
                        if let Some(res) = self.drop_resource_for_ty_depth(vslot, sv_ty, depth + 1)
                        {
                            self.emit_drop_resource(res, depth + 1);
                        }
                    }
                }
            }
            self.insts.push(MirInst::Jump(done_lbl));
        }

        self.insts.push(MirInst::Label(done_lbl));
    }

    fn resolve_collection_ext_drop_fn(&self, struct_idx: usize) -> Option<crate::core::SymbolId> {
        let sdef = self.table.structs.get(struct_idx)?;
        let raw = self.table.symbols.resolve(sdef.name);
        let short = raw.rsplit("::").next().unwrap_or(raw);
        let is_ext = matches!(short, "BTreeMap" | "BTreeSet" | "HashSet" | "VecDeque")
            || short.starts_with("__BTreeMap_")
            || short.starts_with("__BTreeSet_")
            || short.starts_with("__HashSet_")
            || short.starts_with("__VecDeque_")
            || short.starts_with("BTreeMap__")
            || short.starts_with("BTreeSet__")
            || short.starts_with("HashSet__")
            || short.starts_with("VecDeque__");
        if !is_ext {
            return None;
        }
        let target_fn = format!("{}::__rux_drop", raw);
        self.table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == target_fn)
            .map(|f| f.name)
    }
}
