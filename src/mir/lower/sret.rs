//! Generalized aggregate `sret` ABI and non-inline call lowering methods
//! for [`crate::mir::fn_ctx::FnLowerer`].

use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef};
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    is_str_like_ty, resolve_mir_type, resolve_nested_agg_slot, resolve_struct_field_layout,
    strip_mut_ref_target,
};
use super::super::sret_scan::fn_uses_agg_sret;
use super::super::fn_ctx::{ElemBorrowOrigin, FnLowerer, PtrOrigin};
use super::super::ir::{CallArgEntry, MirFloatOp, MirInst, MirPtrOp, MirVecOp};

impl<'a> FnLowerer<'a> {
    pub(super) fn eval_temp_agg_borrowed_slot(
        &mut self,
        expr_id: ExprId,
    ) -> Option<(u16, TypeId)> {
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(expr_id) {
            let slots = self.agg_type_slots(bare_ty).max(1);
            let shadow = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: shadow,
                ptr_slot,
                slot_count: slots,
            }));
            return Some((shadow, bare_ty));
        }
        if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
        {
            return Some((slot, ty));
        }
        let view = self.table.pod.expr_node(expr_id).map(|(v, _)| v)?;
        match view {
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)
                if !self.allow_byte_slice_handle =>
            {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let tmp = self.alloc_agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: tmp,
                    str_idx: sidx,
                }));
                Some((tmp, TypeId::STR))
            }
            ExprView::Deref(inner) => self.eval_temp_agg_borrowed_slot(inner),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    if let Some(orig) = self.resolve_elem_borrow_path(expr_id) {
                        if self.is_agg_ty(orig.target_ty) {
                            return Some((orig.target_slot, orig.target_ty));
                        }
                    }
                    let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                    return exprs
                        .last()
                        .and_then(|&e| self.eval_temp_agg_borrowed_slot(e));
                }
                if matches!(cname, "String::as_str" | "String::as_bytes") && arg_count >= 1 {
                    let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                    if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(exprs[0]) {
                        if is_str_like_ty(ty.strip_ref()) {
                            return Some((slot, ty));
                        }
                    }
                }
                if cname == "HashMap::index" && arg_count >= 2 {
                    let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                    if let Some(layout) = self.resolve_map_layout(exprs[0]) {
                        if layout.val_stride > 1 || self.is_agg_ty(layout.val_ty) {
                            let tmp = self.alloc_agg(layout.val_stride);
                            let _ = self.lower_temp_agg_with_ownership(
                                expr_id,
                                tmp,
                                layout.val_ty,
                                false,
                            );
                            return Some((tmp, layout.val_ty));
                        }
                    }
                    return None;
                }
                let (ty, slots) = self.infer_expr_agg_info(expr_id)?;
                let tmp = self.alloc_agg(slots);
                let owned = self.expr_owns_temp_agg(expr_id) && !self.expr_is_deref_borrow(expr_id);
                let _ = self.lower_temp_agg_with_ownership(expr_id, tmp, ty, owned);
                if owned {
                    self.push_stmt_temp_drop(tmp, ty, Some(expr_id));
                }
                Some((tmp, ty))
            }
            ExprView::ArrayIndex { base, index } => {
                let &(bslot, bty) = self.agg_vars.get(&base)?;
                match bty.classify() {
                    TypeKind::Array(elem_ty, _) => {
                        if !self.is_agg_ty(elem_ty) {
                            return None;
                        }
                        let ir = (self.eval_expr_cb)(self, index);
                        let stride = self.vec_elem_stride(elem_ty);
                        let tmp_elem = self.alloc_agg(stride);
                        self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        Some((tmp_elem, elem_ty))
                    }
                    TypeKind::Vec(elem_ty) => {
                        if !self.is_agg_ty(elem_ty) {
                            return None;
                        }
                        let ir = (self.eval_expr_cb)(self, index);
                        let stride = self.vec_elem_stride(elem_ty);
                        let tmp_elem = self.alloc_agg(stride);
                        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot: tmp_elem,
                            base_slot: bslot,
                            index_reg: ir,
                            stride_slots: stride,
                        }));
                        Some((tmp_elem, elem_ty))
                    }
                    _ => None,
                }
            }
            ExprView::SliceIndex { base, index } => {
                let (bslot, bty) = self.eval_temp_agg_borrowed_slot(base)?;
                match bty.classify() {
                    TypeKind::Array(elem_ty, _) => {
                        if !self.is_agg_ty(elem_ty) {
                            return None;
                        }
                        let ir = (self.eval_expr_cb)(self, index);
                        let stride = self.vec_elem_stride(elem_ty);
                        let tmp_elem = self.alloc_agg(stride);
                        self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        Some((tmp_elem, elem_ty))
                    }
                    TypeKind::Vec(elem_ty) => {
                        if !self.is_agg_ty(elem_ty) {
                            return None;
                        }
                        let ir = (self.eval_expr_cb)(self, index);
                        let stride = self.vec_elem_stride(elem_ty);
                        let tmp_elem = self.alloc_agg(stride);
                        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot: tmp_elem,
                            base_slot: bslot,
                            index_reg: ir,
                            stride_slots: stride,
                        }));
                        Some((tmp_elem, elem_ty))
                    }
                    _ => None,
                }
            }
            ExprView::FieldAccess { base, field } => {
                let (bslot, bty) = self.eval_temp_agg_borrowed_slot(base)?;
                let (fslot, fty) =
                    resolve_struct_field_layout(self.table, self.all_modules, bty, field);
                Some((bslot + fslot, fty))
            }
            _ => {
                let (ty, slots) = self.infer_expr_agg_info(expr_id)?;
                let tmp = self.alloc_agg(slots);
                let owned = self.expr_owns_temp_agg(expr_id) && !self.expr_is_deref_borrow(expr_id);
                let _ = self.lower_temp_agg_with_ownership(expr_id, tmp, ty, owned);
                if owned {
                    self.push_stmt_temp_drop(tmp, ty, Some(expr_id));
                }
                Some((tmp, ty))
            }
        }
    }

    pub(super) fn eval_temp_agg_borrowed_slot_arr(
        &mut self,
        expr_id: ExprId,
    ) -> Option<(u16, TypeId)> {
        self.eval_temp_agg_borrowed_slot(expr_id)
    }

    pub(super) fn emit_mut_ref_param_writebacks(&mut self) {
        if self.mut_ref_param_writebacks.is_empty() {
            return;
        }
        let wbs = self.mut_ref_param_writebacks.clone();
        for (ptr_slot, local_base, slot_count) in wbs {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot: local_base,
                slot_count,
            }));
        }
    }

    pub(super) fn bind_fn_params_on_entry(&mut self, func: &FunctionDef) {
        let fn_idx = self
            .table
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                self.table
                    .functions
                    .iter()
                    .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
            });
        let is_drop_fn = self.table.symbols.resolve(func.name).ends_with("::drop");
        let c_sig: Option<CAbiSignature> = {
            let raw = self.table.symbols.resolve(func.name);
            let sym = match self.module_prefix {
                Some(pfx) if !raw.contains("::") => format!("{pfx}::{raw}"),
                _ => raw.to_string(),
            };
            self.local_c_fns
                .iter()
                .find(|(name, _)| name == &sym)
                .and_then(|&(_, sidx)| {
                    self.c_abi_sigs
                        .as_deref()
                        .and_then(|sigs| sigs.get(sidx as usize).cloned())
                })
        };
        for (i, &(psym, raw_pty)) in func.params.iter().enumerate() {
            let pty = self.resolve_mir_ty(raw_pty);
            if pty != TypeId::UNKNOWN {
                self.var_tys.insert(psym, pty);
            }
            let param_borrow = fn_idx.and_then(|idx| self.table.param_borrow(idx, i));
            let is_fat = pty.is_dyn_fat_ptr();
            let is_mut_borrow = !is_fat
                && (param_borrow == Some(BorrowKind::Mutable)
                    || pty.borrow_kind() == Some(BorrowKind::Mutable)
                    || (i == 0
                        && func.receiver_struct.is_some()
                        && func.receiver_borrow == Some(BorrowKind::Mutable)));
            let is_borrowed = !is_fat
                && (param_borrow.is_some()
                    || pty.is_explicit_ref()
                    || matches!(pty, TypeId::STR | TypeId::BYTES)
                    || (i == 0
                        && func.receiver_struct.is_some()
                        && (func.receiver_borrow.is_some() || is_drop_fn)));
            let bare_ty = if i == 0 {
                func.receiver_struct
                    .map(|sidx| TypeId::struct_type(sidx as u32))
                    .unwrap_or_else(|| strip_mut_ref_target(pty))
            } else {
                strip_mut_ref_target(pty)
            };
            let needs_ref_id = is_borrowed
                && crate::mir::agg_help::ty_needs_ref_identity(self.table, bare_ty, 0);
            if i < 255
                && ((is_mut_borrow
                    && (self.escaping_mut_params.contains(&psym) || raw_pty.is_pin()))
                    || needs_ref_id)
            {
                let ptr_slot = self.alloc_agg(2);
                self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx: i as u8,
                }));
                self.mut_ptr_vars.insert(psym, (ptr_slot, bare_ty));
                continue;
            }
            if i == 0 {
                if let Some(sidx) = func.receiver_struct {
                    let slots = self
                        .table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u16)
                        .unwrap_or(1)
                        .max(1);
                    let rty = TypeId::struct_type(sidx as u32);
                    let base = if i < 255 {
                        let ptr_slot = self.alloc_agg(2);
                        let local_base = self.alloc_agg(slots);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                            ptr_slot,
                            param_idx: i as u8,
                        }));
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: local_base,
                            ptr_slot,
                            slot_count: slots,
                        }));
                        if is_mut_borrow {
                            self.mut_ref_param_writebacks
                                .push((ptr_slot, local_base, slots));
                        }
                        local_base
                    } else {
                        self.alloc_agg(slots)
                    };
                    self.agg_vars.insert(psym, (base, rty));
                    self.agg_var_slots.insert(psym, slots);
                    if func.receiver_borrow.is_some() || is_drop_fn {
                        self.ref_agg_vars.insert(psym);
                    } else {
                        self.var_scope_depths.insert(psym, 0);
                        self.register_var_drops_with_flags(psym, base, rty);
                    }
                    continue;
                }
            }
            if is_mut_borrow
                && !self.is_agg_ty(strip_mut_ref_target(pty))
                && i < 255
            {
                let bare_ty = strip_mut_ref_target(pty);
                let slots = self.scalar_slot_count(bare_ty);
                let ptr_slot = self.alloc_agg(2);
                let local_base = self.alloc_agg(slots);
                self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx: i as u8,
                }));
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: local_base,
                    ptr_slot,
                    slot_count: slots,
                }));
                self.ptr_origins.insert(psym, PtrOrigin::AggSlot(local_base));
                self.mut_ref_param_writebacks.push((ptr_slot, local_base, slots));
                continue;
            }
            let eff_pty = if !is_fat && pty.borrow_kind() == Some(BorrowKind::Mutable) {
                strip_mut_ref_target(pty)
            } else {
                pty
            };
            if (eff_pty.is_raw_ptr() && !eff_pty.is_dyn_fat_ptr()) || eff_pty.is_fn_ptr() {
                let ptr_slot = self.alloc_agg(2);
                if i < 255 {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                        ptr_slot,
                        param_idx: i as u8,
                    }));
                }
                self.agg_vars.insert(psym, (ptr_slot, eff_pty));
                self.agg_var_slots.insert(psym, 2);
                continue;
            }
            if self.is_agg_ty(eff_pty) {
                if is_borrowed && eff_pty.strip_ref().is_atomic() {
                    let ptr_slot = self.alloc_agg(2);
                    if i < 255 {
                        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                            ptr_slot,
                            param_idx: i as u8,
                        }));
                    }
                    self.mut_ptr_vars.insert(psym, (ptr_slot, eff_pty.strip_ref()));
                    continue;
                }
                let slots = self.agg_type_slots(eff_pty).max(1);
                let c_direct_gp = if !is_borrowed && !is_mut_borrow {
                    c_sig
                        .as_ref()
                        .and_then(|s| s.params.get(i).copied())
                        .and_then(|cls| match cls {
                            CAbiArgClass::DirectGp { bytes } if bytes <= 8 => Some(bytes),
                            _ => None,
                        })
                } else {
                    None
                };
                let base = if i < 255 {
                    if let Some(bytes) = c_direct_gp {
                        let min_slots = if bytes > 4 { 2 } else { 1 };
                        let local_base = self.alloc_agg(slots.max(min_slots));
                        let val_reg = self.alloc_reg();
                        if bytes > 4 {
                            self.insts.push(MirInst::LoadParam64 {
                                dst: val_reg,
                                param_idx: i as u8,
                            });
                            self.insts.push(MirInst::StackStore64 {
                                base_slot: local_base,
                                index_reg: 0,
                                has_index: false,
                                src: val_reg,
                            });
                        } else {
                            self.insts.push(MirInst::LoadParam {
                                dst: val_reg,
                                param_idx: i as u8,
                            });
                            self.insts.push(MirInst::StackStore {
                                base_slot: local_base,
                                index_reg: 0,
                                has_index: false,
                                src: val_reg,
                            });
                        }
                        local_base
                    } else {
                        let ptr_slot = self.alloc_agg(2);
                        let local_base = self.alloc_agg(slots);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                            ptr_slot,
                            param_idx: i as u8,
                        }));
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: local_base,
                            ptr_slot,
                            slot_count: slots,
                        }));
                        if is_mut_borrow {
                            self.mut_ref_param_writebacks
                                .push((ptr_slot, local_base, slots));
                        }
                        local_base
                    }
                } else {
                    self.alloc_agg(slots)
                };
                self.agg_vars.insert(psym, (base, eff_pty));
                self.agg_var_slots.insert(psym, slots);
                if is_borrowed {
                    self.ref_agg_vars.insert(psym);
                    if is_str_like_ty(eff_pty) {
                        self.dyn_slice_vars.insert(psym);
                    }
                } else {
                    self.var_scope_depths.insert(psym, 0);
                    self.register_var_drops_with_flags(psym, base, eff_pty);
                }
                continue;
            }
            let r = self.alloc_reg();
            let bare_pty = pty.strip_ref();
            if bare_pty.is_float() {
                let is_f64 = bare_pty == TypeId::F64;
                self.insts.push(MirInst::FloatOp(MirFloatOp::LoadParam {
                    dst: r,
                    param_idx: i as u8,
                    is_f64,
                }));
                if self.addr_taken_scalars.contains(&psym) || self.reassigned_vars.contains(&psym) {
                    let sslot = self.alloc_agg(if is_f64 { 2 } else { 1 });
                    self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                        base_slot: sslot,
                        index_reg: 0,
                        has_index: false,
                        src: r,
                        is_f64,
                    }));
                    self.scalar_addr_slots.insert(psym, sslot);
                } else {
                    self.var_regs.insert(psym, r);
                }
            } else if bare_pty.is_64bit_int() {
                self.insts.push(MirInst::LoadParam64 {
                    dst: r,
                    param_idx: i as u8,
                });
                if self.addr_taken_scalars.contains(&psym) || self.reassigned_vars.contains(&psym) {
                    let sslot = self.alloc_agg(2);
                    self.emit_scalar_stack_store(sslot, 0, false, r, bare_pty);
                    self.scalar_addr_slots.insert(psym, sslot);
                } else {
                    self.var_regs.insert(psym, r);
                }
            } else {
                if pty == TypeId::STR || pty == TypeId::BYTES {
                    self.slice_vars.insert(psym);
                }
                self.insts.push(MirInst::LoadParam {
                    dst: r,
                    param_idx: i as u8,
                });
                if !self.spill_addr_taken_scalar_param(psym, r, bare_pty) {
                    self.var_regs.insert(psym, r);
                }
            }
        }
    }

    pub(super) fn emit_sret_entry_load(&mut self, func: &FunctionDef) {
        if self.is_main_fn {
            return;
        }
        if let Some((ret_ty, ret_slots)) = fn_uses_agg_sret(self.table, self.all_modules, func) {
            let ptr_slot = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot,
                param_idx: func.params.len() as u8,
            }));
            self.sret_target = Some((ptr_slot, ret_ty, ret_slots));
        }
    }

    pub(super) fn emit_sret_return_expr(&mut self, expr: ExprId, is_tail: bool) -> Option<u16> {
        let (ptr_slot, ret_ty, ret_slots) = self.sret_target?;
        let moved_ret_sym = match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(s))
                if self.agg_vars.contains_key(&s)
                    && !self.ref_agg_vars.contains(&s)
                    && !self.dyn_slice_vars.contains(&s)
                    && !self
                        .agg_vars
                        .get(&s)
                        .is_some_and(|&(_, sty)| self.is_expr_var_copy_mir(s, sty)) =>
            {
                Some(s)
            }
            _ => None,
        };
        let sret_local = self.alloc_agg(ret_slots);
        let r = self.lower_owned_agg_into_slots(expr, sret_local, ret_ty);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot: sret_local,
            slot_count: ret_slots,
        }));
        if !is_tail {
            self.emit_drops_from_excluding(0, moved_ret_sym);
            self.emit_mut_ref_param_writebacks();
            self.insts.push(MirInst::Ret { src: r });
        }
        Some(r)
    }

    pub(super) fn emit_sret_fallback_zero(&mut self) {
        let Some((ptr_slot, _ret_ty, ret_slots)) = self.sret_target else {
            return;
        };
        let sret_local = self.alloc_agg(ret_slots);
        let zr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
        for off in 0..ret_slots {
            self.insts.push(MirInst::StackStore {
                base_slot: sret_local + off,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
        }
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot: sret_local,
            slot_count: ret_slots,
        }));
    }

    pub(super) fn copy_try_err_to_ret(
        &mut self,
        src_slot: u16,
        dst_slot: u16,
        enum_ty: TypeId,
        enum_slots: u16,
        ret_ty: TypeId,
        ret_slots: u16,
        is_borrowed_copy: bool,
    ) {
        let copy_slots = enum_slots.min(ret_slots);
        let _ = self.copy_agg_slots(src_slot, dst_slot, copy_slots);
        if !is_borrowed_copy {
            return;
        }
        let err_fields: Vec<(u16, TypeId)> = [ret_ty, enum_ty]
            .into_iter()
            .find_map(|ty| {
                let TypeKind::Enum(eidx) = ty.classify() else {
                    return None;
                };
                let edef = self.table.enums.get(eidx)?;
                let err_var = edef.variants.iter().find(|v| {
                    self.table.symbols.resolve(v.name) == "Err" || v.discriminant == 0
                })?;
                let mut off = 1u16;
                let mut fields = Vec::new();
                for &pty in &err_var.payload_types {
                    let step = self.vec_elem_stride(pty);
                    if self.agg_contains_str_like(pty, 0)
                        && off.saturating_add(self.agg_type_slots(pty)) <= copy_slots
                    {
                        fields.push((off, pty));
                    }
                    off = off.saturating_add(step);
                }
                if fields.is_empty() {
                    None
                } else {
                    Some(fields)
                }
            })
            .unwrap_or_default();
        for (off, pty) in err_fields {
            self.copy_agg_with_str_clone(src_slot + off, dst_slot + off, pty, 0);
        }
    }

    pub(super) fn emit_sret_try_err_return(
        &mut self,
        slot: u16,
        enum_ty: TypeId,
        enum_slots: u16,
        local_sym: Option<SymbolId>,
        is_borrowed_copy: bool,
        tag_r: u16,
    ) -> bool {
        let Some((ptr_slot, ret_ty, ret_slots)) = self.sret_target else {
            return false;
        };
        let sret_local = self.alloc_agg(ret_slots);
        let zr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
        for off in 0..ret_slots {
            self.insts.push(MirInst::StackStore {
                base_slot: sret_local + off,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
        }
        self.copy_try_err_to_ret(
            slot,
            sret_local,
            enum_ty,
            enum_slots,
            ret_ty,
            ret_slots,
            is_borrowed_copy,
        );
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot: sret_local,
            slot_count: ret_slots,
        }));
        if local_sym.is_some_and(|s| !self.ref_agg_vars.contains(&s)) {
            self.emit_drops_from_excluding(0, local_sym);
        } else {
            self.emit_drops_from(0);
        }
        self.emit_mut_ref_param_writebacks();
        self.insts.push(MirInst::Ret { src: tag_r });
        true
    }

    pub(super) fn lower_noninline_call(
        &mut self,
        callee_name: &str,
        callee: SymbolId,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> u16 {
        let callee_info = self.resolve_ast_callee(callee);
        let callee_fn_idx = callee_info.and_then(|(ctable, _, f)| {
            ctable
                .functions
                .iter()
                .position(|cand| std::ptr::eq(cand, f))
                .or_else(|| {
                    ctable
                        .functions
                        .iter()
                        .position(|cand| cand.name == f.name && cand.stmt_start == f.stmt_start)
                })
        });
        let cnt = exprs.len().min(255);
        let mut entries = vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32); cnt];
        let mut call_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let mut scalar_mut_writebacks: Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)> = Vec::new();

        for i in 0..cnt {
            let arg_eid = exprs[i];
            let spec = callee_info.and_then(|(ctable, _, f)| {
                f.params.get(i).map(|&(_, raw_pty)| {
                    let raw_pty = resolve_mir_type(ctable, raw_pty);
                    let pty = self
                        .map_callee_agg_type(ctable, raw_pty)
                        .map(|(t, _)| t)
                        .unwrap_or(raw_pty);
                    let param_borrow = callee_fn_idx.and_then(|idx| ctable.param_borrow(idx, i));
                    let is_fat = pty.is_dyn_fat_ptr();
                    let param_is_mut_borrow = !is_fat
                        && (param_borrow == Some(BorrowKind::Mutable)
                            || pty.borrow_kind() == Some(BorrowKind::Mutable)
                            || (i == 0 && f.receiver_borrow == Some(BorrowKind::Mutable)));
                    let is_drop_fn = ctable.symbols.resolve(f.name).ends_with("::drop");
                    let param_is_borrowed = !is_fat
                        && (param_borrow.is_some()
                            || pty.is_explicit_ref()
                            || matches!(pty, TypeId::STR | TypeId::BYTES)
                            || (i == 0
                                && f.receiver_struct.is_some()
                                && (f.receiver_borrow.is_some() || is_drop_fn)));
                    let param_is_agg =
                        self.is_agg_ty(pty) || (i == 0 && f.receiver_struct.is_some());
                    CallArgSpec {
                        raw_pty,
                        pty,
                        param_is_mut_borrow,
                        param_is_borrowed,
                        param_is_agg,
                    }
                })
            });
            entries[i] = self.marshal_call_arg_with_spec(
                arg_eid,
                spec,
                callee_info.map(|(ctable, _, _)| ctable),
                &mut call_writebacks,
                &mut scalar_mut_writebacks,
            );
        }

        let sret_call = callee_info.and_then(|(ctable, _, f)| {
            fn_uses_agg_sret(ctable, self.all_modules, f).map(|(callee_ret_ty, ret_slots)| {
                let sret_idx = f.params.len();
                let sret_tmp = self.alloc_agg(ret_slots);
                if entries.len() <= sret_idx {
                    entries.resize(sret_idx + 1, CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32));
                }
                entries[sret_idx] = CallArgEntry::new(
                    sret_tmp,
                    CallArgEntry::IS_PTR,
                    CallArgEntry::KIND_PTR,
                );
                let local_ty = self
                    .map_callee_agg_type(ctable, callee_ret_ty)
                    .map(|(t, _)| t)
                    .unwrap_or(callee_ret_ty);
                (sret_tmp, local_ty, ret_slots)
            })
        });
        let ret_ty = callee_info.map(|(ctable, _, f)| resolve_mir_type(ctable, f.return_ty));
        let ret_flags = ret_ty.map(compute_scalar_ret_flags).unwrap_or(0);

        let callee_idx = self.intern_callee(callee_name);
        let d = self.alloc_reg();
        self.emit_call_with_entries(d, callee_idx, &entries, ret_flags);
        self.finish_call_writebacks_and_ret(
            d,
            ret_ty,
            sret_call,
            sret_dest,
            scalar_mut_writebacks,
            &call_writebacks,
        )
    }

    pub(in crate::mir::lower) fn marshal_call_arg_with_spec(
        &mut self,
        arg_eid: ExprId,
        spec: Option<CallArgSpec>,
        callee_table: Option<&AstTable>,
        call_writebacks: &mut Vec<ElemBorrowOrigin>,
        scalar_mut_writebacks: &mut Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)>,
    ) -> CallArgEntry {
        let arg_eid = self.unwrap_pin_expr(arg_eid);
        let arg_view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
        let mut scalar_param_ty: Option<TypeId> = None;

        if let Some(sp) = spec {
            let raw_pty = sp.raw_pty;
            let pty = sp.pty;
            scalar_param_ty = Some(pty);
            let param_is_mut_borrow = sp.param_is_mut_borrow;
            let param_is_borrowed = sp.param_is_borrowed;
            let param_is_agg = sp.param_is_agg;

            if param_is_mut_borrow || (param_is_borrowed && param_is_agg) {
                if let Some((ptr_slot, _)) = self.resolve_indirect_target(arg_eid) {
                    return CallArgEntry::new(
                        ptr_slot,
                        CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                        CallArgEntry::KIND_PTR,
                    );
                }
                if self.expr_yields_dynamic_mut_ptr(arg_eid)
                    || (param_is_borrowed
                        && param_is_agg
                        && !matches!(pty, TypeId::STR | TypeId::BYTES)
                        && crate::mir::agg_help::ty_needs_ref_identity(self.table, pty, 0))
                {
                    let ptr_slot = self.alloc_agg(2);
                    self.emit_store_mut_ptr(arg_eid, ptr_slot);
                    return CallArgEntry::new(
                        ptr_slot,
                        CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                        CallArgEntry::KIND_PTR,
                    );
                }
            }

            if (pty.is_raw_ptr() && !pty.is_dyn_fat_ptr()) || pty.is_fn_ptr() {
                let is_fn_ptr = pty.is_fn_ptr();
                let existing = if let Some(ExprView::Var(sym)) = arg_view {
                    self.agg_vars.get(&sym).and_then(|&(s, st)| {
                        let matches = if is_fn_ptr { st.is_fn_ptr() } else { st.is_raw_ptr() };
                        matches.then_some(s)
                    })
                } else {
                    None
                };
                let ptr_slot = existing.unwrap_or_else(|| {
                    let p = self.alloc_agg(2);
                    if is_fn_ptr {
                        let _ = self.lower_owned_agg_into_slots(arg_eid, p, pty);
                    } else {
                        let _ = self.lower_raw_ptr_into_slot(arg_eid, p);
                    }
                    p
                });
                return CallArgEntry::new(
                    ptr_slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                );
            }

            if !raw_pty.is_dyn_fat_ptr()
                && (raw_pty.borrow_kind() == Some(BorrowKind::Mutable) || param_is_mut_borrow)
                && !self.is_agg_ty(strip_mut_ref_target(raw_pty))
            {
                let bare_pty = strip_mut_ref_target(raw_pty);
                let pslots = self.scalar_slot_count(bare_pty);
                if let Some(orig) = self.resolve_elem_borrow_path(arg_eid) {
                    let slot = orig.target_slot;
                    if orig.is_mutable || param_is_mut_borrow {
                        call_writebacks.push(orig);
                    }
                    return CallArgEntry::new(slot, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
                }
                if let Some((slot, _)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, arg_eid)
                {
                    if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                        if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                            if orig.is_mutable || param_is_mut_borrow {
                                call_writebacks.push(orig.clone());
                            }
                        }
                    }
                    return CallArgEntry::new(slot, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
                }
                match arg_view {
                    Some(ExprView::Borrow { target, .. }) | Some(ExprView::Var(target)) => {
                        if let Some(orig) = self.elem_borrow_origins.get(&target) {
                            if orig.is_mutable || param_is_mut_borrow {
                                call_writebacks.push(orig.clone());
                            }
                        }
                        if let Some(&sslot) = self.scalar_addr_slots.get(&target) {
                            return CallArgEntry::new(
                                sslot,
                                CallArgEntry::IS_PTR,
                                CallArgEntry::KIND_PTR,
                            );
                        }
                        match self.ptr_origins.get(&target).copied() {
                            Some(PtrOrigin::AggSlot(slot)) => {
                                return CallArgEntry::new(
                                    slot,
                                    CallArgEntry::IS_PTR,
                                    CallArgEntry::KIND_PTR,
                                );
                            }
                            po => {
                                let cur_r = match po {
                                    Some(PtrOrigin::VReg(vr)) => vr,
                                    _ => self
                                        .var_regs
                                        .get(&target)
                                        .copied()
                                        .unwrap_or_else(|| (self.eval_expr_cb)(self, arg_eid)),
                                };
                                let tmp = self.alloc_agg(pslots);
                                self.emit_scalar_stack_store(tmp, 0, false, cur_r, bare_pty);
                                if !bare_pty.is_float() {
                                    scalar_mut_writebacks.push((target, tmp, po, bare_pty));
                                }
                                return CallArgEntry::new(
                                    tmp,
                                    CallArgEntry::IS_PTR,
                                    CallArgEntry::KIND_PTR,
                                );
                            }
                        }
                    }
                    _ => {
                        let vr = (self.eval_expr_cb)(self, arg_eid);
                        let tmp = self.alloc_agg(pslots);
                        self.emit_scalar_stack_store(tmp, 0, false, vr, bare_pty);
                        return CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
                    }
                }
            }

            if param_is_agg {
                if let Some((src_slot, src_ty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, arg_eid)
                {
                    if param_is_borrowed {
                        if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                            if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                                if orig.is_mutable || param_is_mut_borrow {
                                    call_writebacks.push(orig.clone());
                                }
                            }
                        }
                        let pass_slot = if matches!(pty, TypeId::STR | TypeId::BYTES) {
                            self.coerce_agg_slot_to_slice(src_slot, src_ty, None)
                                .unwrap_or(src_slot)
                        } else {
                            src_slot
                        };
                        return CallArgEntry::new(
                            pass_slot,
                            CallArgEntry::IS_PTR,
                            CallArgEntry::KIND_PTR,
                        );
                    } else {
                        let payload_slots = self
                            .infer_init_enum_payload_ty(arg_eid)
                            .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
                            .unwrap_or(0);
                        let inf_slots =
                            self.infer_expr_agg_info(arg_eid).map(|(_, s)| s).unwrap_or(0);
                        let slots = self
                            .agg_type_slots(pty)
                            .max(self.agg_type_slots(src_ty))
                            .max(payload_slots)
                            .max(inf_slots)
                            .max(match arg_view {
                                Some(ExprView::Var(sym)) => {
                                    self.agg_var_slots.get(&sym).copied().unwrap_or(0)
                                }
                                _ => 0,
                            })
                            .max(1);
                        let tmp = self.alloc_agg(slots);
                        let _ = self.lower_owned_agg_into_slots(arg_eid, tmp, pty);
                        return CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
                    }
                }
                if let Some(orig) = self.resolve_elem_borrow_path(arg_eid) {
                    let slot = orig.target_slot;
                    let eff_ty = orig.target_ty;
                    if param_is_borrowed {
                        if orig.is_mutable || param_is_mut_borrow {
                            call_writebacks.push(orig);
                        }
                        return CallArgEntry::new(
                            slot,
                            CallArgEntry::IS_PTR,
                            CallArgEntry::KIND_PTR,
                        );
                    } else {
                        let slots = self.agg_type_slots(eff_ty).max(1);
                        let tmp = self.alloc_agg(slots);
                        if self.is_type_copy_mir(eff_ty) {
                            self.copy_agg_with_str_clone(slot, tmp, eff_ty, 0);
                        } else {
                            let _ = self.copy_agg_slots(slot, tmp, slots);
                        }
                        return CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
                    }
                }
                if param_is_borrowed {
                    if let Some((slot, slot_ty)) = self.eval_temp_agg_borrowed_slot_arr(arg_eid) {
                        let pass_slot = if matches!(pty, TypeId::STR | TypeId::BYTES) {
                            self.coerce_agg_slot_to_slice(slot, slot_ty, None)
                                .unwrap_or(slot)
                        } else {
                            slot
                        };
                        return CallArgEntry::new(
                            pass_slot,
                            CallArgEntry::IS_PTR,
                            CallArgEntry::KIND_PTR,
                        );
                    }
                }
                let (agg_ty, mut slots) = callee_table
                    .and_then(|ctable| self.map_callee_agg_type(ctable, raw_pty))
                    .or_else(|| self.infer_expr_agg_info(arg_eid))
                    .unwrap_or((pty, self.agg_type_slots(pty)));
                if let Some((_, inf_slots)) = self.infer_expr_agg_info(arg_eid) {
                    slots = slots.max(inf_slots);
                }
                if let Some(p_ty) = self.infer_init_enum_payload_ty(arg_eid) {
                    slots = slots.max(1u16.saturating_add(self.vec_elem_stride(p_ty)));
                }
                let tmp = self.alloc_agg(slots.max(1));
                let owns_arg_tmp = !param_is_borrowed || self.expr_owns_temp_agg(arg_eid);
                let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, agg_ty, owns_arg_tmp);
                if param_is_borrowed && self.expr_owns_temp_agg(arg_eid) {
                    self.push_stmt_temp_drop(tmp, agg_ty, Some(arg_eid));
                }
                return CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
            }
        }

        let reg = (self.eval_expr_cb)(self, arg_eid);
        let bare_ty = scalar_param_ty.map(|t| t.strip_ref());
        let (flags, kind) = match bare_ty {
            Some(TypeId::F64) => (
                CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
                CallArgEntry::KIND_F64,
            ),
            Some(TypeId::F32) => (CallArgEntry::IS_FP, CallArgEntry::KIND_F32),
            Some(t) if t.is_64bit_int() => (CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
            _ => (0, CallArgEntry::KIND_GP32),
        };
        CallArgEntry::new(reg, flags, kind)
    }

    pub(in crate::mir::lower) fn finish_call_writebacks_and_ret(
        &mut self,
        d: u16,
        ret_ty: Option<TypeId>,
        sret_call: Option<(u16, TypeId, u16)>,
        sret_dest: Option<u16>,
        scalar_mut_writebacks: Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)>,
        call_writebacks: &[ElemBorrowOrigin],
    ) -> u16 {
        for (target, tmp, po, wty) in scalar_mut_writebacks {
            let loaded = self.emit_scalar_stack_load(tmp, 0, false, wty);
            match po {
                Some(PtrOrigin::VReg(vr)) => {
                    self.insts.push(MirInst::MoveReg {
                        dst: vr,
                        src: loaded,
                    });
                }
                _ => {
                    if let Some(&vr) = self.var_regs.get(&target) {
                        self.insts.push(MirInst::MoveReg {
                            dst: vr,
                            src: loaded,
                        });
                    }
                }
            }
        }
        for wb in call_writebacks {
            self.emit_indirect_or_elem_writeback(wb);
        }
        if let Some((sret_tmp, local_ty, ret_slots)) = sret_call {
            if let Some(db) = sret_dest {
                let _ = self.copy_agg_slots(sret_tmp, db, ret_slots);
            } else if let Some(res) = self.drop_resource_for_ty(sret_tmp, local_ty) {
                self.emit_drop_resource(res, 0);
            }
        }
        if let Some(raw_rty) = ret_ty {
            let rty = raw_rty.strip_ref();
            if rty.is_float() || rty.is_64bit_int() {
                let slots = self.scalar_slot_count(rty);
                let tmp = self.alloc_agg(slots);
                self.emit_scalar_stack_store(tmp, 0, false, d, rty);
                return self.emit_scalar_stack_load(tmp, 0, false, rty);
            }
        }
        d
    }
}

pub(in crate::mir::lower) struct CallArgSpec {
    pub raw_pty: TypeId,
    pub pty: TypeId,
    pub param_is_mut_borrow: bool,
    pub param_is_borrowed: bool,
    pub param_is_agg: bool,
}

pub(in crate::mir::lower) fn compute_scalar_ret_flags(rty: TypeId) -> u8 {
    if rty.is_dyn_fat_ptr() {
        return 0;
    }
    let rty = rty.strip_ref();
    if rty == TypeId::F64 {
        CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64
    } else if rty == TypeId::F32 {
        CallArgEntry::IS_FP
    } else if rty.is_64bit_int() {
        CallArgEntry::IS_WIDE64
    } else if rty.is_raw_ptr() || rty.is_fn_ptr() {
        CallArgEntry::IS_PTR
    } else {
        0
    }
}
