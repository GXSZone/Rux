//! Inline function call lowering methods for [super::super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    build_import_aliases, expr_has_borrow_root, is_str_like_ty, map_callee_agg_type,
    resolve_mir_type, resolve_nested_agg_slot, resolve_struct_field_layout, strip_mut_ref_target,
};
use crate::mir::sret_scan::fn_effective_return_ty;
use crate::mir::drop_lower::{
    collect_addr_taken_scalar_vars, collect_escaping_mut_params, collect_reassigned_vars,
};
use crate::mir::fn_ctx::{
    fn_self_prefix, ElemBorrowOrigin, FnLowerer, InlineBoundParam, InlineRetTarget, PtrOrigin,
};
use crate::mir::ir::{MirFloatOp, MirInst};
use super::scan_str::{collect_promoted_dyn_str_vars, collect_pure_lit_slice_vars};
use std::collections::HashSet;

impl<'a> FnLowerer<'a> {
    fn collect_arg_borrowed_fields_for_callee(
        &self,
        callee_table: &AstTable,
        arg_eid: ExprId,
    ) -> Vec<(u16, TypeId)> {
        let mut raw = HashSet::new();
        self.collect_borrowed_struct_fields(arg_eid, 0, SymbolId::NONE, &mut raw, 0);
        raw.into_iter()
            .map(|(_, foff, fty)| {
                let mapped_ty = map_callee_agg_type(callee_table, self.table, fty)
                    .map(|(t, _)| t)
                    .unwrap_or(fty);
                (foff, mapped_ty)
            })
            .collect()
    }
    pub(in crate::mir::lower) fn can_inline_callee(
        &self,
        ctable: &AstTable,
        func: &FunctionDef,
    ) -> bool {
        if self.inline_ret_stack.len() >= 8
            || self.is_async_poll_fn_def(ctable, func)
            || self.next_reg >= 24_000
            || self.next_agg >= 24_000
            || self.insts.len() >= 8_192
        {
            return false;
        }
        let max_stmts = if self.inline_ret_stack.is_empty() { 24 } else { 8 };
        if func.stmt_len > max_stmts {
            return false;
        }
        let fptr = func as *const FunctionDef as usize;
        let is_rec =
            fptr == self.root_fn_ptr || self.inline_ret_stack.iter().any(|t| t.fn_ptr == fptr);
        !is_rec || (self.recursive_inline_count < 8 && self.insts.len() < 4_096)
    }

    pub(in crate::mir::lower) fn lower_inline_fn_call(
        &mut self,
        callee_table: &'a AstTable,
        callee_prefix: Option<&'a str>,
        func: &'a FunctionDef,
        call_exprs: &[ExprId],
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let callee_fn_idx = callee_table
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                callee_table
                    .functions
                    .iter()
                    .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
            });
        let callee_escaping_muts = collect_escaping_mut_params(callee_table, func);
        let mut bound_params = Vec::with_capacity(func.params.len());
        let mut inline_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let is_drop_fn = callee_table.symbols.resolve(func.name).ends_with("::drop");
        for (i, &(psym, raw_pty)) in func.params.iter().enumerate() {
            let pty = resolve_mir_type(callee_table, raw_pty);
            let Some(&arg_eid) = call_exprs.get(i) else {
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                bound_params.push(InlineBoundParam::Scalar(zr, None));
                continue;
            };
            let arg_eid = self.unwrap_pin_expr(arg_eid);
            let arg_view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
            let param_borrow = callee_fn_idx.and_then(|idx| callee_table.param_borrow(idx, i));
            let is_fat = pty.is_dyn_fat_ptr();
            let param_is_mut_borrow = !is_fat
                && (param_borrow == Some(BorrowKind::Mutable)
                    || pty.borrow_kind() == Some(BorrowKind::Mutable)
                    || (i == 0 && func.receiver_borrow == Some(BorrowKind::Mutable)));
            let param_is_borrowed = !is_fat
                && (param_borrow.is_some()
                    || pty.is_explicit_ref()
                    || matches!(pty, TypeId::STR | TypeId::BYTES)
                    || (i == 0
                        && func.receiver_struct.is_some()
                        && (func.receiver_borrow.is_some() || is_drop_fn)));
            let callee_bare_ty = if i == 0 {
                func.receiver_struct
                    .map(|sidx| TypeId::struct_type(sidx as u32))
                    .unwrap_or_else(|| strip_mut_ref_target(pty))
            } else {
                strip_mut_ref_target(pty)
            };
            let needs_ref_id = param_is_borrowed
                && crate::mir::agg_help::ty_needs_ref_identity(callee_table, callee_bare_ty, 0);
            let yields_mut = !is_fat && self.expr_yields_dynamic_mut_ptr(arg_eid);
            if !matches!(pty, TypeId::STR | TypeId::BYTES)
                && ((param_is_mut_borrow
                    && (callee_escaping_muts.contains(&psym)
                        || self.resolve_indirect_target(arg_eid).is_some()
                        || yields_mut))
                    || (param_is_borrowed && yields_mut && self.is_agg_ty(callee_bare_ty))
                    || needs_ref_id)
            {
                let ptr_slot = self.alloc_agg(2);
                self.emit_store_mut_ptr(arg_eid, ptr_slot);
                let bare_ty = if needs_ref_id || (yields_mut && self.is_agg_ty(callee_bare_ty)) {
                    callee_bare_ty
                } else if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                    strip_mut_ref_target(pty)
                } else {
                    pty
                };
                bound_params.push(InlineBoundParam::MutPtr(ptr_slot, bare_ty));
                continue;
            }

            if let Some((src_slot, src_ty)) =
                resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, arg_eid)
            {
                if self.is_agg_ty(src_ty) {
                    let bound_ty = if matches!(pty, TypeId::STR | TypeId::BYTES)
                        && (src_ty == TypeId::STRING
                            || matches!(src_ty.classify(), TypeKind::ArrayI32(_) | TypeKind::Array(_, _)))
                    {
                        src_ty
                    } else if matches!(pty.classify(), TypeKind::ArrayI32(_))
                        || matches!(src_ty.classify(), TypeKind::ArrayI32(_))
                    {
                        src_ty
                    } else if pty.is_tuple()
                        || pty.is_fn_ptr()
                        || pty.is_closure_ty()
                        || pty.is_dyn_fat_ptr()
                        || matches!(
                            pty.classify(),
                            TypeKind::Struct(_)
                                | TypeKind::Union(_)
                                | TypeKind::RawPtr { .. }
                                | TypeKind::Enum(_)
                                | TypeKind::Vec(_)
                                | TypeKind::Map(_, _)
                                | TypeKind::Array(_, _)
                        ) {
                        pty
                    } else {
                        src_ty
                    };
                    let is_ref = param_is_borrowed || self.infer_expr_is_borrowed_agg(arg_eid);
                    let mut opt_hint: Option<(TypeId, u16)> = None;
                    let (slots, copy_ty, placeholder_pty, is_copy) = match arg_view {
                        Some(ExprView::Var(sym)) => {
                            let info = self.resolve_var_effective_agg(sym, src_ty, bound_ty);
                            if self.is_placeholder_enum_ty(bound_ty) {
                                if let Some(pty_h) = self.enum_payload_tys.get(&sym).copied() {
                                    opt_hint = Some((pty_h, info.0));
                                }
                            }
                            info
                        }
                        _ => {
                            let eff = if self.is_placeholder_enum_ty(src_ty)
                                && !self.is_placeholder_enum_ty(bound_ty)
                                && matches!(bound_ty.classify(), TypeKind::Enum(_))
                            {
                                bound_ty
                            } else {
                                src_ty
                            };
                            let sl = self
                                .agg_type_slots(src_ty)
                                .max(self.agg_type_slots(bound_ty));
                            (sl, eff, None, self.is_type_copy_mir(eff))
                        }
                    };
                    let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                    if is_ref {
                        if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                            if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                                if orig.is_mutable || param_is_mut_borrow {
                                    inline_writebacks.push(orig.clone());
                                }
                            }
                        }
                        bound_params.push(InlineBoundParam::Agg(src_slot, bound_ty, true, opt_hint, arg_bf));
                    } else if is_copy {
                        let copy_slot = self.alloc_agg(slots);
                        self.copy_placeholder_or_agg_with_str_clone(
                            src_slot,
                            copy_slot,
                            slots,
                            copy_ty,
                            placeholder_pty,
                        );
                        bound_params.push(InlineBoundParam::Agg(copy_slot, bound_ty, false, opt_hint, arg_bf));
                    } else {
                        let copy_slot = self.alloc_agg(slots);
                        self.copy_agg_slots(src_slot, copy_slot, slots);
                        match arg_view {
                            Some(ExprView::Var(sym)) => {
                                self.mark_sym_moved_and_zero(sym, src_slot, src_ty);
                            }
                            Some(ExprView::FieldAccess { base, .. })
                                if !self.infer_expr_is_borrowed_agg(base) =>
                            {
                                if let Some(root_sym) = self.root_var_sym(base) {
                                    self.mark_field_moved_and_zero(root_sym, src_slot, src_ty);
                                }
                            }
                            _ => {}
                        }
                        bound_params.push(InlineBoundParam::Agg(copy_slot, bound_ty, false, opt_hint, arg_bf));
                    }
                    continue;
                }
            }

            if param_is_borrowed || expr_has_borrow_root(self.table, arg_eid) {
                if let Some(orig) = self.resolve_elem_borrow_path(arg_eid) {
                    if self.is_agg_ty(orig.target_ty) {
                        let bound_ty = if matches!(pty, TypeId::STR | TypeId::BYTES)
                            && (orig.target_ty == TypeId::STRING
                                || matches!(
                                    orig.target_ty.classify(),
                                    TypeKind::ArrayI32(_) | TypeKind::Array(_, _)
                                ))
                        {
                            orig.target_ty
                        } else if pty.is_tuple()
                            || pty.is_fn_ptr()
                            || pty.is_closure_ty()
                            || pty.is_dyn_fat_ptr()
                            || matches!(
                                pty.classify(),
                                TypeKind::Struct(_)
                                    | TypeKind::Union(_)
                                    | TypeKind::RawPtr { .. }
                                    | TypeKind::Enum(_)
                                    | TypeKind::Vec(_)
                                    | TypeKind::Map(_, _)
                                    | TypeKind::Array(_, _)
                            ) {
                            pty
                        } else {
                            orig.target_ty
                        };
                        let slot = orig.target_slot;
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig);
                        }
                        let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                        bound_params.push(InlineBoundParam::Agg(slot, bound_ty, true, None, arg_bf));
                        continue;
                    }
                    let slot = orig.target_slot;
                    if orig.is_mutable || param_is_mut_borrow {
                        inline_writebacks.push(orig);
                    }
                    let areg = (self.eval_expr_cb)(self, arg_eid);
                    bound_params.push(InlineBoundParam::Scalar(areg, Some(PtrOrigin::AggSlot(slot))));
                    continue;
                }
            }

            if param_is_borrowed {
                if let Some((slot, agg_ty)) = self.eval_temp_agg_borrowed_slot_arr(arg_eid) {
                    let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                    bound_params.push(InlineBoundParam::Agg(slot, agg_ty, true, None, arg_bf));
                    continue;
                }
            }
            let temp_agg_spec = self.map_callee_agg_type(callee_table, pty).or_else(|| {
                if matches!(pty, TypeId::STR | TypeId::BYTES) {
                    self.infer_expr_agg_info(arg_eid)
                } else {
                    None
                }
            });
            if let Some((agg_ty, mut slots)) = temp_agg_spec {
                let mut temp_hint = None;
                if self.is_placeholder_enum_ty(agg_ty) {
                    if let Some((_, inf_slots)) = self.infer_expr_agg_info(arg_eid) {
                        slots = slots.max(inf_slots);
                    }
                    if let Some(pty_h) = self.infer_init_enum_payload_ty(arg_eid) {
                        slots = slots.max(1u16.saturating_add(self.vec_elem_stride(pty_h)));
                        temp_hint = Some((pty_h, slots));
                    }
                }
                let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                let copy_slot = self.alloc_agg(slots);
                let owned_arg = self.expr_owns_temp_agg(arg_eid) || !param_is_borrowed;
                let _ = self.lower_temp_agg_with_ownership(arg_eid, copy_slot, agg_ty, owned_arg);
                let is_ref = if param_is_borrowed {
                    if owned_arg {
                        self.push_stmt_temp_drop(copy_slot, agg_ty, Some(arg_eid));
                    }
                    true
                } else {
                    self.infer_expr_is_borrowed_agg(arg_eid) && !self.expr_owns_temp_agg(arg_eid)
                };
                bound_params.push(InlineBoundParam::Agg(copy_slot, agg_ty, is_ref, temp_hint, arg_bf));
                continue;
            }
            let ptr_orig = match arg_view {
                Some(ExprView::Borrow { target, .. }) => {
                    if let Some(orig) = self.elem_borrow_origins.get(&target) {
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig.clone());
                        }
                    }
                    self.scalar_addr_slots
                        .get(&target)
                        .copied()
                        .map(PtrOrigin::AggSlot)
                        .or_else(|| self.ptr_origins.get(&target).copied())
                        .or_else(|| self.var_regs.get(&target).copied().map(PtrOrigin::VReg))
                }
                Some(ExprView::Var(target))
                    if (pty.borrow_kind() == Some(BorrowKind::Mutable)
                        && !self.is_agg_ty(strip_mut_ref_target(pty)))
                        || param_is_mut_borrow =>
                {
                    if let Some(orig) = self.elem_borrow_origins.get(&target) {
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig.clone());
                        }
                    }
                    self.scalar_addr_slots
                        .get(&target)
                        .copied()
                        .map(PtrOrigin::AggSlot)
                        .or_else(|| self.ptr_origins.get(&target).copied())
                        .or_else(|| self.var_regs.get(&target).copied().map(PtrOrigin::VReg))
                }
                Some(ExprView::BorrowField { .. }) | Some(ExprView::FieldAccess { .. }) => {
                    if expr_has_borrow_root(self.table, arg_eid) {
                        if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                            if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                                if orig.is_mutable || param_is_mut_borrow {
                                    inline_writebacks.push(orig.clone());
                                }
                            }
                        }
                        resolve_nested_agg_slot(
                            self.table,
                            self.all_modules,
                            &self.agg_vars,
                            arg_eid,
                        )
                        .map(|(slot, _)| PtrOrigin::AggSlot(slot))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let areg = (self.eval_expr_cb)(self, arg_eid);
            bound_params.push(InlineBoundParam::Scalar(areg, ptr_orig));
        }
        let ret = self.lower_inline_with_bound_params(
            callee_table,
            callee_prefix,
            func,
            bound_params,
            dest_agg,
        );
        for wb in &inline_writebacks {
            self.emit_indirect_or_elem_writeback(wb);
        }
        ret
    }

    pub(in crate::mir::lower) fn lower_inline_with_bound_params(
        &mut self,
        callee_table: &'a AstTable,
        callee_prefix: Option<&'a str>,
        func: &'a FunctionDef,
        bound_params: Vec<InlineBoundParam>,
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let eff_ret_ty = fn_effective_return_ty(callee_table, func);
        let float_ret = if dest_agg.is_none() && eff_ret_ty.strip_ref().is_float() {
            let is_f64 = eff_ret_ty.strip_ref() == TypeId::F64;
            let fslot = self.alloc_agg(if is_f64 { 2 } else { 1 });
            Some((fslot, is_f64))
        } else {
            None
        };
        let ret_reg = if float_ret.is_some() {
            0
        } else {
            let r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: r, imm: 0 });
            r
        };
        let reg_watermark = self.next_reg;
        let agg_watermark = self.next_agg;
        let old_floor = std::mem::replace(&mut self.reg_floor, reg_watermark);

        let old_table = std::mem::replace(&mut self.table, callee_table);
        let old_prefix = std::mem::replace(&mut self.module_prefix, callee_prefix);
        let old_self_prefix =
            std::mem::replace(&mut self.self_prefix, fn_self_prefix(callee_table, func));
        let old_aliases = std::mem::replace(
            &mut self.import_aliases,
            build_import_aliases(callee_table),
        );
        let saved_vars = std::mem::take(&mut self.var_regs);
        let saved_var_tys = std::mem::take(&mut self.var_tys);
        let saved_aggs = std::mem::take(&mut self.agg_vars);
        let saved_agg_slots = std::mem::take(&mut self.agg_var_slots);
        let saved_enum_payloads = std::mem::take(&mut self.enum_payload_tys);
        let saved_ref_aggs = std::mem::take(&mut self.ref_agg_vars);
        let saved_borrowed_struct_fields = std::mem::take(&mut self.borrowed_struct_fields);
        let saved_borrow_depth = std::mem::take(&mut self.elem_borrow_depth);
        let saved_elem_borrows = std::mem::take(&mut self.elem_borrow_origins);
        let saved_mut_ptr_vars = std::mem::take(&mut self.mut_ptr_vars);
        let callee_addr_taken = collect_addr_taken_scalar_vars(
            callee_table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let callee_escaping_muts = collect_escaping_mut_params(callee_table, func);
        let callee_reassigned = collect_reassigned_vars(
            callee_table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let saved_addr_taken_scalars =
            std::mem::replace(&mut self.addr_taken_scalars, callee_addr_taken);
        let saved_scalar_addr_slots = std::mem::take(&mut self.scalar_addr_slots);
        let saved_escaping_mut_params =
            std::mem::replace(&mut self.escaping_mut_params, callee_escaping_muts);
        let saved_reassigned_vars =
            std::mem::replace(&mut self.reassigned_vars, callee_reassigned);
        let saved_slice_vars = std::mem::take(&mut self.slice_vars);
        let saved_pure_lit_slice_vars = std::mem::take(&mut self.pure_lit_slice_vars);
        let saved_static_only_slice_vars = std::mem::take(&mut self.static_only_slice_vars);
        let saved_dyn_slice_vars = std::mem::take(&mut self.dyn_slice_vars);
        let saved_promoted_dyn_str_vars = std::mem::take(&mut self.promoted_dyn_str_vars);
        let saved_own = std::mem::take(&mut self.own_agg_dest);
        let saved_sret = std::mem::take(&mut self.sret_target);
        let saved_ptrs = std::mem::take(&mut self.ptr_origins);
        let saved_mut_ref_writebacks = std::mem::take(&mut self.mut_ref_param_writebacks);
        let saved_shadowed_regs = std::mem::take(&mut self.shadowed_regs);
        let saved_loops = std::mem::take(&mut self.loop_stack);
        let saved_drops = std::mem::take(&mut self.drop_tracker);
        let saved_scope_depths = std::mem::take(&mut self.var_scope_depths);
        let saved_flags = std::mem::take(&mut self.var_drop_flags);
        let saved_stmt_temp_drops =
            std::mem::replace(&mut self.stmt_temp_drop_frames, vec![Vec::new()]);
        self.drop_tracker.push_frame();

        let is_drop_method = callee_table.symbols.resolve(func.name).ends_with("::drop");
        for (i, &(psym, raw_pty)) in func.params.iter().enumerate() {
            let pty = resolve_mir_type(callee_table, raw_pty);
            self.var_tys.insert(psym, pty);
            if let Some(bp) = bound_params.get(i) {
                match bp {
                    &InlineBoundParam::Agg(bslot, bty, is_ref, opt_hint, ref borrowed_fields) => {
                        let (bslot, bty) = if matches!(pty.strip_ref(), TypeId::STR | TypeId::BYTES) {
                            if let Some(slice_slot) = self.coerce_agg_slot_to_slice(bslot, bty, None) {
                                (slice_slot, pty.strip_ref())
                            } else {
                                (bslot, bty)
                            }
                        } else {
                            (bslot, bty)
                        };
                        self.agg_vars.insert(psym, (bslot, bty));
                        let mut bslots = self.agg_type_slots(bty);
                        if let Some((pty_h, pslots)) = opt_hint {
                            bslots = bslots.max(pslots);
                            if self.drop_resource_for_ty(bslot, bty).is_none() {
                                self.enum_payload_tys.insert(psym, pty_h);
                            }
                        }
                        self.agg_var_slots.insert(psym, bslots);
                        for &(foff, fty) in borrowed_fields {
                            self.borrowed_struct_fields.insert((psym, foff, fty));
                        }
                        if is_ref || (i == 0 && is_drop_method) {
                            self.ref_agg_vars.insert(psym);
                        } else {
                            self.var_scope_depths.insert(psym, 0);
                            self.register_var_drops_with_flags(psym, bslot, bty);
                        }
                        if is_str_like_ty(bty) || matches!(pty.strip_ref(), TypeId::STR | TypeId::BYTES) {
                            self.dyn_slice_vars.insert(psym);
                        }
                    }
                    &InlineBoundParam::Scalar(areg, orig) => {
                        let is_float_param = pty.strip_ref().is_float();
                        if self.addr_taken_scalars.contains(&psym)
                            || (is_float_param && self.reassigned_vars.contains(&psym))
                        {
                            let slots = self.scalar_slot_count(pty);
                            let sslot = self.alloc_agg(slots);
                            self.emit_scalar_stack_store(sslot, 0, false, areg, pty);
                            self.scalar_addr_slots.insert(psym, sslot);
                        } else if is_float_param {
                            self.var_regs.insert(psym, areg);
                            if let Some(po) = orig {
                                self.ptr_origins.insert(psym, po);
                            }
                        } else {
                            let pr = self.alloc_reg();
                            self.insts.push(MirInst::MoveReg { dst: pr, src: areg });
                            self.var_regs.insert(psym, pr);
                            if pty == TypeId::STR || pty == TypeId::BYTES {
                                self.slice_vars.insert(psym);
                            }
                            if let Some(po) = orig {
                                self.ptr_origins.insert(psym, po);
                            }
                        }
                    }
                    &InlineBoundParam::MutPtr(pslot, bare_ty) => {
                        self.mut_ptr_vars.insert(psym, (pslot, bare_ty));
                    }
                }
            }
        }

        self.promoted_dyn_str_vars = collect_promoted_dyn_str_vars(
            callee_table,
            self.all_modules,
            &func.params,
            &self.dyn_slice_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let inline_pure_lit = collect_pure_lit_slice_vars(
            callee_table,
            &self.promoted_dyn_str_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        if self.allow_byte_slice_handle {
            self.pure_lit_slice_vars = inline_pure_lit;
            self.static_only_slice_vars.clear();
        } else {
            self.pure_lit_slice_vars.clear();
            self.static_only_slice_vars = inline_pure_lit;
        }

        let exit_label = self.alloc_label();
        let fptr = func as *const FunctionDef as usize;
        if fptr == self.root_fn_ptr || self.inline_ret_stack.iter().any(|t| t.fn_ptr == fptr) {
            self.recursive_inline_count = self.recursive_inline_count.saturating_add(1);
        }
        self.inline_ret_stack.push(InlineRetTarget {
            ret_reg,
            exit_label,
            dest_agg,
            float_ret,
            fn_ptr: fptr,
        });

        let tail_agg_expr_opt = if dest_agg.is_some() && func.stmt_len > 0 {
            match callee_table
                .pod
                .stmt_node(StmtId(func.stmt_start + func.stmt_len as u32 - 1))
            {
                Some((StmtView::Expr(tail_e), _)) => Some(tail_e),
                _ => None,
            }
        } else {
            None
        };
        let tail_r = if let Some(tail_e) = tail_agg_expr_opt {
            let _ = (self.eval_stmts_cb)(
                self,
                func.stmt_start as usize,
                (func.stmt_len as usize).saturating_sub(1),
                false,
            );
            if let Some((dest_base, dest_ty)) = dest_agg {
                if !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label) {
                    self.lower_owned_agg_into_slots(tail_e, dest_base, dest_ty)
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            (self.eval_stmts_cb)(self, func.stmt_start as usize, func.stmt_len as usize, false)
        };
        if dest_agg.is_none()
            && eff_ret_ty != TypeId::UNIT
            && !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label)
        {
            if let Some((fslot, is_f64)) = float_ret {
                self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                    base_slot: fslot,
                    index_reg: 0,
                    has_index: false,
                    src: tail_r,
                    is_f64,
                }));
            } else {
                self.insts.push(MirInst::MoveReg {
                    dst: ret_reg,
                    src: tail_r,
                });
            }
        }
        self.inline_ret_stack.pop();
        if matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label) {
            let _ = self.drop_tracker.pop_frame_entries();
        } else {
            self.flush_top_stmt_temp_drops();
            self.pop_drops();
        }
        self.insts.push(MirInst::Label(exit_label));
        let final_ret = if let Some((fslot, is_f64)) = float_ret {
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
                dst,
                base_slot: fslot,
                index_reg: 0,
                has_index: false,
                is_f64,
            }));
            dst
        } else {
            ret_reg
        };

        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        self.next_agg = agg_watermark;
        self.reg_floor = old_floor;
        self.table = old_table;
        self.module_prefix = old_prefix;
        self.self_prefix = old_self_prefix;
        self.import_aliases = old_aliases;
        self.var_regs = saved_vars;
        self.var_tys = saved_var_tys;
        self.agg_vars = saved_aggs;
        self.agg_var_slots = saved_agg_slots;
        self.enum_payload_tys = saved_enum_payloads;
        self.ref_agg_vars = saved_ref_aggs;
        self.borrowed_struct_fields = saved_borrowed_struct_fields;
        self.elem_borrow_depth = saved_borrow_depth;
        self.elem_borrow_origins = saved_elem_borrows;
        self.mut_ptr_vars = saved_mut_ptr_vars;
        self.addr_taken_scalars = saved_addr_taken_scalars;
        self.scalar_addr_slots = saved_scalar_addr_slots;
        self.escaping_mut_params = saved_escaping_mut_params;
        self.reassigned_vars = saved_reassigned_vars;
        self.slice_vars = saved_slice_vars;
        self.pure_lit_slice_vars = saved_pure_lit_slice_vars;
        self.static_only_slice_vars = saved_static_only_slice_vars;
        self.dyn_slice_vars = saved_dyn_slice_vars;
        self.promoted_dyn_str_vars = saved_promoted_dyn_str_vars;
        self.own_agg_dest = saved_own;
        self.sret_target = saved_sret;
        self.ptr_origins = saved_ptrs;
        self.mut_ref_param_writebacks = saved_mut_ref_writebacks;
        self.shadowed_regs = saved_shadowed_regs;
        self.loop_stack = saved_loops;
        self.drop_tracker = saved_drops;
        self.var_scope_depths = saved_scope_depths;
        self.var_drop_flags = saved_flags;
        self.stmt_temp_drop_frames = saved_stmt_temp_drops;

        final_ret
    }

    pub(super) fn lower_write_fmt_call(
        &mut self,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if args.len() < 2 {
            return None;
        }
        // 1. Mutable String target (including &mut String).
        if let Some((dest_slot, ty, wb)) = self.resolve_mut_agg_target(args[0]) {
            let bare = ty.strip_ref();
            if is_str_like_ty(bare) {
                if !self.append_str_arg_with_arr(dest_slot, args[1]) {
                    self.lower_string_push_str(dest_slot, args[1]);
                }
                if let Some(w) = wb {
                    self.emit_indirect_or_elem_writeback(&w);
                }
                return Some(self.emit_write_result_ok_zero(dest_base));
            }
            // 2. Struct target (e.g. fmt::Formatter or custom fmt::Write impl).
            if let TypeKind::Struct(sidx) = bare.classify() {
                let sname = self.table.symbols.resolve(self.table.structs[sidx].name).to_string();
                let short_sname = sname.rsplit("::").next().unwrap_or(&sname);
                let write_fn = self
                    .table
                    .functions
                    .iter()
                    .find(|f| {
                        let fnm = self.table.symbols.resolve(f.name);
                        fnm == format!("{sname}::write_str")
                            || fnm == format!("{short_sname}::write_str")
                            || (fnm.ends_with("::write_str")
                                && f.receiver_struct == Some(sidx))
                    })
                    .map(|f| f.name);
                if let Some(fn_sym) = write_fn {
                    let fn_cname = self.table.symbols.resolve(fn_sym).to_string();
                    let dest_agg = dest_base.map(|db| {
                        let (eidx, _, _) = self.find_result_enum_meta();
                        (db, TypeId::enum_type(eidx))
                    });
                    if let Some((ctable, cprefix, fdef)) = self.resolve_ast_callee(fn_sym) {
                        if self.can_inline_callee(ctable, fdef) {
                            let r = self.lower_inline_fn_call(
                                ctable,
                                cprefix,
                                fdef,
                                args,
                                dest_agg,
                            );
                            if let Some(w) = wb {
                                self.emit_indirect_or_elem_writeback(&w);
                            }
                            return Some(r);
                        }
                    }
                    let r = self.lower_noninline_call(&fn_cname, fn_sym, args, dest_base);
                    if let Some(w) = wb {
                        self.emit_indirect_or_elem_writeback(&w);
                    }
                    return Some(r);
                }
                // Fallback for Formatter-like struct with `buf: String` when method was pruned.
                let buf_sym_opt = self.table.structs.get(sidx).and_then(|sd| {
                    sd.fields
                        .iter()
                        .find(|f| self.table.symbols.resolve(f.name) == "buf")
                        .map(|f| f.name)
                });
                if let Some(buf_sym) = buf_sym_opt {
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, bare, buf_sym);
                    if is_str_like_ty(fty.strip_ref()) {
                        let bslot = dest_slot + fslot;
                        if !self.append_str_arg_with_arr(bslot, args[1]) {
                            self.lower_string_push_str(bslot, args[1]);
                        }
                        if let Some(w) = wb {
                            self.emit_indirect_or_elem_writeback(&w);
                        }
                        return Some(self.emit_write_result_ok_zero(dest_base));
                    }
                }
            }
        }
        // Direct String fallback if resolve_mut_agg_target didn't match.
        let dest_slot = self.resolve_vec_slot(args[0]);
        if !self.append_str_arg_with_arr(dest_slot, args[1]) {
            self.lower_string_push_str(dest_slot, args[1]);
        }
        Some(self.emit_write_result_ok_zero(dest_base))
    }

}
