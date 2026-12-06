//! Wave B3 MIR lowering for `dyn Trait` fat-pointer coercion (`ExprView::DynCoerce`)
//! and vtable dynamic method dispatch (`ExprView::DynCall`).

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId};
use crate::mir::agg_help::{resolve_mir_type, resolve_nested_agg_slot};
use crate::mir::b2_meta::{find_dyn_call_meta, is_dyn_fat_ptr_or_ref};
use crate::mir::fn_ctx::{ElemBorrowOrigin, FnLowerer, PtrOrigin};
use crate::mir::ir::{CallArgEntry, MirInst, MirPtrOp};
use crate::mir::lower::sret::CallArgSpec;
use crate::mir::sret_scan::compute_scalar_ret_flags;

impl<'a> FnLowerer<'a> {
    /// Emits `data_ptr` (`slots +0..+2`) and `MirInst::VTableAddr` (`slots +2..+4`)
    /// into the 16-byte fat-pointer destination starting at `dest_base`.
    pub(in crate::mir::lower) fn lower_dyn_coerce_into_slots(
        &mut self,
        expr: ExprId,
        vtable_spec_idx: u32,
        dest_base: u16,
    ) -> u16 {
        self.emit_dyn_coerce_data_ptr(expr, dest_base);
        self.insts.push(MirInst::VTableAddr {
            dst_slot: dest_base + 2,
            vtable_idx: self.vtable_base_offset.saturating_add(vtable_spec_idx),
        });
        0
    }

    fn emit_dyn_coerce_data_ptr(&mut self, expr: ExprId, dst_ptr_slot: u16) {
        if self.try_emit_box_dyn_coerce_data_ptr(expr, dst_ptr_slot) {
            return;
        }
        let expr_view = self.table.pod.expr_node(expr).map(|(v, _)| v);
        if let Some((agg_ty, _)) = self.infer_expr_agg_info(expr) {
            if agg_ty.is_dyn_fat_ptr() {
                let tmp = self.alloc_agg(4);
                let _ = (self.eval_agg_cb)(self, expr, tmp, agg_ty);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot,
                    src_ptr_slot: tmp,
                }));
                return;
            }
            if agg_ty.is_raw_ptr() {
                let _ = self.lower_raw_ptr_into_slot(expr, dst_ptr_slot);
                return;
            }
        }
        if matches!(expr_view, Some(ExprView::RawAddrOf { .. })) {
            let _ = self.lower_raw_ptr_into_slot(expr, dst_ptr_slot);
            return;
        }
        if let Some((ptr_slot, _)) = self.resolve_indirect_target(expr) {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot,
                src_ptr_slot: ptr_slot,
            }));
            return;
        }
        if self.expr_yields_mut_ptr(expr, 0).is_some() {
            self.emit_store_mut_ptr(expr, dst_ptr_slot);
            return;
        }
        if self.lower_lvalue_addr_into_slot(expr, dst_ptr_slot).is_some() {
            return;
        }
        if let Some((agg_ty, slots)) = self.infer_expr_agg_info(expr) {
            let tmp = self.alloc_agg(slots.max(1));
            let _ = (self.eval_agg_cb)(self, expr, tmp, agg_ty);
            self.emit_addr_of_slot(dst_ptr_slot, tmp);
            return;
        }
        let sty = self
            .infer_expr_scalar_ty(expr, 0)
            .unwrap_or(TypeId::I32)
            .strip_ref();
        let sslots = self.scalar_slot_count(sty);
        let tmp = self.alloc_agg(sslots);
        let vr = (self.eval_expr_cb)(self, expr);
        self.emit_scalar_stack_store(tmp, 0, false, vr, sty);
        self.emit_addr_of_slot(dst_ptr_slot, tmp);
    }

    /// Lowers `ExprView::DynCall`: extracts `data_ptr` (arg 0) and `vtable_ptr` from the
    /// 16-byte fat pointer receiver, loads the target method address via `VTableLoadMethod`,
    /// marshals explicit arguments (plus SRET if applicable), and emits `MirInst::CallIndirect`.
    pub(in crate::mir::lower) fn lower_dyn_call(
        &mut self,
        dyn_call_idx: u32,
        receiver: ExprId,
        list_start: u32,
        arg_count: u16,
        sret_dest: Option<u16>,
    ) -> u16 {
        let meta_info =
            find_dyn_call_meta(self.table, self.all_modules, dyn_call_idx).map(|(ct, m)| {
                let params: Vec<TypeId> = m
                    .param_types
                    .iter()
                    .map(|&t| resolve_mir_type(ct, t))
                    .collect();
                let ret_ty = resolve_mir_type(ct, m.return_ty);
                (ct, m.method_slot, m.dyn_ty, params, ret_ty)
            });

        let recv_slot = self.lower_dyn_receiver_slot(receiver);
        let method_slot = meta_info.as_ref().map(|m| m.1).unwrap_or(0);
        let fn_ptr_slot = self.alloc_agg(2);
        self.insts.push(MirInst::VTableLoadMethod {
            dst_fn_slot: fn_ptr_slot,
            vtable_ptr_slot: recv_slot + 2,
            method_slot,
        });

        let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
        let cnt = exprs.len().min(254);
        let mut entries = Vec::with_capacity(1 + cnt + 1);
        entries.push(CallArgEntry::new(
            recv_slot,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        ));

        let mut call_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let mut scalar_mut_writebacks: Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)> = Vec::new();
        let callee_table = meta_info.as_ref().map(|m| m.0);

        for (i, &arg_eid) in exprs.iter().take(cnt).enumerate() {
            let spec = meta_info.as_ref().and_then(|(ct, _, _, params, _)| {
                params.get(i).map(|&raw_pty| {
                    let pty = self
                        .map_callee_agg_type(ct, raw_pty)
                        .map(|(t, _)| t)
                        .unwrap_or(raw_pty);
                    let is_fat = pty.is_dyn_fat_ptr();
                    let param_is_mut_borrow =
                        !is_fat && pty.borrow_kind() == Some(BorrowKind::Mutable);
                    let param_is_borrowed =
                        !is_fat && (pty.is_explicit_ref() || matches!(pty, TypeId::STR | TypeId::BYTES));
                    let param_is_agg = self.is_agg_ty(pty);
                    CallArgSpec {
                        raw_pty,
                        pty,
                        param_is_mut_borrow,
                        param_is_borrowed,
                        param_is_agg,
                    }
                })
            });
            entries.push(self.marshal_call_arg_with_spec(
                arg_eid,
                spec,
                callee_table,
                &mut call_writebacks,
                &mut scalar_mut_writebacks,
            ));
        }

        let sret_call = self
            .infer_dyn_call_agg_info(dyn_call_idx)
            .map(|(local_ret_ty, ret_slots)| {
                let param_len = meta_info
                    .as_ref()
                    .map(|m| m.3.len())
                    .unwrap_or(cnt)
                    .max(cnt);
                let sret_idx = 1 + param_len;
                let sret_tmp = self.alloc_agg(ret_slots);
                if entries.len() <= sret_idx {
                    entries.resize(
                        sret_idx + 1,
                        CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
                    );
                }
                entries[sret_idx] = CallArgEntry::new(
                    sret_tmp,
                    CallArgEntry::IS_PTR,
                    CallArgEntry::KIND_PTR,
                );
                (sret_tmp, local_ret_ty, ret_slots)
            });

        let ret_ty = meta_info.as_ref().map(|m| m.4);
        let ret_flags = ret_ty.map(compute_scalar_ret_flags).unwrap_or(0);

        let d = self.alloc_reg();
        let arg_start = self.call_args_pool.len() as u32;
        self.call_args_pool.extend_from_slice(&entries);
        self.insts.push(MirInst::CallIndirect {
            dst: d,
            fn_ptr_slot,
            arg_start,
            arg_count: entries.len() as u16,
            ret_flags,
        });

        self.finish_call_writebacks_and_ret(
            d,
            ret_ty,
            sret_call,
            sret_dest,
            scalar_mut_writebacks,
            &call_writebacks,
        )
    }

    fn lower_dyn_receiver_slot(&mut self, receiver: ExprId) -> u16 {
        if let Some(slot) = self.try_lower_box_dyn_receiver_slot(receiver) {
            return slot;
        }
        if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, receiver)
        {
            if is_dyn_fat_ptr_or_ref(ty) {
                return slot;
            }
        }
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(receiver) {
            if bare_ty.is_dyn_fat_ptr() {
                let tmp = self.alloc_agg(4);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: tmp,
                    ptr_slot,
                    slot_count: 4,
                }));
                return tmp;
            }
        }
        let recv_ty = self
            .infer_expr_agg_info(receiver)
            .map(|(t, _)| t)
            .unwrap_or(TypeId::UNKNOWN);
        let tmp = self.alloc_agg(4);
        let _ = (self.eval_agg_cb)(self, receiver, tmp, recv_ty);
        tmp
    }
}
