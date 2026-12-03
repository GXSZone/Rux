//! Wave B2 MIR lowering for tuples, closure environments, function pointers,
//! and indirect calls (`ExprView::{TupleLit, Closure, FnPtrCall}`).

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId};
use crate::mir::agg_help::{resolve_mir_type, resolve_tuple_layout};
use crate::mir::b2_meta::{
    closure_has_captures, fn_ptr_sig_for_ty, resolve_closure_env_struct,
    resolve_closure_fn_ptr_callee,
};
use crate::mir::fn_ctx::{ElemBorrowOrigin, FnLowerer, PtrOrigin};
use crate::mir::ir::{CallArgEntry, MirInst, MirPtrOp};
use crate::mir::lower::sret::{compute_scalar_ret_flags, CallArgSpec};

impl<'a> FnLowerer<'a> {
    fn emit_zero_slots(&mut self, base_slot: u16, count: u16) {
        if count == 0 {
            return;
        }
        let zr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
        for s in 0..count {
            self.insts.push(MirInst::StackStore {
                base_slot: base_slot + s,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
        }
    }

    fn lower_field_into_byte_offset(
        &mut self,
        eid: ExprId,
        dest_base: u16,
        offset_bytes: u32,
        slot_index: u16,
        fty: TypeId,
    ) -> u16 {
        let fty = self.resolve_mir_ty(fty);
        if fty.borrow_kind() == Some(BorrowKind::Mutable) && !fty.is_dyn_fat_ptr() {
            if offset_bytes.is_multiple_of(4) {
                self.emit_store_mut_ptr(eid, dest_base + slot_index);
            } else {
                let tmp = self.alloc_agg(2);
                self.emit_store_mut_ptr(eid, tmp);
                let bp = self.alloc_agg(2);
                self.emit_addr_of_slot(bp, dest_base);
                let op = self.offset_ptr_slot_by_bytes(bp, offset_bytes);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: op,
                    src_slot: tmp,
                    slot_count: 2,
                }));
            }
            return 0;
        }
        if fty.is_raw_ptr() && !fty.is_dyn_fat_ptr() {
            if offset_bytes.is_multiple_of(4) {
                let _ = self.lower_raw_ptr_into_slot(eid, dest_base + slot_index);
            } else {
                let tmp_p = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(eid, tmp_p);
                let addr_r = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: addr_r,
                    ptr_slot: tmp_p,
                }));
                self.emit_stack_store_bytes_exact(dest_base, offset_bytes, addr_r, fty, true);
            }
            return 0;
        }
        if self.is_agg_ty(fty) {
            if offset_bytes.is_multiple_of(4) {
                if fty.is_explicit_ref()
                    || (!self.is_type_copy_mir(fty) && self.infer_expr_is_borrowed_agg(eid))
                {
                    return self.lower_temp_agg_with_ownership(
                        eid,
                        dest_base + slot_index,
                        fty,
                        false,
                    );
                }
                return self.lower_owned_agg_into_slots(eid, dest_base + slot_index, fty);
            }
            let fslots = self.agg_type_slots(fty).max(1);
            let tmp = self.alloc_agg(fslots);
            let r = self.lower_owned_agg_into_slots(eid, tmp, fty);
            let bp = self.alloc_agg(2);
            self.emit_addr_of_slot(bp, dest_base);
            let op = self.offset_ptr_slot_by_bytes(bp, offset_bytes);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: op,
                src_slot: tmp,
                slot_count: fslots,
            }));
            return r;
        }
        let vr = (self.eval_expr_cb)(self, eid);
        self.emit_stack_store_bytes_exact(
            dest_base,
            offset_bytes,
            vr,
            fty,
            !offset_bytes.is_multiple_of(4),
        );
        vr
    }

    pub(in crate::mir::lower) fn lower_tuple_lit_into_slots(
        &mut self,
        expr_id: ExprId,
        list_start: u32,
        list_len: u16,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let bare_dest = dest_ty.strip_ref();
        let tuple_ty = if bare_dest.is_tuple() {
            bare_dest
        } else {
            self.infer_expr_agg_info(expr_id)
                .map(|(t, _)| t.strip_ref())
                .unwrap_or(TypeId::UNKNOWN)
        };
        let items = self.table.pod.expr_list(list_start, list_len).to_vec();
        if let Some(tidx) = tuple_ty.tuple_idx() {
            if let Some(layout) = resolve_tuple_layout(self.table, self.all_modules, tidx, 0) {
                self.emit_zero_slots(dest_base, layout.total_slots.max(1));
                let mut last_r = 0u16;
                for (i, eid) in items.into_iter().enumerate() {
                    let Some(elem) = layout.elems.get(i) else {
                        break;
                    };
                    if elem.size_bytes == 0 || elem.ty == TypeId::UNIT || elem.ty == TypeId::NEVER {
                        if let Some((ety, eslots)) = self.infer_expr_agg_info(eid) {
                            let tmp = self.alloc_agg(eslots.max(1));
                            let _ = self.lower_owned_agg_into_slots(eid, tmp, ety);
                        } else {
                            let _ = (self.eval_expr_cb)(self, eid);
                        }
                        continue;
                    }
                    last_r = self.lower_field_into_byte_offset(
                        eid,
                        dest_base,
                        elem.offset_bytes,
                        elem.slot_index,
                        elem.ty,
                    );
                }
                return last_r;
            }
        }
        let mut cursor = 0u16;
        let mut last_r = 0u16;
        for eid in items {
            if let Some((ety, eslots)) = self.infer_expr_agg_info(eid) {
                last_r = self.lower_owned_agg_into_slots(eid, dest_base + cursor, ety);
                cursor = cursor.saturating_add(eslots.max(1));
            } else {
                let vr = (self.eval_expr_cb)(self, eid);
                let sty = self
                    .infer_expr_scalar_ty(eid, 0)
                    .unwrap_or(TypeId::I32);
                if sty != TypeId::UNIT && sty != TypeId::NEVER {
                    self.emit_scalar_stack_store(dest_base + cursor, 0, false, vr, sty);
                    cursor = cursor.saturating_add(self.scalar_slot_count(sty));
                }
                last_r = vr;
            }
        }
        last_r
    }

    pub(in crate::mir::lower) fn lower_closure_as_fn_ptr(
        &mut self,
        closure_idx: u32,
        dest_base: u16,
    ) -> bool {
        let Some((ctable, sym)) =
            resolve_closure_fn_ptr_callee(self.table, self.all_modules, closure_idx)
        else {
            return false;
        };
        let raw_name = ctable.symbols.resolve(sym);
        let full_name = if let Some((_, cprefix, _)) = self.resolve_ast_callee(sym) {
            if let Some(cprefix) = cprefix.filter(|p| !p.is_empty() && !raw_name.contains("::")) {
                format!("{}::{}", cprefix, raw_name)
            } else {
                raw_name.to_string()
            }
        } else if let Some(prefix) = self
            .all_modules
            .iter()
            .find_map(|(pfx, mt)| std::ptr::eq(mt, ctable).then_some(pfx.as_str()))
        {
            if !prefix.is_empty() && !raw_name.contains("::") {
                format!("{}::{}", prefix, raw_name)
            } else {
                raw_name.to_string()
            }
        } else {
            raw_name.to_string()
        };
        let fn_idx = self.intern_callee(&full_name) as u32;
        self.insts.push(MirInst::FnAddr {
            dst_slot: dest_base,
            fn_idx,
        });
        true
    }

    pub(in crate::mir::lower) fn lower_closure_into_slots(
        &mut self,
        closure_idx: u32,
        env_init: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let bare_dest = dest_ty.strip_ref();
        if bare_dest.is_fn_ptr() {
            if !closure_has_captures(self.table, closure_idx)
                && self.lower_closure_as_fn_ptr(closure_idx, dest_base)
            {
                return 0;
            }
            self.emit_zero_slots(dest_base, 2);
            return 0;
        }
        let env_ty = resolve_closure_env_struct(self.table, self.all_modules, closure_idx)
            .and_then(|(ctable, sidx, sdef)| {
                if std::ptr::eq(ctable, self.table) {
                    Some(TypeId::struct_type(sidx as u32))
                } else {
                    let sname = ctable.symbols.resolve(sdef.name);
                    self.table
                        .structs
                        .iter()
                        .position(|s| self.table.symbols.resolve(s.name) == sname)
                        .map(|idx| TypeId::struct_type(idx as u32))
                }
            })
            .unwrap_or(bare_dest);
        if env_init != ExprId::NONE {
            return self.lower_agg_into_slots(env_init, dest_base, env_ty);
        }
        let slots = self
            .agg_type_slots(env_ty)
            .max(self.agg_type_slots(bare_dest))
            .max(1);
        self.emit_zero_slots(dest_base, slots);
        0
    }

    pub(in crate::mir::lower) fn lower_fn_ptr_value_into_slots(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Closure { closure_idx, .. } => {
                if !closure_has_captures(self.table, closure_idx)
                    && self.lower_closure_as_fn_ptr(closure_idx, dest_base)
                {
                    return true;
                }
                false
            }
            ExprView::Var(sym) => {
                if self
                    .agg_vars
                    .get(&sym)
                    .is_some_and(|&(_, sty)| sty.strip_ref().is_fn_ptr())
                {
                    return false;
                }
                if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(sym) {
                    let raw = ctable.symbols.resolve(f.name);
                    let full_name = if let Some(cprefix) =
                        cprefix.filter(|p| !p.is_empty() && !raw.contains("::"))
                    {
                        format!("{}::{}", cprefix, raw)
                    } else {
                        raw.to_string()
                    };
                    let fn_idx = self.intern_callee(&full_name) as u32;
                    self.insts.push(MirInst::FnAddr {
                        dst_slot: dest_base,
                        fn_idx,
                    });
                    return true;
                }
                if !self.var_regs.contains_key(&sym) && !self.agg_vars.contains_key(&sym) {
                    let sym_name = self.table.symbols.resolve(sym);
                    if self
                        .table
                        .functions
                        .iter()
                        .any(|f| self.table.symbols.resolve(f.name) == sym_name)
                        || self.import_aliases.contains_key(sym_name)
                    {
                        let fn_idx = self.intern_callee(sym_name) as u32;
                        self.insts.push(MirInst::FnAddr {
                            dst_slot: dest_base,
                            fn_idx,
                        });
                        return true;
                    }
                }
                false
            }
            ExprView::Cast { expr, .. } => {
                if self.lower_fn_ptr_value_into_slots(expr, dest_base, dest_ty) {
                    return true;
                }
                if let Some((ity, _)) = self.infer_expr_agg_info(expr) {
                    if ity.is_raw_ptr() {
                        let _ = self.lower_raw_ptr_into_slot(expr, dest_base);
                        return true;
                    }
                    if ity.strip_ref().is_fn_ptr() {
                        let _ = self.lower_agg_into_slots(expr, dest_base, dest_ty);
                        return true;
                    }
                }
                let vr = (self.eval_expr_cb)(self, expr);
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: dest_base,
                    addr_reg: vr,
                }));
                true
            }
            ExprView::FnPtrCall {
                fn_expr,
                list_start,
                arg_count,
            } => {
                let _ = self.lower_fn_ptr_call(fn_expr, list_start, arg_count, Some(dest_base));
                true
            }
            _ => false,
        }
    }

    pub(in crate::mir::lower) fn lower_fn_ptr_call(
        &mut self,
        fn_expr: ExprId,
        list_start: u32,
        arg_count: u16,
        sret_dest: Option<u16>,
    ) -> u16 {
        let fn_ptr_ty = self
            .infer_expr_agg_info(fn_expr)
            .map(|(t, _)| t.strip_ref())
            .filter(|t| t.is_fn_ptr())
            .unwrap_or(TypeId::UNKNOWN);
        let sig_pair = fn_ptr_sig_for_ty(self.table, self.all_modules, fn_ptr_ty);

        let fn_ptr_slot = self.alloc_agg(2);
        let _ = self.lower_agg_into_slots(fn_expr, fn_ptr_slot, fn_ptr_ty);

        let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
        if let Some(res) = self.try_lower_c_fn_ptr_call(fn_ptr_ty, fn_ptr_slot, &exprs, sret_dest)
        {
            return res;
        }
        let cnt = exprs.len().min(255);
        let mut entries = vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32); cnt];
        let mut call_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let mut scalar_mut_writebacks: Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)> = Vec::new();

        for i in 0..cnt {
            let arg_eid = exprs[i];
            let spec = sig_pair.and_then(|(st, sig)| {
                sig.param_types.get(i).map(|&raw| {
                    let raw_pty = resolve_mir_type(st, raw);
                    let pty = raw_pty;
                    let is_fat = pty.is_dyn_fat_ptr();
                    let param_is_mut_borrow =
                        !is_fat && pty.borrow_kind() == Some(BorrowKind::Mutable);
                    let param_is_borrowed = !is_fat
                        && (pty.is_explicit_ref() || matches!(pty, TypeId::STR | TypeId::BYTES));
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
            entries[i] = self.marshal_call_arg_with_spec(
                arg_eid,
                spec,
                sig_pair.map(|(st, _)| st),
                &mut call_writebacks,
                &mut scalar_mut_writebacks,
            );
        }

        let sret_call = self
            .infer_fn_ptr_call_agg_info_from_cands(fn_expr, &[fn_ptr_ty])
            .map(|(ret_ty, ret_slots)| {
                let sret_idx = sig_pair
                    .map(|(_, s)| s.param_types.len())
                    .unwrap_or(cnt)
                    .max(cnt);
                let sret_tmp = self.alloc_agg(ret_slots);
                if entries.len() <= sret_idx {
                    entries.resize(sret_idx + 1, CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32));
                }
                entries[sret_idx] = CallArgEntry::new(
                    sret_tmp,
                    CallArgEntry::IS_PTR,
                    CallArgEntry::KIND_PTR,
                );
                (sret_tmp, ret_ty, ret_slots)
            });

        let ret_ty = sig_pair.map(|(st, s)| resolve_mir_type(st, s.return_ty));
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
}
