//! Wave B4 stackless async coroutine state-machine MIR lowering (`async fn`,
//! `async {}`, `.await`, and state-aware `AsyncState` drop emission).

use crate::core::cold_meta::{AsyncMachineMeta, AsyncSuspendVarSpec};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, SymbolId, TypeId};
use crate::mir::agg_help::{
    resolve_mir_type, strip_mut_ref_target, ty_byte_width_and_signed,
};
use crate::mir::b2_meta::{
    find_async_machine_meta, is_async_internal_field_name, resolve_async_state_struct,
};
use crate::mir::drop_lower::emit_set_drop_flag;
use crate::mir::fn_ctx::{AsyncLowerState, FnLowerer};
use crate::mir::ir::{CallArgEntry, MirInst, MirPtrOp};
use crate::mir::lower::sret::compute_scalar_ret_flags;
use crate::mir::sret_scan::{fn_effective_return_ty, fn_uses_agg_sret};

impl<'a> FnLowerer<'a> {
    fn emit_zero_agg_slots(&mut self, base_slot: u16, count: u16) {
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

    fn emit_ptr_read_scalar(&mut self, ptr_slot: u16, byte_offset: u32, ty: TypeId) -> u16 {
        let dst = self.alloc_reg();
        self.emit_ptr_read_scalar_into(dst, ptr_slot, byte_offset, ty);
        dst
    }

    fn emit_ptr_read_scalar_into(&mut self, dst: u16, ptr_slot: u16, byte_offset: u32, ty: TypeId) {
        let bare = self.resolve_mir_ty(ty).strip_ref();
        if bare.is_float() {
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst,
                ptr_slot,
                byte_offset,
                is_f64: bare == TypeId::F64,
            }));
            return;
        }
        let (width_bytes, signed) = ty_byte_width_and_signed(bare).unwrap_or((4, true));
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst,
            ptr_slot,
            byte_offset,
            width_bytes,
            signed,
        }));
    }

    fn emit_ptr_write_scalar(&mut self, ptr_slot: u16, byte_offset: u32, src: u16, ty: TypeId) {
        let bare = self.resolve_mir_ty(ty).strip_ref();
        if bare.is_float() {
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot,
                byte_offset,
                src,
                is_f64: bare == TypeId::F64,
            }));
            return;
        }
        let (width_bytes, _) = ty_byte_width_and_signed(bare).unwrap_or((4, true));
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset,
            src,
            width_bytes,
        }));
    }

    fn offset_ptr_if_nonzero(&mut self, base_ptr_slot: u16, byte_offset: u32) -> u16 {
        if byte_offset == 0 {
            return base_ptr_slot;
        }
        let off_p = self.alloc_agg(2);
        self.emit_offset_bytes(off_p, base_ptr_slot, byte_offset as i32, 0, 1, false);
        off_p
    }

    fn emit_ptr_copy_agg_from_offset(
        &mut self,
        dst_slot: u16,
        base_ptr_slot: u16,
        byte_offset: u32,
        slot_count: u16,
    ) {
        let src_ptr = self.offset_ptr_if_nonzero(base_ptr_slot, byte_offset);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot,
            ptr_slot: src_ptr,
            slot_count: slot_count.max(1),
        }));
    }

    fn emit_ptr_copy_agg_to_offset(
        &mut self,
        base_ptr_slot: u16,
        byte_offset: u32,
        src_slot: u16,
        slot_count: u16,
    ) {
        let dst_ptr = self.offset_ptr_if_nonzero(base_ptr_slot, byte_offset);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
            ptr_slot: dst_ptr,
            src_slot,
            slot_count: slot_count.max(1),
        }));
    }

    /// Handles transparent `Pin::pointer` field projection when `base` is an unwrapped `Pin<P>`.
    pub(in crate::mir::lower) fn try_lower_pin_field_agg(
        &mut self,
        base: ExprId,
        field: SymbolId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if self.table.symbols.resolve(field) != "pointer" {
            return None;
        }
        let bty = self
            .infer_expr_agg_info(base)
            .map(|(t, _)| t)
            .or_else(|| self.infer_expr_scalar_ty(base, 0))?;
        self.is_pin_pointer_field_access(bty, field)
            .then(|| (self.eval_agg_cb)(self, base, dest_base, dest_ty))
    }

    /// Handles transparent `Pin { pointer }` struct literal when `Pin` has no `StructDef`.
    pub(in crate::mir::lower) fn try_lower_pin_struct_init(
        &mut self,
        struct_name: SymbolId,
        list_start: u32,
        list_len: u16,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if list_len != 1 || self.table.symbols.resolve(struct_name) != "Pin" {
            return None;
        }
        let inner = self.table.pod.expr_list(list_start, 1)[0];
        Some((self.eval_agg_cb)(self, inner, dest_base, dest_ty))
    }

    /// Initializes `__AsyncState_N` at `__state = 0` for `ExprView::AsyncBlock`.
    pub(in crate::mir::lower) fn lower_async_block_into_slots(
        &mut self,
        machine_idx: u32,
        env_init: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let state_ty = resolve_async_state_struct(self.table, self.all_modules, machine_idx)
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
            .unwrap_or_else(|| dest_ty.strip_ref());
        let slots = self
            .agg_type_slots(state_ty)
            .max(self.agg_type_slots(TypeId::future_sm(machine_idx)))
            .max(1);
        self.emit_zero_agg_slots(dest_base, slots);
        if env_init != ExprId::NONE {
            return (self.eval_agg_cb)(self, env_init, dest_base, state_ty);
        }
        0
    }

    /// Returns `true` when `func` in `ctable` is a synthesized async state-machine `poll` body
    /// (must never be AST-inlined before state-machine lowering).
    pub(in crate::mir::lower) fn is_async_poll_fn_def(
        &self,
        ctable: &crate::core::pod_ast::AstTable,
        func: &FunctionDef,
    ) -> bool {
        let machines = ctable.cold.pools().async_machines;
        if machines.is_empty() {
            return false;
        }
        let fn_name = ctable.symbols.resolve(func.name);
        machines.iter().any(|m| {
            m.poll_fn_name == func.name || ctable.symbols.resolve(m.poll_fn_name) == fn_name
        })
    }

    fn match_async_poll_fn(&self, func: &FunctionDef) -> Option<(u32, AsyncMachineMeta)> {
        let machines = self.table.cold.pools().async_machines;
        if machines.is_empty() {
            return None;
        }
        let fn_idx = self
            .table
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .map(|i| i as u32);
        let fn_name = self.table.symbols.resolve(func.name);
        for meta in machines {
            let idx_match = fn_idx.is_some() && meta.poll_fn_idx == fn_idx;
            let name_match = meta.poll_fn_name == func.name
                || self.table.symbols.resolve(meta.poll_fn_name) == fn_name;
            if idx_match || name_match {
                return Some((meta.machine_idx, meta.clone()));
            }
        }
        None
    }

    /// Lowers a synthesized `AsyncMachineMeta::poll_fn_name` coroutine body into
    /// a stackless state-machine MIR function if `func` matches an async machine.
    ///
    /// Returns `Some(ret_reg)` when handled as an async state machine, or `None`
    /// for ordinary functions (zero overhead when `async_machines` is empty).
    pub(in crate::mir::lower) fn try_compile_async_poll_fn(
        &mut self,
        func: &FunctionDef,
    ) -> Option<u16> {
        let (machine_idx, meta) = self.match_async_poll_fn(func)?;
        let (_, sidx, sdef) =
            resolve_async_state_struct(self.table, self.all_modules, machine_idx)?;
        let state_fields = sdef.fields.clone();
        let state_struct_ty = TypeId::struct_type(sidx as u32);

        let self_ptr_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
            ptr_slot: self_ptr_slot,
            param_idx: 0,
        }));
        if let Some(&(self_sym, _)) = func.params.first() {
            self.mut_ptr_vars
                .insert(self_sym, (self_ptr_slot, state_struct_ty));
        }

        let cx_ptr_slot = if func.params.len() >= 2 {
            let (cx_sym, raw_cx_ty) = func.params[1];
            let cx_ty = self.resolve_mir_ty(raw_cx_ty);
            let slot = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: slot,
                param_idx: 1,
            }));
            self.var_tys.insert(cx_sym, cx_ty);
            let cx_bare = strip_mut_ref_target(cx_ty);
            self.mut_ptr_vars.insert(cx_sym, (slot, cx_bare));
            Some(slot)
        } else {
            None
        };

        self.emit_sret_entry_load(func);
        let poll_ret_ty = resolve_mir_type(self.table, func.return_ty);
        let (ready_disc, pending_disc, poll_out_opt) =
            self.resolve_poll_enum_discr(self.table, poll_ret_ty);
        let out_ty = resolve_mir_type(self.table, poll_out_opt.unwrap_or(meta.output_ty));

        let mut resume_labels = Vec::with_capacity(meta.suspend_count as usize);
        for _ in 0..meta.suspend_count {
            resume_labels.push(self.alloc_label());
        }
        let stage_0_lbl = self.alloc_label();
        let trap_lbl = self.alloc_label();

        self.async_ctx = Some(AsyncLowerState {
            machine_idx,
            self_ptr_slot,
            cx_ptr_slot,
            state_struct_idx: sidx,
            out_ty,
            ready_disc,
            pending_disc,
            resume_labels: resume_labels.clone(),
        });

        self.load_async_entry_captures(self_ptr_slot, sidx, &state_fields, false);

        let state_reg = self.emit_ptr_read_scalar(self_ptr_slot, 0, TypeId::I32);
        self.emit_jump_if_eq_imm(state_reg, 0, stage_0_lbl);
        for (sid, &rlbl) in resume_labels.iter().enumerate() {
            self.emit_jump_if_eq_imm(state_reg, (sid as i32) + 1, rlbl);
        }
        self.insts.push(MirInst::Jump(trap_lbl));

        self.insts.push(MirInst::Label(stage_0_lbl));
        self.load_async_entry_captures(self_ptr_slot, sidx, &state_fields, true);

        let tail_expr_opt = if func.stmt_len > 0 {
            match self
                .table
                .pod
                .stmt_node(StmtId(func.stmt_start + func.stmt_len as u32 - 1))
            {
                Some((StmtView::Expr(tail_e), _)) => Some(tail_e),
                _ => None,
            }
        } else {
            None
        };

        if let Some(tail_e) = tail_expr_opt {
            let _ = (self.eval_stmts_cb)(
                self,
                func.stmt_start as usize,
                (func.stmt_len as usize).saturating_sub(1),
                false,
            );
            if !matches!(self.insts.last(), Some(MirInst::Ret { .. })) {
                let _ = self.emit_async_ready_return(tail_e, true);
            }
        } else {
            let _ = (self.eval_stmts_cb)(self, func.stmt_start as usize, func.stmt_len as usize, false);
            if !matches!(self.insts.last(), Some(MirInst::Ret { .. })) {
                let _ = self.emit_async_ready_unit_return();
            }
        }

        self.insts.push(MirInst::Label(trap_lbl));
        let trap_ret = self.emit_async_tag_only_poll(pending_disc);
        self.insts.push(MirInst::Ret { src: trap_ret });
        Some(trap_ret)
    }

    fn load_async_entry_captures(
        &mut self,
        self_ptr_slot: u16,
        state_struct_idx: usize,
        fields: &[crate::core::pod_ast::StructFieldDef],
        stage0_only: bool,
    ) {
        for (fi, f) in fields.iter().enumerate() {
            let fname = self.table.symbols.resolve(f.name);
            if fi == 0 || is_async_internal_field_name(fname) {
                continue;
            }
            let raw_fty = self.resolve_mir_ty(f.ty);
            let fborrow = self.table.struct_field_borrow(state_struct_idx, fi);
            let fty = match (fborrow, raw_fty.borrow_kind()) {
                (Some(bk), None) => TypeId::ref_of_elem(raw_fty, bk),
                _ => raw_fty,
            };
            let is_mut_ref = fty.borrow_kind() == Some(BorrowKind::Mutable) && !fty.is_dyn_fat_ptr();
            let is_ptr_or_fn = (fty.is_raw_ptr() && !fty.is_dyn_fat_ptr()) || fty.is_fn_ptr();
            let is_borrowed_agg = !is_mut_ref
                && !is_ptr_or_fn
                && self.is_agg_ty(fty)
                && fty.borrow_kind() == Some(BorrowKind::Shared)
                && !fty.is_dyn_fat_ptr();
            let needs_stage0_state = if is_mut_ref || is_ptr_or_fn || is_borrowed_agg {
                false
            } else if self.is_agg_ty(fty) {
                self.drop_resource_for_ty(0, fty).is_some() || self.reassigned_vars.contains(&f.name)
            } else {
                self.addr_taken_scalars.contains(&f.name)
                    || self.reassigned_vars.contains(&f.name)
            };
            if needs_stage0_state != stage0_only {
                continue;
            }
            self.var_tys.insert(f.name, fty);
            if is_mut_ref {
                let ptr_slot = self.alloc_agg(2);
                self.emit_ptr_copy_agg_from_offset(ptr_slot, self_ptr_slot, f.offset_bytes, 2);
                self.mut_ptr_vars
                    .insert(f.name, (ptr_slot, strip_mut_ref_target(fty)));
                continue;
            }
            if is_ptr_or_fn {
                let ptr_slot = self.alloc_agg(2);
                self.emit_ptr_copy_agg_from_offset(ptr_slot, self_ptr_slot, f.offset_bytes, 2);
                self.agg_vars.insert(f.name, (ptr_slot, fty));
                self.agg_var_slots.insert(f.name, 2);
                continue;
            }
            if self.is_agg_ty(fty) {
                let slots = self.agg_type_slots(fty).max(1);
                let local_slot = self.alloc_agg(slots);
                self.emit_ptr_copy_agg_from_offset(local_slot, self_ptr_slot, f.offset_bytes, slots);
                self.agg_vars.insert(f.name, (local_slot, fty));
                self.agg_var_slots.insert(f.name, slots);
                if is_borrowed_agg {
                    self.ref_agg_vars.insert(f.name);
                } else {
                    self.var_scope_depths.insert(f.name, 0);
                    self.register_var_drops_with_flags(f.name, local_slot, fty);
                }
                continue;
            }
            let vr = self.emit_ptr_read_scalar(self_ptr_slot, f.offset_bytes, fty);
            let is_multi_scalar = fty.strip_ref().is_float() || fty.strip_ref().is_64bit_int();
            if self.addr_taken_scalars.contains(&f.name)
                || (is_multi_scalar && self.reassigned_vars.contains(&f.name))
            {
                let slots = self.scalar_slot_count(fty);
                let sslot = self.alloc_agg(slots);
                self.emit_scalar_stack_store(sslot, 0, false, vr, fty);
                self.scalar_addr_slots.insert(f.name, sslot);
            } else {
                self.var_regs.insert(f.name, vr);
            }
        }
    }

    fn emit_set_async_state_imm(&mut self, self_ptr_slot: u16, state: i32) {
        let st_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: st_r, imm: state });
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot: self_ptr_slot,
            byte_offset: 0,
            src: st_r,
            width_bytes: 4,
        }));
    }

    fn emit_async_tag_only_poll(&mut self, disc: i32) -> u16 {
        let tag_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: tag_r, imm: disc });
        if let Some((sret_ptr, _, ret_slots)) = self.sret_target {
            let local = self.alloc_agg(ret_slots.max(1));
            self.emit_zero_agg_slots(local, ret_slots.max(1));
            self.insts.push(MirInst::StackStore {
                base_slot: local,
                index_reg: 0,
                has_index: false,
                src: tag_r,
            });
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: sret_ptr,
                src_slot: local,
                slot_count: ret_slots.max(1),
            }));
        }
        tag_r
    }

    /// Emits `self.__state = -1` and returns `Poll::Ready(())` for async unit completion.
    pub(in crate::mir::lower) fn emit_async_ready_unit_return(&mut self) -> u16 {
        let Some(ctx) = self.async_ctx.clone() else {
            return 0;
        };
        self.flush_top_stmt_temp_drops();
        self.pop_drops();
        self.emit_set_async_state_imm(ctx.self_ptr_slot, -1);
        let tag_r = self.emit_async_tag_only_poll(ctx.ready_disc);
        self.emit_mut_ref_param_writebacks();
        self.insts.push(MirInst::Ret { src: tag_r });
        tag_r
    }

    /// Evaluates `expr` (as `Out`), sets `self.__state = -1`, drops locals, and returns `Poll::Ready(val)`.
    pub(in crate::mir::lower) fn emit_async_ready_return(
        &mut self,
        expr: ExprId,
        is_tail: bool,
    ) -> u16 {
        let Some(ctx) = self.async_ctx.clone() else {
            return 0;
        };
        let out_ty = self.resolve_mir_ty(ctx.out_ty);
        if out_ty == TypeId::UNIT || out_ty == TypeId::NEVER {
            let _ = (self.eval_expr_cb)(self, expr);
            if is_tail {
                return self.emit_async_ready_unit_return();
            }
            self.emit_drops_from(0);
            self.emit_set_async_state_imm(ctx.self_ptr_slot, -1);
            let tag_r = self.emit_async_tag_only_poll(ctx.ready_disc);
            self.emit_mut_ref_param_writebacks();
            self.insts.push(MirInst::Ret { src: tag_r });
            return tag_r;
        }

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

        let is_mut_out = out_ty.borrow_kind() == Some(BorrowKind::Mutable) && !out_ty.is_dyn_fat_ptr();
        let is_agg_out = self.is_agg_ty(out_ty);

        let tag_r = self.alloc_reg();
        if let Some((sret_ptr, _, ret_slots)) = self.sret_target {
            let local = self.alloc_agg(ret_slots.max(2));
            self.emit_zero_agg_slots(local, ret_slots.max(2));
            if is_mut_out {
                (self.store_mut_ptr_cb)(self, expr, local + 1);
            } else if is_agg_out {
                let _ = self.lower_owned_agg_into_slots(expr, local + 1, out_ty);
            } else {
                let val_r = (self.eval_expr_cb)(self, expr);
                self.emit_scalar_stack_store(local + 1, 0, false, val_r, out_ty);
            }
            self.insts.push(MirInst::LoadImm {
                dst: tag_r,
                imm: ctx.ready_disc,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: local,
                index_reg: 0,
                has_index: false,
                src: tag_r,
            });
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: sret_ptr,
                src_slot: local,
                slot_count: ret_slots.max(2),
            }));
        } else {
            let _ = (self.eval_expr_cb)(self, expr);
            self.insts.push(MirInst::LoadImm {
                dst: tag_r,
                imm: ctx.ready_disc,
            });
        }

        if is_tail {
            self.flush_top_stmt_temp_drops();
            if moved_ret_sym.is_some() {
                self.emit_drops_from_excluding(0, moved_ret_sym);
                self.drop_tracker.frames.clear();
            } else {
                self.pop_drops();
            }
        } else {
            self.emit_drops_from_excluding(0, moved_ret_sym);
        }

        self.emit_set_async_state_imm(ctx.self_ptr_slot, -1);
        self.emit_mut_ref_param_writebacks();
        self.insts.push(MirInst::Ret { src: tag_r });
        tag_r
    }

    fn spill_suspend_vars_before_await(&mut self, self_ptr_slot: u16, vars: &[AsyncSuspendVarSpec]) {
        for sv in vars {
            let sv_ty = self.resolve_mir_ty(sv.ty);
            if let Some(&(ptr_slot, _)) = self.mut_ptr_vars.get(&sv.name) {
                self.emit_ptr_copy_agg_to_offset(self_ptr_slot, sv.slot_offset, ptr_slot, 2);
                continue;
            }
            if let Some(&(src_slot, agg_ty)) = self.agg_vars.get(&sv.name) {
                let slots = self
                    .agg_var_slots
                    .get(&sv.name)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(agg_ty))
                    .max(1);
                self.emit_ptr_copy_agg_to_offset(self_ptr_slot, sv.slot_offset, src_slot, slots);
                continue;
            }
            if let Some(&sslot) = self.scalar_addr_slots.get(&sv.name) {
                let vr = self.emit_scalar_stack_load(sslot, 0, false, sv_ty);
                self.emit_ptr_write_scalar(self_ptr_slot, sv.slot_offset, vr, sv_ty);
                continue;
            }
            if let Some(&vr) = self.var_regs.get(&sv.name) {
                self.emit_ptr_write_scalar(self_ptr_slot, sv.slot_offset, vr, sv_ty);
            }
        }
    }

    fn reload_suspend_vars_after_await(&mut self, self_ptr_slot: u16, vars: &[AsyncSuspendVarSpec]) {
        for sv in vars {
            let sv_ty = self.resolve_mir_ty(sv.ty);
            if let Some(&(ptr_slot, _)) = self.mut_ptr_vars.get(&sv.name) {
                self.emit_ptr_copy_agg_from_offset(ptr_slot, self_ptr_slot, sv.slot_offset, 2);
                continue;
            }
            if let Some(&(dst_slot, agg_ty)) = self.agg_vars.get(&sv.name) {
                let slots = self
                    .agg_var_slots
                    .get(&sv.name)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(agg_ty))
                    .max(1);
                self.emit_ptr_copy_agg_from_offset(dst_slot, self_ptr_slot, sv.slot_offset, slots);
                let mut flags_to_set = Vec::new();
                for (&(sym, _, _), &fslot) in &self.var_drop_flags {
                    if sym == sv.name
                        && !self
                            .drop_tracker
                            .find_entries_in_range(sym, dst_slot, dst_slot.saturating_add(slots))
                            .is_empty()
                    {
                        flags_to_set.push(fslot);
                    }
                }
                for fslot in flags_to_set {
                    emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 1);
                }
                continue;
            }
            if let Some(&sslot) = self.scalar_addr_slots.get(&sv.name) {
                let vr = self.emit_ptr_read_scalar(self_ptr_slot, sv.slot_offset, sv_ty);
                self.emit_scalar_stack_store(sslot, 0, false, vr, sv_ty);
                continue;
            }
            if let Some(&vr) = self.var_regs.get(&sv.name) {
                self.emit_ptr_read_scalar_into(vr, self_ptr_slot, sv.slot_offset, sv_ty);
            }
        }
    }

    fn resolve_sub_future_field(
        &self,
        state_struct_idx: usize,
        suspend_id: u16,
    ) -> Option<(u32, TypeId)> {
        let sdef = self.table.structs.get(state_struct_idx)?;
        let exact = format!("__await_fut_{}", suspend_id);
        if let Some(f) = sdef
            .fields
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == exact)
        {
            return Some((f.offset_bytes, self.resolve_mir_ty(f.ty)));
        }
        let mut await_idx = 0u16;
        for f in &sdef.fields {
            if self.table.symbols.resolve(f.name).starts_with("__await_fut_") {
                if await_idx == suspend_id {
                    return Some((f.offset_bytes, self.resolve_mir_ty(f.ty)));
                }
                await_idx += 1;
            }
        }
        None
    }

    fn qualify_callee_name_from(
        &self,
        ctable: &AstTable,
        cprefix: Option<&str>,
        sym: SymbolId,
    ) -> String {
        let raw = ctable.symbols.resolve(sym);
        if let Some(pfx) = cprefix.filter(|p| !p.is_empty() && !raw.contains("::")) {
            format!("{}::{}", pfx, raw)
        } else {
            raw.to_string()
        }
    }

    /// Lowers `ExprView::Await { future_expr, suspend_id }` inside an async state machine `poll`.
    pub(in crate::mir::lower) fn lower_await_expr(
        &mut self,
        future_expr: ExprId,
        suspend_id: u16,
        sret_dest: Option<(u16, TypeId)>,
    ) -> u16 {
        let Some(ctx) = self.async_ctx.clone() else {
            return (self.eval_expr_cb)(self, future_expr);
        };
        let (fut_offset_bytes, field_fut_ty) = self
            .resolve_sub_future_field(ctx.state_struct_idx, suspend_id)
            .unwrap_or((0, TypeId::UNKNOWN));
        let inferred_fut_ty = self
            .infer_expr_agg_info(future_expr)
            .map(|(t, _)| t)
            .or_else(|| self.infer_expr_scalar_ty(future_expr, 0))
            .map(|t| self.resolve_mir_ty(t))
            .filter(|&t| t != TypeId::UNKNOWN)
            .unwrap_or(field_fut_ty);
        let fut_ty = if inferred_fut_ty != TypeId::UNKNOWN {
            inferred_fut_ty
        } else {
            field_fut_ty
        };
        let fut_slots = self.agg_type_slots(fut_ty).max(1);

        if self.is_agg_ty(fut_ty) {
            let fut_tmp = self.alloc_agg(fut_slots);
            let _ = self.lower_owned_agg_into_slots(future_expr, fut_tmp, fut_ty);
            self.emit_ptr_copy_agg_to_offset(ctx.self_ptr_slot, fut_offset_bytes, fut_tmp, fut_slots);
        } else {
            let fut_r = (self.eval_expr_cb)(self, future_expr);
            self.emit_ptr_write_scalar(ctx.self_ptr_slot, fut_offset_bytes, fut_r, fut_ty);
        }

        let live_vars: Vec<AsyncSuspendVarSpec> =
            find_async_machine_meta(self.table, self.all_modules, ctx.machine_idx)
                .map(|(_, m)| {
                    m.suspend_vars
                        .iter()
                        .copied()
                        .filter(|sv| sv.def_stage <= suspend_id && sv.last_use_stage > suspend_id)
                        .collect()
                })
                .unwrap_or_default();
        self.spill_suspend_vars_before_await(ctx.self_ptr_slot, &live_map_dedup(&live_vars));

        let resume_lbl = ctx
            .resume_labels
            .get(suspend_id as usize)
            .copied()
            .unwrap_or_else(|| self.alloc_label());
        self.insts.push(MirInst::Label(resume_lbl));

        let sub_fut_ptr = self.alloc_agg(2);
        self.emit_offset_bytes(
            sub_fut_ptr,
            ctx.self_ptr_slot,
            fut_offset_bytes as i32,
            0,
            1,
            false,
        );

        let (sub_call_reg, poll_ret_slot_opt, sub_pending_disc, sub_out_ty) =
            self.emit_sub_future_poll_call(sub_fut_ptr, ctx.cx_ptr_slot, fut_ty);

        let tag_reg = if let Some((pslot, _, _)) = poll_ret_slot_opt {
            let tr = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: tr,
                base_slot: pslot,
                index_reg: 0,
                has_index: false,
            });
            tr
        } else {
            sub_call_reg
        };

        let pend_imm = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: pend_imm,
            imm: sub_pending_disc,
        });
        let is_pending = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: is_pending,
            lhs: tag_reg,
            rhs: pend_imm,
        });
        let ready_lbl = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_pending,
            target_label: ready_lbl,
        });

        self.emit_set_async_state_imm(ctx.self_ptr_slot, (suspend_id as i32) + 1);
        let pend_ret = self.emit_async_tag_only_poll(ctx.pending_disc);
        self.emit_mut_ref_param_writebacks();
        self.insts.push(MirInst::Ret { src: pend_ret });

        self.insts.push(MirInst::Label(ready_lbl));
        let mut out_reg = 0u16;
        if sub_out_ty != TypeId::UNIT && sub_out_ty != TypeId::NEVER {
            if let Some((pslot, _, _)) = poll_ret_slot_opt {
                if let Some((dbase, dty)) = sret_dest {
                    let oslots = self.agg_type_slots(dty).max(1);
                    let _ = self.copy_agg_slots(pslot + 1, dbase, oslots);
                } else if self.is_agg_ty(sub_out_ty) {
                    let oslots = self.agg_type_slots(sub_out_ty).max(1);
                    let tmp = self.alloc_agg(oslots);
                    let _ = self.copy_agg_slots(pslot + 1, tmp, oslots);
                    self.push_stmt_temp_drop(tmp, sub_out_ty, None);
                } else {
                    out_reg = self.emit_scalar_stack_load(pslot + 1, 0, false, sub_out_ty);
                }
            }
        }

        if self.drop_resource_for_ty(0, fut_ty).is_some() {
            let drop_tmp = self.alloc_agg(fut_slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: drop_tmp,
                ptr_slot: sub_fut_ptr,
                slot_count: fut_slots,
            }));
            if let Some(res) = self.drop_resource_for_ty(drop_tmp, fut_ty) {
                self.emit_drop_resource(res, 0);
            }
        }

        self.reload_suspend_vars_after_await(ctx.self_ptr_slot, &live_map_dedup(&live_vars));
        out_reg
    }

    fn emit_sub_future_poll_call(
        &mut self,
        sub_fut_ptr: u16,
        cx_ptr_slot: Option<u16>,
        fut_ty: TypeId,
    ) -> (u16, Option<(u16, TypeId, u16)>, i32, TypeId) {
        let cx_arg_slot = cx_ptr_slot.unwrap_or_else(|| self.alloc_agg(2));
        if fut_ty.is_dyn_fat_ptr() {
            let fat_slot = self.alloc_agg(4);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: fat_slot,
                ptr_slot: sub_fut_ptr,
                slot_count: 4,
            }));
            let fn_ptr_slot = self.alloc_agg(2);
            self.insts.push(MirInst::VTableLoadMethod {
                dst_fn_slot: fn_ptr_slot,
                vtable_ptr_slot: fat_slot + 2,
                method_slot: 0,
            });
            let mut entries = vec![
                CallArgEntry::new(
                    fat_slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                ),
                CallArgEntry::new(
                    cx_arg_slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                ),
            ];
            let mut sub_out_ty = TypeId::UNIT;
            let mut sub_pending_disc = 1i32;
            let mut sret_opt = None;
            let mut ret_flags = 0u8;
            for vt in self.table.cold.pools().vtable_specs {
                if vt.dyn_ty == fut_ty || vt.dyn_ty.strip_ref() == fut_ty.strip_ref() {
                    if let Some(&m0) = vt.method_fn_names.first() {
                        if let Some((ctable, _, poll_fn)) = self.resolve_ast_callee(m0) {
                            let rty = fn_effective_return_ty(ctable, poll_fn);
                            let (_, pdisc, out_o) = self.resolve_poll_enum_discr(ctable, rty);
                            sub_pending_disc = pdisc;
                            sub_out_ty = out_o.unwrap_or(TypeId::UNIT);
                            ret_flags = compute_scalar_ret_flags(rty);
                            if let Some((crt, rslots)) =
                                fn_uses_agg_sret(ctable, self.all_modules, poll_fn)
                            {
                                let sret_tmp = self.alloc_agg(rslots);
                                entries.push(CallArgEntry::new(
                                    sret_tmp,
                                    CallArgEntry::IS_PTR,
                                    CallArgEntry::KIND_PTR,
                                ));
                                let lty = self
                                    .map_callee_agg_type(ctable, crt)
                                    .map(|(t, _)| t)
                                    .unwrap_or(crt);
                                sret_opt = Some((sret_tmp, lty, rslots));
                            }
                            break;
                        }
                    }
                }
            }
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
            return (d, sret_opt, sub_pending_disc, sub_out_ty);
        }

        let Some((ctable, cprefix, poll_fn)) = self.resolve_future_poll_callee(fut_ty) else {
            let d = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: d, imm: 0 });
            return (d, None, 1, TypeId::UNIT);
        };
        let full_name = self.qualify_callee_name_from(ctable, cprefix, poll_fn.name);
        let param_count = poll_fn.params.len();
        let raw_ret_ty = fn_effective_return_ty(ctable, poll_fn);
        let (_, sub_pending_disc, out_opt) = self.resolve_poll_enum_discr(ctable, raw_ret_ty);
        let sub_out_ty = resolve_mir_type(ctable, out_opt.unwrap_or(TypeId::UNIT));
        let sret_info = fn_uses_agg_sret(ctable, self.all_modules, poll_fn).map(|(crt, rslots)| {
            let lty = self
                .map_callee_agg_type(ctable, crt)
                .map(|(t, _)| t)
                .unwrap_or(crt);
            (lty, rslots)
        });
        let ret_flags = compute_scalar_ret_flags(raw_ret_ty);

        let mut entries = Vec::with_capacity(3);
        entries.push(CallArgEntry::new(
            sub_fut_ptr,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        ));
        if param_count >= 2 {
            entries.push(CallArgEntry::new(
                cx_arg_slot,
                CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                CallArgEntry::KIND_PTR,
            ));
        }
        let sret_opt = sret_info.map(|(lty, rslots)| {
            let sret_tmp = self.alloc_agg(rslots);
            entries.push(CallArgEntry::new(
                sret_tmp,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
            (sret_tmp, lty, rslots)
        });

        let callee_idx = self.intern_callee(&full_name);
        let d = self.alloc_reg();
        self.emit_call_with_entries(d, callee_idx, &entries, ret_flags);
        (d, sret_opt, sub_pending_disc, sub_out_ty)
    }
}

fn live_map_dedup(vars: &[AsyncSuspendVarSpec]) -> Vec<AsyncSuspendVarSpec> {
    let mut seen = Vec::with_capacity(vars.len());
    for &sv in vars {
        if !seen.iter().any(|x: &AsyncSuspendVarSpec| x.name == sv.name) {
            seen.push(sv);
        }
    }
    seen
}
