//! Raw pointer expression and lvalue address lowering
//! for [super::super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::resolve_nested_agg_slot;
use crate::mir::lower::expr_aux::d5_lower::resolve_composite_field_layout_d5 as resolve_composite_field_layout;
use crate::mir::fn_ctx::a3_meta::{extract_ordering_mir, parse_atomic_callee_mir};
use crate::mir::fn_ctx::{strip_ptr_callee_prefix, FnLowerer};
use crate::mir::ir::{AtomicOrdering, MirAtomicOp, MirInst, MirPtrOp};

impl<'a> FnLowerer<'a> {
    #[inline]
    pub(in crate::mir) fn emit_addr_of_slot(&mut self, ptr_slot: u16, base_slot: u16) {
        self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
            ptr_slot,
            base_slot,
            index_reg: 0,
            has_index: false,
        }));
    }

    #[inline]
    pub(in crate::mir::lower) fn offset_ptr_slot_by_bytes(
        &mut self,
        ptr_slot: u16,
        offset_bytes: u32,
    ) -> u16 {
        if offset_bytes == 0 {
            return ptr_slot;
        }
        let np = self.alloc_agg(2);
        self.emit_offset_bytes(np, ptr_slot, offset_bytes as i32, 0, 1, false);
        np
    }

    pub(in crate::mir::lower) fn lower_lvalue_addr_into_slot(
        &mut self,
        target: ExprId,
        dst_ptr_slot: u16,
    ) -> Option<TypeId> {
        let view = self.table.pod.expr_node(target).map(|(v, _)| v)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                if let Some(&(bslot, bty)) = self.agg_vars.get(&sym) {
                    self.emit_addr_of_slot(dst_ptr_slot, bslot);
                    return Some(bty);
                }
                if let Some(&sslot) = self.scalar_addr_slots.get(&sym) {
                    let vty = self.var_tys.get(&sym).copied().unwrap_or(TypeId::I32);
                    self.emit_addr_of_slot(dst_ptr_slot, sslot);
                    return Some(vty);
                }
                if let Some(&(pslot, bare_ty)) = self.mut_ptr_vars.get(&sym) {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                        dst_ptr_slot,
                        src_ptr_slot: pslot,
                    }));
                    return Some(bare_ty);
                }
                if let Some(po) = self.ptr_origins.get(&sym).copied() {
                    let vty = self.var_tys.get(&sym).copied().unwrap_or(TypeId::I32);
                    match po {
                        crate::mir::fn_ctx::PtrOrigin::AggSlot(slot) => {
                            self.emit_addr_of_slot(dst_ptr_slot, slot);
                        }
                        crate::mir::fn_ctx::PtrOrigin::VReg(vr) => {
                            let slots = self.scalar_slot_count(vty);
                            let sslot = self.alloc_agg(slots);
                            self.emit_scalar_stack_store(sslot, 0, false, vr, vty);
                            self.emit_addr_of_slot(dst_ptr_slot, sslot);
                        }
                    }
                    return Some(vty);
                }
                if let Some(&vr) = self.var_regs.get(&sym) {
                    let vty = self.var_tys.get(&sym).copied().unwrap_or(TypeId::I32);
                    let slots = self.scalar_slot_count(vty);
                    let sslot = self.alloc_agg(slots);
                    self.emit_scalar_stack_store(sslot, 0, false, vr, vty);
                    self.emit_addr_of_slot(dst_ptr_slot, sslot);
                    return Some(vty);
                }
                None
            }
            ExprView::BorrowField { base, field, .. } => {
                let (bslot, sty, is_mut_p) = if let Some(&(ps, bt)) = self.mut_ptr_vars.get(&base) {
                    (ps, bt, true)
                } else if let Some(&(bs, bt)) = self.agg_vars.get(&base) {
                    (bs, bt, false)
                } else {
                    return None;
                };
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                let base_p = if is_mut_p {
                    bslot
                } else {
                    let bp = self.alloc_agg(2);
                    self.emit_addr_of_slot(bp, bslot);
                    bp
                };
                if layout.offset_bytes == 0 {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                        dst_ptr_slot,
                        src_ptr_slot: base_p,
                    }));
                } else {
                    self.emit_offset_bytes(
                        dst_ptr_slot,
                        base_p,
                        layout.offset_bytes as i32,
                        0,
                        1,
                        false,
                    );
                }
                Some(layout.ty)
            }
            ExprView::Deref(inner) => {
                if let Some((pty, _)) = self.infer_expr_agg_info(inner) {
                    if pty.is_raw_ptr() && !pty.is_dyn_fat_ptr() {
                        let res = self.lower_raw_ptr_into_slot(inner, dst_ptr_slot);
                        return res
                            .and_then(|t| t.strip_one_raw_ptr().map(|(et, _)| et))
                            .or(Some(TypeId::I32));
                    }
                }
                if let Some((pslot, bare_ty)) = self.resolve_indirect_target(inner) {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                        dst_ptr_slot,
                        src_ptr_slot: pslot,
                    }));
                    return Some(bare_ty);
                }
                self.lower_lvalue_addr_into_slot(inner, dst_ptr_slot)
            }
            ExprView::FieldAccess { base, field } => {
                let base_p = self.alloc_agg(2);
                let base_ty = self.lower_lvalue_addr_into_slot(base, base_p)?;
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, base_ty, field);
                if layout.offset_bytes == 0 {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                        dst_ptr_slot,
                        src_ptr_slot: base_p,
                    }));
                } else {
                    self.emit_offset_bytes(
                        dst_ptr_slot,
                        base_p,
                        layout.offset_bytes as i32,
                        0,
                        1,
                        false,
                    );
                }
                Some(layout.ty)
            }
            ExprView::ArrayIndex { base, index } => {
                let &(bslot, bty) = self.agg_vars.get(&base)?;
                let ir = (self.eval_expr_cb)(self, index);
                match bty.classify() {
                    TypeKind::Vec(elem_ty) => {
                        let stride_slots = self.vec_elem_stride(elem_ty);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfVecElem {
                            ptr_slot: dst_ptr_slot,
                            vec_slot: bslot,
                            index_reg: ir,
                            stride_slots,
                        }));
                        Some(elem_ty)
                    }
                    TypeKind::Array(elem_ty, _) => {
                        let (elem_bytes, _) = self.resolve_type_layout(elem_ty);
                        let base_p = self.alloc_agg(2);
                        self.emit_addr_of_slot(base_p, bslot);
                        self.emit_offset_bytes(
                            dst_ptr_slot,
                            base_p,
                            0,
                            ir,
                            elem_bytes.max(1),
                            true,
                        );
                        Some(elem_ty)
                    }
                    TypeKind::ArrayI32(_) => {
                        let base_p = self.alloc_agg(2);
                        self.emit_addr_of_slot(base_p, bslot);
                        self.emit_offset_bytes(dst_ptr_slot, base_p, 0, ir, 4, true);
                        Some(TypeId::I32)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(in crate::mir) fn lower_raw_ptr_into_slot(
        &mut self,
        expr_id: ExprId,
        dst_ptr_slot: u16,
    ) -> Option<TypeId> {
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                if let Some(&(src_slot, ty)) = self.agg_vars.get(&sym) {
                    if ty.is_raw_ptr() && !ty.is_dyn_fat_ptr() {
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                            dst_ptr_slot,
                            src_ptr_slot: src_slot,
                        }));
                        return Some(ty);
                    }
                }
                if let Some((ty, _)) = self.infer_expr_agg_info(expr_id) {
                    let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, ty);
                    return Some(ty);
                }
                None
            }
            ExprView::RawAddrOf { target, is_mut } => {
                let inner_ty = self
                    .lower_lvalue_addr_into_slot(target, dst_ptr_slot)
                    .unwrap_or(TypeId::I32)
                    .strip_ref();
                Some(TypeId::raw_ptr_of(inner_ty, is_mut))
            }
            ExprView::Transmute { target_ty, .. } => {
                let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, target_ty);
                Some(target_ty)
            }
            ExprView::Cast { expr, ty } => {
                if let Some((src_view, _)) = self.table.pod.expr_node(expr) {
                    if matches!(src_view, ExprView::IntLit(0)) {
                        let zr = self.alloc_reg();
                        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                            dst_ptr_slot,
                            addr_reg: zr,
                        }));
                        return Some(ty);
                    }
                    if matches!(
                        src_view,
                        ExprView::Borrow { .. } | ExprView::BorrowField { .. }
                    ) {
                        let inner_ty = self
                            .lower_lvalue_addr_into_slot(expr, dst_ptr_slot)
                            .unwrap_or(TypeId::I32);
                        return Some(if ty.is_raw_ptr() {
                            ty
                        } else {
                            TypeId::raw_ptr_of(inner_ty.strip_ref(), false)
                        });
                    }
                }
                if self
                    .infer_expr_agg_info(expr)
                    .is_some_and(|(st, _)| st.is_raw_ptr() && !st.is_dyn_fat_ptr())
                {
                    let _ = self.lower_raw_ptr_into_slot(expr, dst_ptr_slot);
                    return Some(ty);
                }
                let addr_reg = (self.eval_expr_cb)(self, expr);
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot,
                    addr_reg,
                }));
                Some(ty)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                let raw_args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                if self
                    .try_lower_atomic_raw_ptr_call(cname, &raw_args, dst_ptr_slot)
                    .is_some()
                {
                    return self.infer_expr_agg_info(expr_id).map(|(t, _)| t);
                }
                if let Some(pm) = strip_ptr_callee_prefix(cname) {
                    let args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                    match pm {
                        "null" | "null_mut" => {
                            let zr = self.alloc_reg();
                            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                                dst_ptr_slot,
                                addr_reg: zr,
                            }));
                            return Some(TypeId::raw_ptr_of(TypeId::I32, pm == "null_mut"));
                        }
                        "cast" => {
                            if let Some(&arg0) = args.first() {
                                return self.lower_raw_ptr_into_slot(arg0, dst_ptr_slot);
                            }
                        }
                        "add" | "sub" | "offset" | "byte_add" | "byte_sub" if args.len() >= 2 => {
                            let src_p = self.alloc_agg(2);
                            let pty = self
                                .lower_raw_ptr_into_slot(args[0], src_p)
                                .unwrap_or_else(|| TypeId::raw_ptr_of(TypeId::I32, false));
                            let pointee = pty
                                .strip_one_raw_ptr()
                                .map(|(t, _)| t)
                                .unwrap_or(TypeId::I32);
                            let elem_bytes = if matches!(pm, "byte_add" | "byte_sub") {
                                1
                            } else {
                                self.resolve_type_layout(pointee).0.max(1)
                            };
                            let cnt = (self.eval_expr_cb)(self, args[1]);
                            let idx = if matches!(pm, "sub" | "byte_sub") {
                                let zr = self.alloc_reg();
                                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                                let neg = self.alloc_reg();
                                self.insts.push(MirInst::BinOp {
                                    op: BinaryOp::Sub,
                                    dst: neg,
                                    lhs: zr,
                                    rhs: cnt,
                                });
                                neg
                            } else {
                                cnt
                            };
                            self.emit_offset_bytes(dst_ptr_slot, src_p, 0, idx, elem_bytes, true);
                            return Some(pty);
                        }
                        "read" if !args.is_empty() => {
                            let src_p = self.alloc_agg(2);
                            let pty = self.lower_raw_ptr_into_slot(args[0], src_p);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: dst_ptr_slot,
                                ptr_slot: src_p,
                                slot_count: 2,
                            }));
                            return pty.and_then(|t| t.strip_one_raw_ptr().map(|(et, _)| et));
                        }
                        _ => {}
                    }
                }
                let ty = self
                    .infer_expr_agg_info(expr_id)
                    .map(|(t, _)| t)
                    .unwrap_or_else(|| TypeId::raw_ptr_of(TypeId::I32, false));
                let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, ty);
                Some(ty)
            }
            ExprView::Deref(inner) => {
                let src_p = self.alloc_agg(2);
                let pty = self.lower_raw_ptr_into_slot(inner, src_p);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: dst_ptr_slot,
                    ptr_slot: src_p,
                    slot_count: 2,
                }));
                pty.and_then(|t| t.strip_one_raw_ptr().map(|(et, _)| et))
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((bslot, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
                {
                    if !sty.is_raw_ptr() {
                        let layout = resolve_composite_field_layout(
                            self.table,
                            self.all_modules,
                            sty,
                            field,
                        );
                        if layout.offset_bytes.is_multiple_of(4) {
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                                dst_ptr_slot,
                                src_ptr_slot: bslot + layout.slot_index,
                            }));
                        } else {
                            let addr_reg = self.emit_stack_load_bytes_exact(
                                bslot,
                                layout.offset_bytes,
                                layout.ty,
                                true,
                            );
                            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                                dst_ptr_slot,
                                addr_reg,
                            }));
                        }
                        return Some(layout.ty);
                    }
                }
                let (base_p, sty) = self.resolve_raw_deref_base_ptr(base)?;
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                let eff_p = self.offset_ptr_slot_by_bytes(base_p, layout.offset_bytes);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: dst_ptr_slot,
                    ptr_slot: eff_p,
                    slot_count: 2,
                }));
                Some(layout.ty)
            }
            _ => {
                let ty = self
                    .infer_expr_agg_info(expr_id)
                    .map(|(t, _)| t)
                    .unwrap_or_else(|| TypeId::raw_ptr_of(TypeId::I32, false));
                let _ = (self.eval_agg_cb)(self, expr_id, dst_ptr_slot, ty);
                Some(ty)
            }
        }
    }

    pub(in crate::mir) fn resolve_raw_deref_base_ptr(
        &mut self,
        expr_id: ExprId,
    ) -> Option<(u16, TypeId)> {
        if let Some((ExprView::Deref(inner), _)) = self.table.pod.expr_node(expr_id) {
            if let Some((pty, _)) = self.infer_expr_agg_info(inner) {
                if pty.is_raw_ptr() && !pty.is_dyn_fat_ptr() {
                    let ptr_slot = self.alloc_agg(2);
                    let _ = self.lower_raw_ptr_into_slot(inner, ptr_slot)?;
                    let bare = pty.strip_one_raw_ptr().map(|(t, _)| t).unwrap_or(pty);
                    return Some((ptr_slot, bare));
                }
            }
            return None;
        }
        let (pty, _) = self.infer_expr_agg_info(expr_id)?;
        if pty.is_raw_ptr() && !pty.is_dyn_fat_ptr() {
            let ptr_slot = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(expr_id, ptr_slot)?;
            return Some((ptr_slot, pty.strip_one_raw_ptr().map(|(t, _)| t).unwrap_or(pty)));
        }
        None
    }

    pub(super) fn resolve_atomic_ptr_slot(&mut self, recv: ExprId) -> Option<(u16, TypeId)> {
        let mut cur = recv;
        for _ in 0..8 {
            let view = self.table.pod.expr_node(cur).map(|(v, _)| v)?;
            match view {
                ExprView::Borrow { target, .. } | ExprView::Var(target) => {
                    if let Some(&(ptr_slot, bare_ty)) = self.mut_ptr_vars.get(&target) {
                        if bare_ty.strip_ref().is_atomic() {
                            return Some((ptr_slot, bare_ty.strip_ref()));
                        }
                    }
                    if let Some(&(bslot, bty)) = self.agg_vars.get(&target) {
                        let bare = bty.strip_ref();
                        if bare.is_atomic() {
                            let ptr_slot = self.alloc_agg(2);
                            self.emit_addr_of_slot(ptr_slot, bslot);
                            return Some((ptr_slot, bare));
                        }
                    }
                    break;
                }
                ExprView::Deref(inner) => {
                    cur = inner;
                }
                _ => break,
            }
        }
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(recv) {
            if bare_ty.strip_ref().is_atomic() {
                return Some((ptr_slot, bare_ty.strip_ref()));
            }
        }
        if let Some((bslot, bty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, recv)
        {
            if bty.strip_ref().is_atomic() {
                let ptr_slot = self.alloc_agg(2);
                self.emit_addr_of_slot(ptr_slot, bslot);
                return Some((ptr_slot, bty.strip_ref()));
            }
        }
        if let Some((ExprView::FieldAccess { base, field }, _)) = self.table.pod.expr_node(recv) {
            if let Some((base_p, sty)) = self.resolve_raw_deref_base_ptr(base) {
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                if layout.ty.strip_ref().is_atomic() {
                    let ptr_slot = self.alloc_agg(2);
                    self.emit_offset_bytes(
                        ptr_slot,
                        base_p,
                        layout.offset_bytes as i32,
                        0,
                        0,
                        false,
                    );
                    return Some((ptr_slot, layout.ty.strip_ref()));
                }
            }
        }
        None
    }

    pub(super) fn try_lower_atomic_raw_ptr_call(
        &mut self,
        cname: &str,
        args: &[ExprId],
        dest_slot: u16,
    ) -> Option<u16> {
        let (_, method) = parse_atomic_callee_mir(cname)?;
        if !matches!(method, "load" | "swap") || args.is_empty() {
            return None;
        }
        let (ptr_slot, atomic_ty) = self.resolve_atomic_ptr_slot(args[0])?;
        let (inner_ty, width_bytes) = atomic_ty.atomic_info()?;
        if !inner_ty.is_raw_ptr() {
            return None;
        }
        let dst = self.alloc_reg();
        if method == "load" {
            let ordering = args
                .get(1)
                .map(|&a| extract_ordering_mir(self.table, a))
                .unwrap_or(AtomicOrdering::SeqCst);
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Load {
                dst,
                ptr_slot,
                width_bytes,
                ordering,
            }));
        } else {
            let val_reg = if let Some(&arg1) = args.get(1) {
                let tmp_ptr = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(arg1, tmp_ptr);
                let r = self.alloc_reg();
                self.insts
                    .push(MirInst::PtrOp(MirPtrOp::PtrToInt { dst: r, ptr_slot: tmp_ptr }));
                r
            } else {
                0
            };
            let ordering = args
                .get(2)
                .map(|&a| extract_ordering_mir(self.table, a))
                .unwrap_or(AtomicOrdering::SeqCst);
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Swap {
                dst,
                ptr_slot,
                val_reg,
                width_bytes,
                ordering,
            }));
        }
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: dest_slot,
            addr_reg: dst,
        }));
        Some(dst)
    }

    pub(in crate::mir::lower) fn expr_yields_dynamic_mut_ptr(&self, expr_id: ExprId) -> bool {
        if self.expr_yields_mut_ptr(expr_id, 0).is_none() {
            return false;
        }
        if resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id).is_some()
        {
            return false;
        }
        let eid = self.unwrap_pin_expr(expr_id);
        match self.table.pod.expr_node(eid).map(|(v, _)| v) {
            Some(ExprView::Borrow { target, .. }) => {
                self.mut_ptr_vars.contains_key(&target)
                    || self.ptr_origins.contains_key(&target)
                    || self.elem_borrow_origins.contains_key(&target)
            }
            Some(ExprView::BorrowField { base, .. }) => {
                self.mut_ptr_vars.contains_key(&base)
                    || self.elem_borrow_origins.contains_key(&base)
            }
            _ => true,
        }
    }

    pub(in crate::mir::lower) fn expr_yields_any_ref(
        &self,
        expr_id: ExprId,
        depth: usize,
    ) -> bool {
        if expr_id == ExprId::NONE || depth >= 16 {
            return false;
        }
        if self.expr_yields_mut_ptr(expr_id, 0).is_some() {
            return true;
        }
        let expr_id = self.unwrap_pin_expr(expr_id);
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.expr_yields_any_ref(then_expr, depth + 1)
                    || (has_else && self.expr_yields_any_ref(else_expr, depth + 1))
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => self
                .table
                .pod
                .match_arms(arm_start, arm_count)
                .iter()
                .any(|arm| self.expr_yields_any_ref(arm.body, depth + 1)),
            ExprView::Block { tail, .. } | ExprView::UnsafeBlock(tail) => {
                self.expr_yields_any_ref(tail, depth + 1)
            }
            ExprView::Call { callee, .. } => {
                self.resolve_ast_callee(callee).is_some_and(|(ct, _, f)| {
                    f.return_ty.borrow_kind().is_some()
                        || ct
                            .functions
                            .iter()
                            .position(|cf| std::ptr::eq(cf, f))
                            .and_then(|idx| ct.ret_borrow(idx))
                            .is_some()
                })
            }
            _ => false,
        }
    }

    pub(super) fn emit_rvalue_temp_addr(&mut self, expr_id: ExprId, dst_ptr_slot: u16) {
        let tmp = if let Some((val_ty, slots)) = self.infer_expr_agg_info(expr_id) {
            let slot = self.alloc_agg(slots.max(1));
            let _ = self.lower_owned_agg_into_slots(expr_id, slot, val_ty);
            self.push_stmt_temp_drop(slot, val_ty, Some(expr_id));
            slot
        } else {
            let val_ty = self.infer_expr_scalar_ty(expr_id, 0).unwrap_or(TypeId::I32);
            let slots = self.scalar_slot_count(val_ty).max(1);
            let vr = (self.eval_expr_cb)(self, expr_id);
            let slot = self.alloc_agg(slots);
            self.emit_scalar_stack_store(slot, 0, false, vr, val_ty);
            slot
        };
        self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
            ptr_slot: dst_ptr_slot,
            base_slot: tmp,
            index_reg: 0,
            has_index: false,
        }));
    }

    pub(in crate::mir::lower) fn coerce_agg_slot_to_slice(
        &mut self,
        src_slot: u16,
        src_ty: TypeId,
        dst_slice_slot: Option<u16>,
    ) -> Option<u16> {
        let len_imm = match src_ty.strip_ref().classify() {
            TypeKind::Array(_, n) | TypeKind::ArrayI32(n) => Some(n as i32),
            TypeKind::Vec(_) => None,
            _ => return None,
        };
        let dst = dst_slice_slot.unwrap_or_else(|| self.alloc_agg(4));
        if let Some(len) = len_imm {
            self.emit_addr_of_slot(dst, src_slot);
            let lr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: lr, imm: len });
            self.insts.push(MirInst::StackStore {
                base_slot: dst + 2,
                index_reg: 0,
                has_index: false,
                src: lr,
            });
        } else {
            let _ = self.copy_agg_slots(src_slot, dst, 3);
        }
        let zr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
        self.insts.push(MirInst::StackStore {
            base_slot: dst + 3,
            index_reg: 0,
            has_index: false,
            src: zr,
        });
        Some(dst)
    }

    /// Materializes an rvalue (e.g., inline `ExprView::Closure`) into a temporary
    /// stack slot and stores its address into `dst_ptr_slot`.
    pub(in crate::mir::lower) fn try_store_rvalue_temp_mut_ptr(
        &mut self,
        expr_id: ExprId,
        dst_ptr_slot: u16,
    ) -> bool {
        if let Some((agg_ty, slots)) = self.infer_expr_agg_info(expr_id) {
            let tmp = self.alloc_agg(slots.max(1));
            let owned = self.expr_owns_temp_agg(expr_id);
            let _ = self.lower_temp_agg_with_ownership(expr_id, tmp, agg_ty, owned);
            if owned {
                if let Some(res) = self.drop_resource_for_ty(tmp, agg_ty) {
                    if let Some(frame) = self.stmt_temp_drop_frames.last_mut() {
                        frame.push((tmp, res));
                    }
                }
            }
            self.emit_addr_of_slot(dst_ptr_slot, tmp);
            return true;
        }
        if let Some(sty) = self.infer_expr_scalar_ty(expr_id, 0) {
            let bare = sty.strip_ref();
            if bare != TypeId::UNIT && bare != TypeId::NEVER {
                let slots = self.scalar_slot_count(bare);
                let tmp = self.alloc_agg(slots);
                let vr = (self.eval_expr_cb)(self, expr_id);
                self.emit_scalar_stack_store(tmp, 0, false, vr, bare);
                self.emit_addr_of_slot(dst_ptr_slot, tmp);
                return true;
            }
        }
        false
    }
}
