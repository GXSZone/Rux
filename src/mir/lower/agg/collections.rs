//! Array, Vec, HashMap, and String aggregate MIR lowering methods for [crate::mir::fn_ctx::FnLowerer].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::{is_str_like_ty, subword_array_elem_bytes};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirInst, MirPtrOp, MirVecOp};
use crate::mir::rt::{RtEmitOp, StrSource};

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn append_str_arg_with_arr(&mut self, dest_slot: u16, arg_expr: ExprId) -> bool {
        if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg_expr) {
            if is_str_like_ty(sty) {
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: lreg,
                    base_slot: src_slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
                self.emit_rt(RtEmitOp::StringAppend {
                    dest_slot,
                    is_lit: false,
                    src_id: src_slot,
                    len_reg: lreg,
                });
                return true;
            }
        }
        false
    }

    pub(in crate::mir::lower) fn try_lower_str_builtin_with_arr(
        &mut self,
        cname: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        let is_arr_str = |eid: ExprId| -> bool {
            matches!(
                self.table.pod.expr_node(eid).map(|(v, _)| v),
                Some(ExprView::ArrayIndex { .. } | ExprView::SliceIndex { .. })
            )
        };
        match cname {
            "__rux_str_trim" if !args.is_empty() && is_arr_str(args[0]) => {
                let (slot, ty) = self.eval_temp_agg_borrowed_slot_arr(args[0])?;
                if !is_str_like_ty(ty) {
                    return None;
                }
                let db = dest_base?;
                self.emit_rt(RtEmitOp::StrTrimToDyn {
                    src: StrSource::DynStringSlot(slot),
                    dest_slot: db,
                });
                Some(0)
            }
            "__rux_str_starts_with" | "__rux_str_ends_with"
                if args.len() >= 2 && (is_arr_str(args[0]) || is_arr_str(args[1])) =>
            {
                let (s_src, s_tmp) = if let Some((slot, ty)) =
                    self.eval_temp_agg_borrowed_slot_arr(args[0])
                {
                    if is_str_like_ty(ty) {
                        (StrSource::DynStringSlot(slot), None)
                    } else {
                        self.prepare_str_input(args[0])
                    }
                } else {
                    self.prepare_str_input(args[0])
                };
                let (p_src, p_tmp) = if let Some((slot, ty)) =
                    self.eval_temp_agg_borrowed_slot_arr(args[1])
                {
                    if is_str_like_ty(ty) {
                        (StrSource::DynStringSlot(slot), None)
                    } else {
                        self.prepare_str_input(args[1])
                    }
                } else {
                    self.prepare_str_input(args[1])
                };
                let op = if cname == "__rux_str_ends_with" {
                    RtEmitOp::StrEndsWith {
                        src: s_src,
                        suffix: p_src,
                    }
                } else {
                    RtEmitOp::StrStartsWith {
                        src: s_src,
                        prefix: p_src,
                    }
                };
                let res = self.emit_rt(op);
                self.free_temp_str(s_tmp);
                self.free_temp_str(p_tmp);
                Some(res)
            }
            "__rux_str_parse_i32" if !args.is_empty() && is_arr_str(args[0]) => {
                let (slot, ty) = self.eval_temp_agg_borrowed_slot_arr(args[0])?;
                if !is_str_like_ty(ty) {
                    return None;
                }
                let dst_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
                let tag = self.emit_rt(RtEmitOp::StrParseI32 {
                    src: StrSource::DynStringSlot(slot),
                    dst_res_slot: dst_slot,
                });
                Some(if dest_base.is_some() { 0 } else { tag })
            }
            _ => None,
        }
    }

    pub(super) fn lower_array_lit_into_slots(
        &mut self,
        expr_id: ExprId,
        list_start: u32,
        list_len: u16,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let elem_ty = match dest_ty.classify() {
            TypeKind::Array(e, _) => e,
            TypeKind::ArrayI32(_) => TypeId::I32,
            _ => self
                .infer_expr_agg_info(expr_id)
                .and_then(|(aty, _)| match aty.classify() {
                    TypeKind::Array(e, _) => Some(e),
                    _ => None,
                })
                .unwrap_or(TypeId::I32),
        };
        let stride = self.vec_elem_stride(elem_ty);
        let elem_is_agg = self.is_agg_ty(elem_ty) || stride > 1;
        let items = self.table.pod.expr_list(list_start, list_len).to_vec();
        let mut last_r = 0u16;
        if let Some((w, _)) = subword_array_elem_bytes(elem_ty) {
            for (i, eid) in items.into_iter().enumerate() {
                let vr = (self.eval_expr_cb)(self, eid);
                self.emit_stack_store_bytes_exact(
                    dest_base,
                    (i as u32) * (w as u32),
                    vr,
                    elem_ty,
                    true,
                );
                last_r = vr;
            }
            return last_r;
        }
        for (i, eid) in items.into_iter().enumerate() {
            let elem_dest = dest_base.saturating_add((i as u16).saturating_mul(stride));
            if !elem_ty.is_dyn_fat_ptr() && elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                self.emit_store_mut_ptr(eid, elem_dest);
                last_r = 0;
            } else if elem_is_agg {
                let is_borrowed_elem = elem_ty.is_explicit_ref()
                    || (!self.is_type_copy_mir(elem_ty)
                        && self.infer_expr_is_borrowed_agg(eid));
                last_r = self.lower_temp_agg_with_ownership(
                    eid,
                    elem_dest,
                    elem_ty,
                    !is_borrowed_elem,
                );
            } else {
                let vr = (self.eval_expr_cb)(self, eid);
                self.emit_scalar_stack_store(elem_dest, 0, false, vr, elem_ty);
                last_r = vr;
            }
        }
        last_r
    }

    /// Materializes a 4-slot borrowed slice descriptor `{ ptr, 0, len, 0 }` for
    /// fixed-size stack arrays or `Vec` buffers when passed to `&[T]` / `&mut [T]`.
    pub(super) fn lower_subslice_into_slots(
        &mut self,
        base: ExprId,
        start: ExprId,
        end: ExprId,
        dest_base: u16,
    ) -> u16 {
        let borrowed = self.eval_temp_agg_borrowed_slot_arr(base);
        if let Some((slot, ty)) = borrowed {
            let bare_ty = ty.strip_ref();
            let is_byte_arr = matches!(bare_ty.classify(), TypeKind::Array(e, _) if e == TypeId::U8);
            let is_byte_vec = matches!(bare_ty.classify(), TypeKind::Vec(e) if e == TypeId::U8);
            if is_byte_arr || is_byte_vec {
                let sr = (self.eval_expr_cb)(self, start);
                let er = (self.eval_expr_cb)(self, end);
                let len_r = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op: BinaryOp::Sub,
                    dst: len_r,
                    lhs: er,
                    rhs: sr,
                });
                if is_byte_arr {
                    let bp = self.alloc_agg(2);
                    self.emit_addr_of_slot(bp, slot);
                    self.emit_offset_bytes(dest_base, bp, 0, sr, 1, false);
                } else {
                    self.emit_offset_bytes(dest_base, slot, 0, sr, 1, false);
                }
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base + 2,
                    index_reg: 0,
                    has_index: false,
                    src: len_r,
                });
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base + 3,
                    index_reg: 0,
                    has_index: false,
                    src: zr,
                });
                return 0;
            }
        }
        let (src, tmp) = if let Some((slot, ty)) = borrowed {
            if is_str_like_ty(ty) {
                (StrSource::DynStringSlot(slot), None)
            } else {
                self.prepare_str_input(base)
            }
        } else {
            self.prepare_str_input(base)
        };
        let sr = (self.eval_expr_cb)(self, start);
        let er = (self.eval_expr_cb)(self, end);
        self.emit_rt(RtEmitOp::CopyStrRangeToDyn {
            src,
            start_reg: sr,
            end_reg: er,
            dest_slot: dest_base,
        });
        self.free_temp_str(tmp);
        0
    }

    pub(super) fn lower_indexed_agg_elem_into_slots(
        &mut self,
        bslot: u16,
        ty: TypeId,
        ir: u16,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let (elem, is_stack_arr) = match ty.classify() {
            TypeKind::Vec(e) => (e, false),
            TypeKind::Array(e, _) => (e, true),
            TypeKind::ArrayI32(_) => (TypeId::I32, true),
            _ => (dest_ty, false),
        };
        let stride = self.vec_elem_stride(elem);
        let skip_elem_clone = dest_ty.is_explicit_ref() || elem.is_explicit_ref();
        if self.own_agg_dest
            && !skip_elem_clone
            && is_str_like_ty(dest_ty)
            && is_str_like_ty(elem)
        {
            let tmp_elem = self.alloc_agg(4);
            if is_stack_arr {
                self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
            } else {
                self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                    dst_slot: tmp_elem,
                    base_slot: bslot,
                    index_reg: ir,
                    stride_slots: stride,
                }));
            }
            return self.clone_borrowed_str_slot(
                tmp_elem,
                dest_base,
                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
            );
        }
        if self.own_agg_dest
            && !skip_elem_clone
            && self.is_type_copy_mir(elem)
            && self.agg_contains_str_like(elem, 0)
        {
            let tmp_elem = self.alloc_agg(stride);
            if is_stack_arr {
                self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
            } else {
                self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                    dst_slot: tmp_elem,
                    base_slot: bslot,
                    index_reg: ir,
                    stride_slots: stride,
                }));
            }
            self.copy_agg_with_str_clone(tmp_elem, dest_base, elem, 0);
            return 0;
        }
        if is_stack_arr {
            self.load_stack_array_elem(bslot, ir, stride, dest_base);
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: dest_base,
                base_slot: bslot,
                index_reg: ir,
                stride_slots: stride,
            }));
        }
        0
    }

    pub(super) fn try_lower_collection_agg_call(
        &mut self,
        cname: &str,
        exprs: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if matches!(cname, "Vec::new" | "String::new") {
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
            return Some(0);
        }
        if cname.starts_with("HashMap::") {
            if cname == "HashMap::index"
                && self.own_agg_dest
                && !dest_ty.is_explicit_ref()
                && is_str_like_ty(dest_ty)
            {
                let tmp_val = self.alloc_agg(4);
                if self.lower_hashmap_call(cname, &exprs, Some(tmp_val)).is_some() {
                    return Some(self.clone_borrowed_str_slot(
                        tmp_val,
                        dest_base,
                        matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                    ));
                }
            }
            if cname == "HashMap::index"
                && self.own_agg_dest
                && !dest_ty.is_explicit_ref()
                && self.is_type_copy_mir(dest_ty)
                && self.agg_contains_str_like(dest_ty, 0)
            {
                let slots = self.agg_type_slots(dest_ty);
                let tmp_val = self.alloc_agg(slots);
                if self.lower_hashmap_call(cname, &exprs, Some(tmp_val)).is_some() {
                    self.copy_agg_with_str_clone(tmp_val, dest_base, dest_ty, 0);
                    return Some(0);
                }
            }
            if cname == "HashMap::get" && self.own_agg_dest {
                if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e))
                {
                    if !layout.val_ty.is_explicit_ref()
                        && self.is_type_copy_mir(layout.val_ty)
                        && self.agg_contains_str_like(layout.val_ty, 0)
                    {
                        let tmp_opt = self.alloc_agg(1 + layout.val_stride);
                        if self.lower_hashmap_call(cname, &exprs, Some(tmp_opt)).is_some() {
                            let tag_r = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: tag_r,
                                base_slot: tmp_opt,
                                index_reg: 0,
                                has_index: false,
                            });
                            self.insts.push(MirInst::StackStore {
                                base_slot: dest_base,
                                index_reg: 0,
                                has_index: false,
                                src: tag_r,
                            });
                            let l_none = self.alloc_label();
                            let l_done = self.alloc_label();
                            self.insts.push(MirInst::JumpIfZero {
                                cond_reg: tag_r,
                                target_label: l_none,
                            });
                            self.copy_agg_with_str_clone(
                                tmp_opt + 1,
                                dest_base + 1,
                                layout.val_ty,
                                0,
                            );
                            self.insts.push(MirInst::Jump(l_done));
                            self.insts.push(MirInst::Label(l_none));
                            let zr = self.alloc_reg();
                            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                            for off in 1..(1 + layout.val_stride) {
                                self.insts.push(MirInst::StackStore {
                                    base_slot: dest_base + off,
                                    index_reg: 0,
                                    has_index: false,
                                    src: zr,
                                });
                            }
                            self.insts.push(MirInst::Label(l_done));
                            return Some(0);
                        }
                    }
                }
            }
            if self.lower_hashmap_call(cname, &exprs, Some(dest_base)).is_some() {
                return Some(0);
            }
        }
        if matches!(cname, "String::from" | "String::clone" | "to_string") {
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
            if let Some(&arg0) = exprs.first() {
                if !self.append_str_arg_with_arr(dest_base, arg0) {
                    self.lower_string_push_str(dest_base, arg0);
                }
            }
            return Some(0);
        }
        if matches!(cname, "String::as_str" | "String::as_bytes") {
            if let Some(&arg0) = exprs.first() {
                if self.own_agg_dest {
                    if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg0) {
                        if is_str_like_ty(sty) {
                            return Some(self.clone_borrowed_str_slot(
                                src_slot,
                                dest_base,
                                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                            ));
                        }
                    }
                } else if let Some((src_slot, sty)) =
                    self.eval_temp_agg_borrowed_slot_arr(arg0)
                {
                    if is_str_like_ty(sty) {
                        return Some(self.copy_agg_slots(src_slot, dest_base, 4));
                    }
                }
            }
            return Some(0);
        }
        if matches!(cname, "Vec::with_capacity" | "String::with_capacity") {
            for &arg in exprs {
                let _ = (self.eval_expr_cb)(self, arg);
            }
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
            return Some(0);
        }
        if cname == "Vec::pop" {
            let (vslot, elem_ty) = exprs
                .first()
                .map(|&e| self.resolve_vec_slot_and_elem(e))
                .unwrap_or((0, TypeId::I32));
            let stride = self.vec_elem_stride(elem_ty);
            self.lower_dyn_pop(vslot, dest_base, stride);
            return Some(0);
        }
        if matches!(cname, "Vec::get" | "Vec::first" | "Vec::last") {
            if let Some(&recv) = exprs.first() {
                let (vslot, tmp_agg) = self.resolve_or_eval_vec_slot(recv);
                let (_, elem_ty) = self.resolve_vec_slot_and_elem(recv);
                let arr_len = crate::mir::agg_help::resolve_nested_agg_slot(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    recv,
                )
                .and_then(|(_, bty)| match bty.strip_ref().classify() {
                    TypeKind::Array(_, n) | TypeKind::ArrayI32(n) => Some(n as i32),
                    _ => None,
                });
                let base_ptr_slot = if arr_len.is_some() {
                    let p = self.alloc_agg(2);
                    self.emit_addr_of_slot(p, vslot);
                    p
                } else {
                    vslot
                };
                let len_r = self.alloc_reg();
                if let Some(n) = arr_len {
                    self.insts.push(MirInst::LoadImm { dst: len_r, imm: n });
                } else {
                    self.insts.push(MirInst::StackLoad {
                        dst: len_r,
                        base_slot: vslot + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                }
                let l_none = self.alloc_label();
                let l_done = self.alloc_label();
                let idx_r = if cname == "Vec::get" && exprs.len() >= 2 {
                    let ir = (self.eval_expr_cb)(self, exprs[1]);
                    let zero_r = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zero_r, imm: 0 });
                    let ge_zero = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Ge,
                        dst: ge_zero,
                        lhs: ir,
                        rhs: zero_r,
                    });
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: ge_zero,
                        target_label: l_none,
                    });
                    let lt_len = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Lt,
                        dst: lt_len,
                        lhs: ir,
                        rhs: len_r,
                    });
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: lt_len,
                        target_label: l_none,
                    });
                    ir
                } else if cname == "Vec::last" {
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: len_r,
                        target_label: l_none,
                    });
                    let one_r = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: one_r, imm: 1 });
                    let ir = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Sub,
                        dst: ir,
                        lhs: len_r,
                        rhs: one_r,
                    });
                    ir
                } else {
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: len_r,
                        target_label: l_none,
                    });
                    let ir = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: ir, imm: 0 });
                    ir
                };
                let elem_bytes = if let Some((w, _)) = subword_array_elem_bytes(elem_ty) {
                    w as u32
                } else {
                    (self.vec_elem_stride(elem_ty) as u32) * 4
                };
                let elem_ptr_slot = self.alloc_agg(2);
                self.emit_offset_bytes(elem_ptr_slot, base_ptr_slot, 0, idx_r, elem_bytes, true);
                let one_tag = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: one_tag, imm: 1 });
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base,
                    index_reg: 0,
                    has_index: false,
                    src: one_tag,
                });
                let is_agg_elem = self.is_agg_ty(elem_ty);
                let zero_slots = if is_agg_elem {
                    let stride = self.vec_elem_stride(elem_ty).max(1);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: dest_base + 1,
                        ptr_slot: elem_ptr_slot,
                        slot_count: stride,
                    }));
                    1 + stride
                } else {
                    self.copy_agg_slots(elem_ptr_slot, dest_base + 1, 2);
                    3
                };
                self.insts.push(MirInst::Jump(l_done));
                self.insts.push(MirInst::Label(l_none));
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                for off in 0..zero_slots {
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + off,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                }
                self.insts.push(MirInst::Label(l_done));
                if let Some((tmp_ty, tmp_slot)) = tmp_agg {
                    if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                        self.emit_drop_resource(res, 0);
                    }
                }
            }
            return Some(0);
        }
        if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val")
            && self.own_agg_dest
            && !dest_ty.is_explicit_ref()
        {
            if is_str_like_ty(dest_ty) {
                let tmp = self.alloc_agg(4);
                if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                    return Some(self.clone_borrowed_str_slot(
                        tmp,
                        dest_base,
                        matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                    ));
                }
            } else if self.is_type_copy_mir(dest_ty)
                && self.agg_contains_str_like(dest_ty, 0)
            {
                let slots = self.agg_type_slots(dest_ty);
                let tmp = self.alloc_agg(slots);
                if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                    self.copy_agg_with_str_clone(tmp, dest_base, dest_ty, 0);
                    return Some(0);
                }
            }
        }
        if let Some(r) = self.try_lower_str_builtin_with_arr(cname, &exprs, Some(dest_base))
        {
            return Some(r);
        }
        if let Some(r) = self.try_lower_builtin_call(cname, &exprs, Some(dest_base)) {
            return Some(r);
        }
        None
    }
}
