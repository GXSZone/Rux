//! Built-in `HashMap`, dynamic `String`, slice, and OS intrinsic MIR lowering methods
//! for [`super::fn_ctx::FnLowerer`].

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    is_str_like_ty, resolve_nested_agg_slot, resolve_struct_field_layout,
};
use super::super::drop_lower::{DropResource, DropScopeTracker};
use super::super::fn_ctx::FnLowerer;
use super::super::hashmap::{map_layout_from_slot_and_ty, MapKeyInput, MapLayout};
use super::super::ir::{MirInst, MirPtrOp, MirVecOp, SysIntrinsic};
use super::super::vec_str::{MirEmitView, StrSource};

impl<'a> FnLowerer<'a> {
    pub(super) fn prepare_map_key(
        &mut self,
        layout: MapLayout,
        arg_eid: ExprId,
        consume_var: bool,
    ) -> (MapKeyInput, Option<(SymbolId, u16)>) {
        let view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
        if layout.key_is_string {
            match view {
                Some(ExprView::Var(sym)) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if is_str_like_ty(ty) {
                            if consume_var
                                && layout.key_owned_free
                                && ty == TypeId::STRING
                                && !self.ref_agg_vars.contains(&sym)
                                && !self.dyn_slice_vars.contains(&sym)
                            {
                                self.drop_tracker.move_out_slot_range(
                                    sym,
                                    slot,
                                    slot.saturating_add(4),
                                );
                                return (
                                    MapKeyInput::DynString {
                                        slot,
                                        owned_temp: false,
                                    },
                                    Some((sym, slot)),
                                );
                            }
                            if consume_var && layout.key_owned_free {
                                let tmp = self.alloc_agg(4);
                                let _ = self.clone_borrowed_str_slot(slot, tmp, true);
                                return (
                                    MapKeyInput::DynString {
                                        slot: tmp,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                            return (
                                MapKeyInput::DynString {
                                    slot,
                                    owned_temp: false,
                                },
                                None,
                            );
                        }
                    }
                }
                Some(ExprView::Borrow { target: sym, .. }) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if is_str_like_ty(ty) {
                            if consume_var && layout.key_owned_free {
                                let tmp = self.alloc_agg(4);
                                let _ = self.clone_borrowed_str_slot(slot, tmp, true);
                                return (
                                    MapKeyInput::DynString {
                                        slot: tmp,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                            return (
                                MapKeyInput::DynString {
                                    slot,
                                    owned_temp: false,
                                },
                                None,
                            );
                        }
                    }
                }
                Some(ExprView::FieldAccess { .. } | ExprView::BorrowField { .. }) => {
                    if !consume_var && !self.expr_touches_mut_ptr(arg_eid) {
                        if let Some((slot, ty)) = resolve_nested_agg_slot(
                            self.table,
                            self.all_modules,
                            &self.agg_vars,
                            arg_eid,
                        ) {
                            if is_str_like_ty(ty) {
                                return (
                                    MapKeyInput::DynString {
                                        slot,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                        }
                    }
                }
                Some(ExprView::Deref(inner)) => {
                    return self.prepare_map_key(layout, inner, consume_var);
                }
                _ => {}
            }
            if !consume_var || !layout.key_owned_free {
                if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(arg_eid) {
                    if is_str_like_ty(ty.strip_ref()) {
                        return (
                            MapKeyInput::DynString {
                                slot,
                                owned_temp: false,
                            },
                            None,
                        );
                    }
                }
            } else if matches!(self.infer_expr_agg_info(arg_eid), Some((t, _)) if is_str_like_ty(t))
                || (!self.allow_byte_slice_handle && self.is_slice_handle_expr(arg_eid))
            {
                let tmp = self.alloc_agg(4);
                let _ = self.lower_owned_agg_into_slots(arg_eid, tmp, TypeId::STR);
                return (
                    MapKeyInput::DynString {
                        slot: tmp,
                        owned_temp: false,
                    },
                    None,
                );
            }
            let slice_r = (self.eval_expr_cb)(self, arg_eid);
            return (MapKeyInput::SliceLit(slice_r), None);
        }
        if let Some(ExprView::BorrowField { base, field, .. }) = view {
            if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                let fslot = self.resolve_field_slot(sty, field);
                let r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: r,
                    base_slot: bslot + fslot,
                    index_reg: 0,
                    has_index: false,
                });
                return (MapKeyInput::ScalarReg(r), None);
            }
        }
        (MapKeyInput::ScalarReg((self.eval_expr_cb)(self, arg_eid)), None)
    }

    pub(super) fn prepare_map_val_slot(&mut self, layout: MapLayout, arg_eid: ExprId) -> u16 {
        let is_agg = layout.val_stride > 1 || self.is_agg_ty(layout.val_ty);
        if is_agg {
            if layout.val_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                let tmp = self.alloc_agg(2);
                self.emit_store_mut_ptr(arg_eid, tmp);
                tmp
            } else {
                let tmp = self.alloc_agg(layout.val_stride);
                let own_val = !layout.val_ty.is_explicit_ref();
                let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, layout.val_ty, own_val);
                tmp
            }
        } else {
            let vr = (self.eval_expr_cb)(self, arg_eid);
            let tmp = self.alloc_agg(1);
            self.insts.push(MirInst::StackStore {
                base_slot: tmp,
                index_reg: 0,
                has_index: false,
                src: vr,
            });
            tmp
        }
    }

    pub(super) fn lower_hashmap_call(
        &mut self,
        cname: &str,
        exprs: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
            for &arg in exprs {
                let _ = (self.eval_expr_cb)(self, arg);
            }
            if let Some(db) = dest_base {
                self.map_builder().emit_init(db);
            }
            return Some(0);
        }
        let recv = *exprs.first()?;
        let is_mut_op = matches!(cname, "HashMap::clear" | "HashMap::insert" | "HashMap::remove");
        let (layout, writeback) = if let Some((slot, ty, wb)) = self.resolve_mut_agg_target(recv) {
            if let Some(l) = map_layout_from_slot_and_ty(self.table, slot, ty) {
                (l, if is_mut_op { wb } else { None })
            } else {
                (self.resolve_map_layout(recv)?, None)
            }
        } else {
            (self.resolve_map_layout(recv)?, None)
        };
        let res = match cname {
            "HashMap::len" => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: layout.base_slot + 4,
                    index_reg: 0,
                    has_index: false,
                });
                Some(d)
            }
            "HashMap::clear" => {
                (self.emit_drop_cb)(
                    self,
                    DropResource::HashMap {
                        base_slot: layout.base_slot,
                        key_is_string: layout.key_is_string,
                        key_owned_free: layout.key_owned_free,
                        val_ty: layout.val_ty,
                        val_stride: layout.val_stride,
                        bucket_stride: layout.bucket_stride,
                    },
                    0,
                );
                Some(0)
            }
            "HashMap::contains_key" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                Some(self.map_builder().emit_contains_key(layout, key))
            }
            "HashMap::insert" if exprs.len() >= 3 => {
                let (key, consumed) = self.prepare_map_key(layout, exprs[1], true);
                let val_slot = self.prepare_map_val_slot(layout, exprs[2]);
                let drop_tmp = if dest_base.is_none()
                    && self.drop_resource_for_ty(0, layout.val_ty).is_some()
                {
                    Some(self.alloc_agg(1 + layout.val_stride))
                } else {
                    None
                };
                self.map_builder().emit_insert_option(
                    layout,
                    key,
                    val_slot,
                    dest_base.or(drop_tmp),
                );
                if let Some(old_opt) = drop_tmp {
                    if let Some(vres) = self.drop_resource_for_ty(old_opt + 1, layout.val_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: old_opt,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        (self.emit_drop_cb)(self, vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                }
                if let Some((_, kslot)) = consumed {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: kslot }));
                }
                Some(0)
            }
            "HashMap::get" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.map_builder().emit_get_option(layout, key, opt_slot);
                Some(0)
            }
            "HashMap::remove" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.map_builder().emit_remove_option(layout, key, opt_slot);
                if dest_base.is_none() {
                    if let Some(vres) = self.drop_resource_for_ty(opt_slot + 1, layout.val_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: opt_slot,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        (self.emit_drop_cb)(self, vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                }
                Some(0)
            }
            "HashMap::index" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                Some(self.map_builder().emit_index_val(layout, key, dest_base))
            }
            _ => None,
        };
        if res.is_some() {
            if let Some(wb) = writeback {
                self.emit_indirect_or_elem_writeback(&wb);
            }
        }
        res
    }

    pub(super) fn try_lower_sys_intrinsic(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
    ) -> Option<u16> {
        if let Some(dst) = self.try_lower_sys_bridge(callee_name, args, None) {
            return Some(dst);
        }
        let op = match callee_name {
            "fs_write" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let content_str = self.extract_str_arg(args[1])?;
                SysIntrinsic::FsWrite {
                    path_str,
                    content_str,
                }
            }
            "fs_size" if !args.is_empty() => {
                let path_str = self.extract_str_arg(args[0])?;
                SysIntrinsic::FsSize { path_str }
            }
            "fs_read_byte" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let index_reg = (self.eval_expr_cb)(self, args[1]);
                SysIntrinsic::FsReadByte {
                    path_str,
                    index_reg,
                }
            }
            "os_alloc_page" if !args.is_empty() => {
                let size_reg = (self.eval_expr_cb)(self, args[0]);
                SysIntrinsic::OsAllocPage { size_reg }
            }
            _ => return None,
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::SysCall { dst, op });
        Some(dst)
    }

    pub(super) fn prepare_str_input(&mut self, eid: ExprId) -> (StrSource, Option<u16>) {
        if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(eid) {
            if is_str_like_ty(ty.strip_ref()) {
                return (StrSource::DynStringSlot(slot), None);
            }
        }
        (StrSource::SliceHandle((self.eval_expr_cb)(self, eid)), None)
    }

    pub(super) fn free_temp_str(&mut self, tmp: Option<u16>) {
        if let Some(base_slot) = tmp {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot,
                elem_bytes: 1,
            }));
        }
    }

    pub(super) fn lower_string_push_str(&mut self, dest_slot: u16, arg_expr: ExprId) {
        let view = self.table.pod.expr_node(arg_expr).map(|(v, _)| v);
        let mut temp_to_free: Option<u16> = None;
        let (is_lit, src_id, len_reg) = match view {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let tmp = self.alloc_agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: tmp,
                    str_idx: sidx,
                }));
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: lreg,
                    base_slot: tmp + 2,
                    index_reg: 0,
                    has_index: false,
                });
                (false, tmp, lreg)
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. })
                if self
                    .agg_vars
                    .get(&sym)
                    .map(|&(_, ty)| is_str_like_ty(ty))
                    .unwrap_or(false) =>
            {
                let (src_slot, _) = self.agg_vars[&sym];
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: lreg,
                    base_slot: src_slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
                (false, src_slot, lreg)
            }
            _ => {
                let (src, tmp) = self.prepare_str_input(arg_expr);
                temp_to_free = tmp;
                match src {
                    StrSource::DynStringSlot(src_slot) => {
                        let lreg = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: lreg,
                            base_slot: src_slot + 2,
                            index_reg: 0,
                            has_index: false,
                        });
                        (false, src_slot, lreg)
                    }
                    StrSource::SliceHandle(sreg) => {
                        let lreg = self.alloc_reg();
                        self.insts
                            .push(MirInst::SliceLen { dst: lreg, src: sreg });
                        (true, sreg, lreg)
                    }
                }
            }
        };
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_string_append(dest_slot, is_lit, src_id, len_reg);
        self.free_temp_str(temp_to_free);
    }

    pub(super) fn try_lower_builtin_call(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if let Some(dst) = self.try_lower_sys_bridge(callee_name, args, dest_base) {
            return Some(dst);
        }
        match callee_name {
            "__rux_push_int" if args.len() >= 2 => {
                let (dest_slot, writeback) =
                    if let Some((slot, _, wb)) = self.resolve_mut_agg_target(args[0]) {
                        (slot, wb)
                    } else {
                        (self.resolve_vec_slot(args[0]), None)
                    };
                let val_reg = (self.eval_expr_cb)(self, args[1]);
                let buf_slot = self.alloc_agg(12);
                MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_push_int(dest_slot, val_reg, buf_slot);
                if let Some(wb) = writeback {
                    self.emit_elem_borrow_writeback(&wb);
                }
                Some(0)
            }
            "__rux_str_trim" if !args.is_empty() => {
                let (src, tmp) = self.prepare_str_input(args[0]);
                let mut view = MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                };
                let ret = match (src, dest_base) {
                    (StrSource::SliceHandle(h), None) => view.emit_str_trim_slice(h),
                    (_, Some(db)) => {
                        view.emit_str_trim_to_dyn(src, db);
                        0
                    }
                    (_, None) => 0,
                };
                self.free_temp_str(tmp);
                Some(ret)
            }
            "__rux_str_starts_with" if args.len() >= 2 => {
                let (s_src, s_tmp) = self.prepare_str_input(args[0]);
                let (p_src, p_tmp) = self.prepare_str_input(args[1]);
                let res = MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_str_starts_with(s_src, p_src);
                self.free_temp_str(s_tmp);
                self.free_temp_str(p_tmp);
                Some(res)
            }
            "__rux_str_parse_i32" if !args.is_empty() => {
                let (src, tmp) = self.prepare_str_input(args[0]);
                let dst_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
                let tag = MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_str_parse_i32(src, dst_slot);
                self.free_temp_str(tmp);
                Some(if dest_base.is_some() { 0 } else { tag })
            }
            "__rux_hashmap_cap" if !args.is_empty() => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                Some(self.map_builder().emit_cap(layout))
            }
            "__rux_hashmap_slot_occupied" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.map_builder().emit_slot_occupied(layout, idx_reg))
            }
            "__rux_hashmap_slot_key" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.map_builder().emit_slot_key(layout, idx_reg, dest_base))
            }
            "__rux_hashmap_slot_val" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.map_builder().emit_slot_val(layout, idx_reg, dest_base))
            }
            _ => None,
        }
    }

    pub(super) fn lower_subslice_expr(&mut self, base: ExprId, start: ExprId, end: ExprId) -> u16 {
        let br = (self.eval_expr_cb)(self, base);
        let sr = (self.eval_expr_cb)(self, start);
        let er = (self.eval_expr_cb)(self, end);
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_subslice_pack(br, sr, er)
    }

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
                            let _ = self.lower_hashmap_call(cname, &exprs, Some(tmp));
                            return Some((tmp, layout.val_ty));
                        }
                    }
                    return None;
                }
                let (ty, slots) = self.infer_expr_agg_info(expr_id)?;
                let tmp = self.alloc_agg(slots);
                let owned = self.expr_owns_temp_agg(expr_id);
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
                let owned = self.expr_owns_temp_agg(expr_id);
                let _ = self.lower_temp_agg_with_ownership(expr_id, tmp, ty, owned);
                if owned {
                    self.push_stmt_temp_drop(tmp, ty, Some(expr_id));
                }
                Some((tmp, ty))
            }
        }
    }

    pub(super) fn resolve_or_eval_vec_slot(&mut self, expr_id: ExprId) -> (u16, Option<(TypeId, u16)>) {
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(expr_id) {
            let slots = self.agg_type_slots(bare_ty).max(1);
            let shadow = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: shadow,
                ptr_slot,
                slot_count: slots,
            }));
            return (shadow, None);
        }
        if let Some((slot, _)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
        {
            return (slot, None);
        }
        let (slot, _) = self.resolve_vec_slot_and_elem(expr_id);
        if slot != 0 {
            return (slot, None);
        }
        if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(expr_id) {
            if matches!(ty.classify(), TypeKind::Vec(_)) || is_str_like_ty(ty.strip_ref()) {
                return (slot, None);
            }
        }
        (0, None)
    }

    pub(super) fn lower_print_value(&mut self, value: ExprId, newline: bool) -> u16 {
        if let Some((ExprView::StrLit(sym) | ExprView::ByteStrLit(sym), _)) =
            self.table.pod.expr_node(value)
        {
            let sidx = self.intern_str(self.table.symbols.resolve(sym));
            self.insts.push(MirInst::PrintStr {
                str_idx: sidx,
                newline,
            });
            return 0;
        }
        if !self.expr_touches_mut_ptr(value) {
            if let Some((bslot, bty)) =
                resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, value)
            {
                if is_str_like_ty(bty) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: bslot }));
                    if newline {
                        let nl_idx = self.intern_str("");
                        self.insts.push(MirInst::PrintStr {
                            str_idx: nl_idx,
                            newline: true,
                        });
                    }
                    return 0;
                }
            }
        }
        if self.expr_has_mixed_agg_ownership(value) {
            if let Some((
                ExprView::If {
                    cond,
                    then_expr,
                    else_expr,
                    has_else: true,
                },
                _,
            )) = self.table.pod.expr_node(value)
            {
                let le = self.alloc_label();
                let ld = self.alloc_label();
                self.stmt_temp_drop_frames.push(Vec::new());
                let cr = self.lower_expr(cond);
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: le,
                });
                let snap_before = self.drop_tracker.clone();
                let _ = self.lower_print_value(then_expr, newline);
                let snap_after_then = self.drop_tracker.clone();
                self.insts.push(MirInst::Jump(ld));
                self.insts.push(MirInst::Label(le));
                self.drop_tracker = snap_before.clone();
                let _ = self.lower_print_value(else_expr, newline);
                let snap_after_else = self.drop_tracker.clone();
                self.drop_tracker =
                    DropScopeTracker::reconcile_branch(snap_before, snap_after_then, snap_after_else);
                self.insts.push(MirInst::Label(ld));
                return 0;
            }
        }
        if self
            .infer_expr_agg_info(value)
            .is_some_and(|(ty, _)| is_str_like_ty(ty.strip_ref()))
        {
            if let Some((tmp, ty)) = self.eval_temp_agg_borrowed_slot(value) {
                if is_str_like_ty(ty.strip_ref()) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: tmp }));
                    if newline {
                        let nl_idx = self.intern_str("");
                        self.insts.push(MirInst::PrintStr {
                            str_idx: nl_idx,
                            newline: true,
                        });
                    }
                    return 0;
                }
            }
        }
        if self.is_slice_handle_expr(value) {
            if !self.allow_byte_slice_handle {
                let tmp = self.alloc_agg(4);
                let _ = self.lower_owned_agg_into_slots(value, tmp, TypeId::STR);
                self.insts
                    .push(MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: tmp }));
                self.free_temp_str(Some(tmp));
                if newline {
                    let nl_idx = self.intern_str("");
                    self.insts.push(MirInst::PrintStr {
                        str_idx: nl_idx,
                        newline: true,
                    });
                }
                return 0;
            }
            let sreg = self.lower_expr(value);
            let lreg = self.alloc_reg();
            self.insts
                .push(MirInst::SliceLen { dst: lreg, src: sreg });
            let tmp = self.alloc_agg(4);
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot: tmp }));
            MirEmitView {
                insts: &mut self.insts,
                next_reg: &mut self.next_reg,
                next_lbl: &mut self.next_lbl,
            }
            .emit_string_append(tmp, true, sreg, lreg);
            self.insts
                .push(MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: tmp }));
            self.free_temp_str(Some(tmp));
            if newline {
                let nl_idx = self.intern_str("");
                self.insts.push(MirInst::PrintStr {
                    str_idx: nl_idx,
                    newline: true,
                });
            }
            return sreg;
        }
        let vr = self.lower_expr(value);
        self.insts.push(MirInst::PrintInt { src: vr, newline });
        vr
    }
}

#[cfg(test)]
mod tests {
    use crate::core::pod_ast::{
        AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
        StructFieldDef,
    };
    use crate::core::{BinaryOp, ExprId, OptLevel, Span, SymbolId, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span {
        Span::new(0, 1)
    }

    fn bind1(a: SymbolId) -> [SymbolId; 8] {
        [
            a,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
        ]
    }

    fn call(table: &mut AstTable, name: &str, args: &[ExprId]) -> ExprId {
        let sym = table.symbols.intern(name);
        let (ls, ll) = table.pod.push_expr_list(args);
        table.pod.push_expr(
            ExprView::Call {
                callee: sym,
                list_start: ls,
                arg_count: ll,
            },
            sp(),
        )
    }

    fn str_from(table: &mut AstTable, s: &str) -> ExprId {
        let sym = table.symbols.intern(s);
        let lit = table.pod.push_expr(ExprView::StrLit(sym), sp());
        call(table, "String::from", &[lit])
    }

    fn register_option_enum(t: &mut AstTable) -> TypeId {
        let opt_sym = t.symbols.intern("Option");
        if let Some(idx) = t.enums.iter().position(|e| e.name == opt_sym) {
            return TypeId::enum_type(idx as u32);
        }
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
        let idx = t.enums.len();
        t.enums.push(EnumDef {
            name: opt_sym,
            name_span: sp(),
            variants: vec![
                EnumVariantDef {
                    name: none_s,
                    name_span: sp(),
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: sp(),
                },
                EnumVariantDef {
                    name: some_s,
                    name_span: sp(),
                    discriminant: 1,
                    payload_types: vec![TypeId::I32],
                    span: sp(),
                },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp(),
        });
        TypeId::enum_type(idx as u32)
    }

    fn assert_audited_zero_leak(t: &AstTable, expected_ret: i32) {
        let m0 = MirLowerer::lower_module(t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).expect("O0 execution failed");
        let r2 = MirVm::execute_audited(&m2, &[]).expect("O2 execution failed");
        assert_eq!(r0.0, expected_ret, "O0 unexpected return");
        assert_eq!(r2.0, expected_ret, "O2 unexpected return");
        assert_eq!(r0.2.live_allocs, 0);
        assert_eq!(r0.2.live_bytes, 0);
        assert_eq!(r0.2.double_frees, 0);
        assert_eq!(r0.2.use_after_frees, 0);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r2.2.double_frees, 0);
        assert_eq!(r2.2.use_after_frees, 0);
    }

    #[test]
    fn test_borrowed_nested_field_and_slice_index_len_starts_with_trim_zero_double_free() {
        let mut t = AstTable::default();
        let item_name = t.symbols.intern("Item");
        let box_name = t.symbols.intern("Boxed");
        let outer_name = t.symbols.intern("Outer");
        let f_id = t.symbols.intern("id");
        let f_name = t.symbols.intern("name");
        let f_items = t.symbols.intern("items");
        let f_boxes = t.symbols.intern("boxes");

        t.structs.push(StructDef {
            name: item_name,
            name_span: sp(),
            fields: vec![
                StructFieldDef {
                    name: f_id,
                    ty: TypeId::I32,
                    offset_bytes: 0,
                    slot_index: 0,
                    span: sp(),
                },
                StructFieldDef {
                    name: f_name,
                    ty: TypeId::STRING,
                    offset_bytes: 4,
                    slot_index: 1,
                    span: sp(),
                },
            ],
            size_bytes: 20,
            align_bytes: 4,
            total_slots: 5,
            is_copy: false,
            span: sp(),
        });
        let item_ty = TypeId::struct_type(0);
        let vec_item_ty = TypeId::vec_of(item_ty);

        t.structs.push(StructDef {
            name: box_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_items,
                ty: vec_item_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let box_ty = TypeId::struct_type(1);
        let vec_box_ty = TypeId::vec_of(box_ty);

        t.structs.push(StructDef {
            name: outer_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_boxes,
                ty: vec_box_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let outer_ty = TypeId::struct_type(2);

        let v1_sym = t.symbols.intern("v1");
        let vv_sym = t.symbols.intern("vv");
        let items_sym = t.symbols.intern("items");
        let b_sym = t.symbols.intern("b");
        let boxes_sym = t.symbols.intern("boxes");
        let o_sym = t.symbols.intern("o");

        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
        let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());

        let v1_new = call(&mut t, "Vec::new", &[]);
        let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
        let push_v1_a = call(&mut t, "Vec::push", &[v1_var, c10]);
        let push_v1_b = call(&mut t, "Vec::push", &[v1_var, c20]);
        let vv_new = call(&mut t, "Vec::new", &[]);
        let vv_var = t.pod.push_expr(ExprView::Var(vv_sym), sp());
        let push_vv = call(&mut t, "Vec::push", &[vv_var, v1_var]);

        let vv_0 = t.pod.push_expr(ExprView::ArrayIndex { base: vv_sym, index: c0 }, sp());
        let vv_0_len = call(&mut t, "Vec::len", &[vv_0]);
        let vv_0_1 = t.pod.push_expr(ExprView::SliceIndex { base: vv_0, index: c1 }, sp());

        let lit_hello = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("  hello ")), sp());
        let lit_he = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("  he")), sp());
        let lit_s2 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello")), sp());
        let s1 = call(&mut t, "String::from", &[lit_hello]);
        let s2 = call(&mut t, "String::from", &[lit_s2]);

        let (il1, ill1) = t.pod.push_expr_list(&[c10, s1]);
        let item1 = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: item_name,
                list_start: il1,
                list_len: ill1,
            },
            sp(),
        );
        let (il2, ill2) = t.pod.push_expr_list(&[c20, s2]);
        let item2 = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: item_name,
                list_start: il2,
                list_len: ill2,
            },
            sp(),
        );

        let items_new = call(&mut t, "Vec::new", &[]);
        let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
        let push_i1 = call(&mut t, "Vec::push", &[items_var, item1]);
        let push_i2 = call(&mut t, "Vec::push", &[items_var, item2]);
        let items_0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
        let items_0_name = t.pod.push_expr(ExprView::FieldAccess { base: items_0, field: f_name }, sp());
        let l_direct = call(&mut t, "String::len", &[items_0_name]);

        let (bl, bll) = t.pod.push_expr_list(&[items_var]);
        let b_init = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: box_name,
                list_start: bl,
                list_len: bll,
            },
            sp(),
        );
        let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
        let b_items = t.pod.push_expr(ExprView::FieldAccess { base: b_var, field: f_items }, sp());
        let b_items_0 = t.pod.push_expr(ExprView::SliceIndex { base: b_items, index: c0 }, sp());
        let b_items_0_name =
            t.pod.push_expr(ExprView::FieldAccess { base: b_items_0, field: f_name }, sp());
        let l_boxed = call(&mut t, "String::len", &[b_items_0_name]);
        let sw_boxed = call(&mut t, "__rux_str_starts_with", &[b_items_0_name, lit_he]);
        let trimmed = call(&mut t, "__rux_str_trim", &[b_items_0_name]);
        let l_trimmed = call(&mut t, "String::len", &[trimmed]);

        let boxes_new = call(&mut t, "Vec::new", &[]);
        let boxes_var = t.pod.push_expr(ExprView::Var(boxes_sym), sp());
        let push_b = call(&mut t, "Vec::push", &[boxes_var, b_var]);
        let (ol, oll) = t.pod.push_expr_list(&[boxes_var]);
        let o_init = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_name,
                list_start: ol,
                list_len: oll,
            },
            sp(),
        );
        let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
        let o_boxes = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_boxes }, sp());
        let o_b0 = t.pod.push_expr(ExprView::SliceIndex { base: o_boxes, index: c0 }, sp());
        let o_b0_items = t.pod.push_expr(ExprView::FieldAccess { base: o_b0, field: f_items }, sp());
        let o_b0_items_len = call(&mut t, "Vec::len", &[o_b0_items]);

        let acc_sym = t.symbols.intern("acc");
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let mut sum_pre = acc_var;
        for term in [vv_0_len, vv_0_1, l_boxed, sw_boxed, l_trimmed] {
            sum_pre = t.pod.push_expr(
                ExprView::Binary {
                    op: BinaryOp::Add,
                    lhs: sum_pre,
                    rhs: term,
                },
                sp(),
            );
        }
        let sum_post = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: o_b0_items_len,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: v1_sym, mutable: true, ty: TypeId::VEC_I32, init: v1_new }, sp()),
            (StmtView::Expr(push_v1_a), sp()),
            (StmtView::Expr(push_v1_b), sp()),
            (StmtView::Let { name: vv_sym, mutable: true, ty: TypeId::vec_of(TypeId::VEC_I32), init: vv_new }, sp()),
            (StmtView::Expr(push_vv), sp()),
            (StmtView::Let { name: items_sym, mutable: true, ty: vec_item_ty, init: items_new }, sp()),
            (StmtView::Expr(push_i1), sp()),
            (StmtView::Expr(push_i2), sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: l_direct }, sp()),
            (StmtView::Let { name: b_sym, mutable: false, ty: box_ty, init: b_init }, sp()),
            (StmtView::Assign { target: acc_sym, value: sum_pre }, sp()),
            (StmtView::Let { name: boxes_sym, mutable: true, ty: vec_box_ty, init: boxes_new }, sp()),
            (StmtView::Expr(push_b), sp()),
            (StmtView::Let { name: o_sym, mutable: false, ty: outer_ty, init: o_init }, sp()),
            (StmtView::Assign { target: acc_sym, value: sum_post }, sp()),
            (StmtView::Return(acc_var), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        // 8 (l_direct) + 2 (vv[0].len) + 20 (vv[0][1]) + 8 (l_boxed) + 1 (sw) + 5 (l_trimmed) + 2 (o.boxes[0].items.len) = 46
        assert_audited_zero_leak(&t, 46);
    }

    #[test]
    fn test_hashmap_remove_and_vec_pop_option_bindings_zero_leak_and_no_double_free() {
        let mut t = AstTable::default();
        let opt_ty = register_option_enum(&mut t);
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);

        let m_sym = t.symbols.intern("m");
        let v_sym = t.symbols.intern("v");
        let empty_v_sym = t.symbols.intern("ev");
        let old_sym = t.symbols.intern("_old");
        let miss_sym = t.symbols.intern("_miss");
        let p_sym = t.symbols.intern("_p");
        let p_empty_sym = t.symbols.intern("_pe");
        let get_sc_sym = t.symbols.intern("get_sc");
        let gv_sym = t.symbols.intern("gv");
        let total_sym = t.symbols.intern("total");

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("a")), sp());
        let kb = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("b")), sp());
        let km = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("missing")), sp());
        let va = str_from(&mut t, "hello");
        let vb = str_from(&mut t, "stay");
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka, va]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, kb, vb]);
        let rem_a = call(&mut t, "HashMap::remove", &[m_var, ka]);
        let rem_miss = call(&mut t, "HashMap::remove", &[m_var, km]);
        let get_b = call(&mut t, "HashMap::get", &[m_var, kb]);

        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let s_alpha = str_from(&mut t, "alpha");
        let s_beta = str_from(&mut t, "beta");
        let push_va = call(&mut t, "Vec::push", &[v_var, s_alpha]);
        let push_vb = call(&mut t, "Vec::push", &[v_var, s_beta]);
        let pop_v = call(&mut t, "Vec::pop", &[v_var]);

        let ev_new = call(&mut t, "Vec::new", &[]);
        let ev_var = t.pod.push_expr(ExprView::Var(empty_v_sym), sp());
        let pop_ev = call(&mut t, "Vec::pop", &[ev_var]);

        let opt_sym = t.symbols.intern("Option");
        let some_sym = t.symbols.intern("Some");
        let get_sc_var = t.pod.push_expr(ExprView::Var(get_sc_sym), sp());
        let one_e = t.pod.push_expr(ExprView::IntLit(1), sp());
        let zero_e = t.pod.push_expr(ExprView::IntLit(0), sp());
        let (ca_s, ca_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(gv_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let cond_raw = t.pod.push_expr(
            ExprView::Match {
                scrutinee: get_sc_var,
                arm_start: ca_s,
                arm_count: ca_c,
            },
            sp(),
        );
        let cond_get = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: cond_raw,
                rhs: zero_e,
            },
            sp(),
        );
        let gv_var = t.pod.push_expr(ExprView::Var(gv_sym), sp());
        let (ea_s, ea_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(gv_sym),
                binding_count: 1,
                body: gv_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let ext_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: get_sc_var,
                arm_start: ea_s,
                arm_count: ea_c,
            },
            sp(),
        );
        let gv_borrow = call(&mut t, "__elem_borrow", &[ext_match]);
        let gv_len = call(&mut t, "String::len", &[gv_var]);
        let total_var = t.pod.push_expr(ExprView::Var(total_sym), sp());
        let new_total = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: total_var,
                rhs: gv_len,
            },
            sp(),
        );
        let (ts, tl) = t.pod.push_stmts(&[
            (StmtView::Let { name: gv_sym, mutable: false, ty: TypeId::STRING, init: gv_borrow }, sp()),
            (StmtView::Assign { target: total_sym, value: new_total }, sp()),
        ]);

        let m_len = call(&mut t, "HashMap::len", &[m_var]);
        let v_len = call(&mut t, "Vec::len", &[v_var]);
        let mv_len = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: m_len,
                rhs: v_len,
            },
            sp(),
        );
        let ret_e = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: total_var,
                rhs: mv_len,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Let { name: old_sym, mutable: false, ty: opt_ty, init: rem_a }, sp()),
            (StmtView::Let { name: miss_sym, mutable: false, ty: opt_ty, init: rem_miss }, sp()),
            (StmtView::Let { name: v_sym, mutable: true, ty: vec_str_ty, init: v_new }, sp()),
            (StmtView::Expr(push_va), sp()),
            (StmtView::Expr(push_vb), sp()),
            (StmtView::Let { name: p_sym, mutable: false, ty: opt_ty, init: pop_v }, sp()),
            (StmtView::Let { name: empty_v_sym, mutable: true, ty: vec_str_ty, init: ev_new }, sp()),
            (StmtView::Let { name: p_empty_sym, mutable: false, ty: opt_ty, init: pop_ev }, sp()),
            (StmtView::Let { name: total_sym, mutable: true, ty: TypeId::I32, init: zero_e }, sp()),
            (StmtView::Let { name: get_sc_sym, mutable: false, ty: TypeId::UNKNOWN, init: get_b }, sp()),
            (
                StmtView::IfStmt {
                    cond: cond_get,
                    then_start: ts,
                    then_len: tl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(ret_e), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        // "stay".len() = 4, m.len() = 1, v.len() = 1 => 6
        assert_audited_zero_leak(&t, 6);
    }

    #[test]
    fn test_if_let_remove_and_while_let_pop_transfer_ownership_without_double_free() {
        let mut t = AstTable::default();
        let _opt_ty = register_option_enum(&mut t);
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);

        let m_sym = t.symbols.intern("m");
        let v_sym = t.symbols.intern("v");
        let acc_sym = t.symbols.intern("acc");
        let sc_rem_sym = t.symbols.intern("sc_rem");
        let rm_sym = t.symbols.intern("rm");
        let sc_pop_sym = t.symbols.intern("sc_pop");
        let p_sym = t.symbols.intern("p");

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("k1")), sp());
        let va = str_from(&mut t, "hello");
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka, va]);
        let rem1 = call(&mut t, "HashMap::remove", &[m_var, ka]);

        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let s1 = str_from(&mut t, "ab");
        let s2 = str_from(&mut t, "cde");
        let push1 = call(&mut t, "Vec::push", &[v_var, s1]);
        let push2 = call(&mut t, "Vec::push", &[v_var, s2]);
        let pop_e = call(&mut t, "Vec::pop", &[v_var]);

        let opt_sym = t.symbols.intern("Option");
        let some_sym = t.symbols.intern("Some");
        let zero_e = t.pod.push_expr(ExprView::IntLit(0), sp());
        let one_e = t.pod.push_expr(ExprView::IntLit(1), sp());

        // `if let Some(rm) = m.remove("k1") { acc = acc + rm.len(); }`
        let sc_rem_var = t.pod.push_expr(ExprView::Var(sc_rem_sym), sp());
        let rm_var = t.pod.push_expr(ExprView::Var(rm_sym), sp());
        let (rc_s, rc_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(rm_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let rc_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_rem_var,
                arm_start: rc_s,
                arm_count: rc_c,
            },
            sp(),
        );
        let rem_cond = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: rc_match,
                rhs: zero_e,
            },
            sp(),
        );
        let (re_s, re_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(rm_sym),
                binding_count: 1,
                body: rm_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let rem_ext = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_rem_var,
                arm_start: re_s,
                arm_count: re_c,
            },
            sp(),
        );
        let rm_len = call(&mut t, "String::len", &[rm_var]);
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let acc_plus_rm = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: rm_len,
            },
            sp(),
        );
        let (rts, rtl) = t.pod.push_stmts(&[
            (StmtView::Let { name: rm_sym, mutable: true, ty: TypeId::STRING, init: rem_ext }, sp()),
            (StmtView::Assign { target: acc_sym, value: acc_plus_rm }, sp()),
        ]);

        // `while let Some(p) = v.pop() { acc = acc + p.len(); }`
        let sc_pop_var = t.pod.push_expr(ExprView::Var(sc_pop_sym), sp());
        let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
        let (pc_s, pc_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(p_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let pc_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_pop_var,
                arm_start: pc_s,
                arm_count: pc_c,
            },
            sp(),
        );
        let pop_cond = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: pc_match,
                rhs: zero_e,
            },
            sp(),
        );
        let pop_not_ok = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Eq,
                lhs: pop_cond,
                rhs: zero_e,
            },
            sp(),
        );
        let (pe_s, pe_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(p_sym),
                binding_count: 1,
                body: p_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let pop_ext = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_pop_var,
                arm_start: pe_s,
                arm_count: pe_c,
            },
            sp(),
        );
        let p_len = call(&mut t, "String::len", &[p_var]);
        let acc_plus_p = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: p_len,
            },
            sp(),
        );
        let (brk_s, _) = t.pod.push_stmts(&[(StmtView::Break, sp())]);
        let (ws, wl) = t.pod.push_stmts(&[
            (StmtView::Let { name: sc_pop_sym, mutable: false, ty: TypeId::UNKNOWN, init: pop_e }, sp()),
            (
                StmtView::IfStmt {
                    cond: pop_not_ok,
                    then_start: brk_s,
                    then_len: 1,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Let { name: p_sym, mutable: true, ty: TypeId::STRING, init: pop_ext }, sp()),
            (StmtView::Assign { target: acc_sym, value: acc_plus_p }, sp()),
        ]);
        let true_e = t.pod.push_expr(ExprView::BoolLit(true), sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Let { name: v_sym, mutable: true, ty: vec_str_ty, init: v_new }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: zero_e }, sp()),
            (StmtView::Let { name: sc_rem_sym, mutable: false, ty: TypeId::UNKNOWN, init: rem1 }, sp()),
            (
                StmtView::IfStmt {
                    cond: rem_cond,
                    then_start: rts,
                    then_len: rtl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond: true_e,
                    body_start: ws,
                    body_len: wl,
                },
                sp(),
            ),
            (StmtView::Return(acc_var), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        // "hello" (5) + "ab" (2) + "cde" (3) = 10
        assert_audited_zero_leak(&t, 10);
    }

    #[test]
    fn test_r4_string_push_str_shared_borrow_var_field_and_elem_borrow_no_double_free() {
        let mut t = AstTable::default();
        let item_name = t.symbols.intern("Item");
        let holder_name = t.symbols.intern("Holder");
        let f_tag = t.symbols.intern("tag");
        let f_name = t.symbols.intern("name");

        t.structs.push(StructDef {
            name: item_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_name,
                ty: TypeId::STRING,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let item_ty = TypeId::struct_type(0);

        t.structs.push(StructDef {
            name: holder_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_tag,
                ty: TypeId::STRING,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let holder_ty = TypeId::struct_type(1);

        let s_tmp_lit = str_from(&mut t, "!");
        let (fms, fml) = t.pod.push_stmts(&[(StmtView::Return(s_tmp_lit), sp())]);
        let mk_bang = t.symbols.intern("make_bang");
        t.functions.push(FunctionDef {
            name: mk_bang,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::STRING,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: fms,
            stmt_len: fml,
            span: sp(),
        });

        let s_sym = t.symbols.intern("s");
        let o_sym = t.symbols.intern("o");
        let items_sym = t.symbols.intern("items");
        let k_sym = t.symbols.intern("k");
        let acc_sym = t.symbols.intern("acc");
        let fmt_sym = t.symbols.intern("fmt");
        let r_field_sym = t.symbols.intern("r_field");

        let s_init = str_from(&mut t, "var");
        let tag_init = str_from(&mut t, "outer");
        let (hl, hll) = t.pod.push_expr_list(&[tag_init]);
        let o_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: holder_name, list_start: hl, list_len: hll },
            sp(),
        );
        let items_ty = TypeId::vec_of(item_ty);
        let items_new = call(&mut t, "Vec::new", &[]);
        let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
        let name_init = str_from(&mut t, "elem");
        let (il, ill) = t.pod.push_expr_list(&[name_init]);
        let item_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: item_name, list_start: il, list_len: ill },
            sp(),
        );
        let push_item = call(&mut t, "Vec::push", &[items_var, item_init]);

        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
        let k_var = t.pod.push_expr(ExprView::Var(k_sym), sp());
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let fmt_var = t.pod.push_expr(ExprView::Var(fmt_sym), sp());
        let fmt_new = call(&mut t, "String::new", &[]);

        let s_borrow = t.pod.push_expr(
            ExprView::Borrow { kind: crate::core::BorrowKind::Shared, target: s_sym },
            sp(),
        );
        let o_borrow_tag = t.pod.push_expr(
            ExprView::BorrowField { kind: crate::core::BorrowKind::Shared, base: o_sym, field: f_tag },
            sp(),
        );
        let r_field_var = t.pod.push_expr(ExprView::Var(r_field_sym), sp());
        let items_borrow = t.pod.push_expr(
            ExprView::Borrow { kind: crate::core::BorrowKind::Shared, target: items_sym },
            sp(),
        );
        let item0_idx = t.pod.push_expr(
            ExprView::ArrayIndex { base: items_sym, index: c0 },
            sp(),
        );
        let elem0_borrow = call(&mut t, "__elem_borrow", &[items_borrow, item0_idx]);
        let elem0_name = t.pod.push_expr(
            ExprView::FieldAccess { base: elem0_borrow, field: f_name },
            sp(),
        );
        let bang_call = call(&mut t, "make_bang", &[]);

        let push1 = call(&mut t, "String::push_str", &[fmt_var, s_borrow]);
        let push2 = call(&mut t, "String::push_str", &[fmt_var, o_borrow_tag]);
        let push3 = call(&mut t, "String::push_str", &[fmt_var, r_field_var]);
        let push4 = call(&mut t, "String::push_str", &[fmt_var, elem0_name]);
        let push5 = call(&mut t, "String::push_str", &[fmt_var, bang_call]);
        let fmt_len = call(&mut t, "String::len", &[fmt_var]);
        let acc_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: fmt_len }, sp());
        let k_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: k_var, rhs: c1 }, sp());

        let (ws, wl) = t.pod.push_stmts(&[
            (StmtView::Let { name: fmt_sym, mutable: true, ty: TypeId::STRING, init: fmt_new }, sp()),
            (StmtView::Let { name: r_field_sym, mutable: false, ty: TypeId::STRING, init: o_borrow_tag }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Expr(push3), sp()),
            (StmtView::Expr(push4), sp()),
            (StmtView::Expr(push5), sp()),
            (StmtView::Assign { target: acc_sym, value: acc_next }, sp()),
            (StmtView::Assign { target: k_sym, value: k_next }, sp()),
        ]);
        let w_cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: k_var, rhs: c5 }, sp());

        let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
        let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
        let o_tag = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_tag }, sp());
        let s_len_after = call(&mut t, "String::len", &[s_var]);
        let o_tag_len_after = call(&mut t, "String::len", &[o_tag]);
        let ret_a = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: s_len_after }, sp());
        let ret_total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: ret_a, rhs: o_tag_len_after }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: o_sym, mutable: false, ty: holder_ty, init: o_init }, sp()),
            (StmtView::Let { name: items_sym, mutable: true, ty: items_ty, init: items_new }, sp()),
            (StmtView::Expr(push_item), sp()),
            (StmtView::Let { name: k_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: w_cond, body_start: ws, body_len: wl }, sp()),
            (StmtView::Return(ret_total), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        // Each iter: "var"(3) + "outer"(5) + "outer"(5) + "elem"(4) + "!"(1) = 18; 5 * 18 = 90 + 3 + 5 = 98
        assert_audited_zero_leak(&t, 98);
    }
}
