//! Built-in dynamic String, slice, Vec, and OS intrinsic MIR lowering methods
//! for [super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::ExprView;
use crate::core::{ExprId, TypeId, TypeKind};
use super::super::agg_help::{is_str_like_ty, resolve_nested_agg_slot};
use super::super::drop_lower::DropScopeTracker;
use super::super::fn_ctx::FnLowerer;
use super::super::ir::{MirFloatOp, MirInst, MirPtrOp, MirVecOp, SysIntrinsic};
use super::super::rt::{MapEmitOp, RtEmitOp, StrSource};

impl<'a> FnLowerer<'a> {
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
        self.emit_rt(RtEmitOp::StringAppend {
            dest_slot,
            is_lit,
            src_id,
            len_reg,
        });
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
                self.emit_push_int_for_expr(dest_slot, args[1], val_reg, buf_slot);
                if let Some(wb) = writeback {
                    self.emit_elem_borrow_writeback(&wb);
                }
                Some(0)
            }
            "__rux_str_trim" if !args.is_empty() => {
                let (src, tmp) = self.prepare_str_input(args[0]);
                let ret = match (src, dest_base) {
                    (StrSource::SliceHandle(h), None) => {
                        self.emit_rt(RtEmitOp::StrTrimSlice { slice_reg: h })
                    }
                    (_, Some(db)) => {
                        self.emit_rt(RtEmitOp::StrTrimToDyn { src, dest_slot: db });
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
                let res = self.emit_rt(RtEmitOp::StrStartsWith {
                    src: s_src,
                    prefix: p_src,
                });
                self.free_temp_str(s_tmp);
                self.free_temp_str(p_tmp);
                Some(res)
            }
            "__rux_str_parse_i32" if !args.is_empty() => {
                let (src, tmp) = self.prepare_str_input(args[0]);
                let dst_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
                let tag = self.emit_rt(RtEmitOp::StrParseI32 {
                    src,
                    dst_res_slot: dst_slot,
                });
                self.free_temp_str(tmp);
                Some(if dest_base.is_some() { 0 } else { tag })
            }
            "__rux_hashmap_cap" if !args.is_empty() => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                Some(self.emit_map(MapEmitOp::Cap { layout }))
            }
            "__rux_hashmap_slot_occupied" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.emit_map(MapEmitOp::SlotOccupied { layout, idx_reg }))
            }
            "__rux_hashmap_slot_key" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.emit_map(MapEmitOp::SlotKey {
                    layout,
                    idx_reg,
                    dest_slot_opt: dest_base,
                }))
            }
            "__rux_hashmap_slot_val" if args.len() >= 2 => {
                let Some(layout) = self.resolve_map_layout(args[0]) else {
                    return Some(0);
                };
                let idx_reg = (self.eval_expr_cb)(self, args[1]);
                Some(self.emit_map(MapEmitOp::SlotVal {
                    layout,
                    idx_reg,
                    dest_slot_opt: dest_base,
                }))
            }
            _ => None,
        }
    }

    pub(super) fn lower_subslice_expr(&mut self, base: ExprId, start: ExprId, end: ExprId) -> u16 {
        let br = (self.eval_expr_cb)(self, base);
        let sr = (self.eval_expr_cb)(self, start);
        let er = (self.eval_expr_cb)(self, end);
        self.emit_rt(RtEmitOp::SubslicePack { br, sr, er })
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
                let cr = (self.eval_expr_cb)(self, cond);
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
            let sreg = (self.eval_expr_cb)(self, value);
            let lreg = self.alloc_reg();
            self.insts
                .push(MirInst::SliceLen { dst: lreg, src: sreg });
            let tmp = self.alloc_agg(4);
            self.insts
                .push(MirInst::VecOp(MirVecOp::Init { base_slot: tmp }));
            self.emit_rt(RtEmitOp::StringAppend {
                dest_slot: tmp,
                is_lit: true,
                src_id: sreg,
                len_reg: lreg,
            });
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
        let vr = (self.eval_expr_cb)(self, value);
        if let Some(ft) = self
            .infer_expr_scalar_ty(value, 0)
            .map(|t| t.strip_ref())
            .filter(|t| t.is_float())
        {
            self.insts.push(MirInst::FloatOp(MirFloatOp::Print {
                src: vr,
                is_f64: ft == TypeId::F64,
                newline,
            }));
            return vr;
        }
        self.emit_print_int_for_expr(value, vr, newline);
        vr
    }
}

