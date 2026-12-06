//! Built-in dynamic String, slice, Vec, and OS intrinsic MIR lowering methods
//! for [crate::mir::fn_ctx::FnLowerer].

pub(in crate::mir::lower) mod d5_builtins;
mod d5_str_vec;
mod fmt_ext;
mod map;
mod sys_bridge;

use crate::core::cold_meta::LangItem;
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::{
    is_str_like_ty, resolve_nested_agg_slot, resolve_type_layout_mir,
};
use crate::mir::drop_lower::DropScopeTracker;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    BitIntrinsicKind, FloatCvtKind, MirFloatOp, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp,
    SysIntrinsic,
};
use crate::mir::rt::{MapEmitOp, RtEmitOp, StrSource};

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn try_lower_sys_intrinsic(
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

    pub(in crate::mir::lower) fn try_lower_str_eq_binary(
        &mut self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Option<u16> {
        let is_eq = matches!(op, BinaryOp::Eq | BinaryOp::Ne);
        let is_ord = matches!(
            op,
            BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::ULt
                | BinaryOp::ULe
                | BinaryOp::UGt
                | BinaryOp::UGe
        );
        if !is_eq && !is_ord {
            return None;
        }
        let lhs_is_str = self
            .infer_d5_or_base_agg_info(lhs)
            .is_some_and(|(t, _)| is_str_like_ty(t.strip_ref()))
            || self.is_slice_handle_expr(lhs);
        let rhs_is_str = self
            .infer_d5_or_base_agg_info(rhs)
            .is_some_and(|(t, _)| is_str_like_ty(t.strip_ref()))
            || self.is_slice_handle_expr(rhs);
        if is_eq {
            if let (Some((lt_raw, ls)), Some((rt_raw, rs))) = (
                self.infer_d5_or_base_agg_info(lhs),
                self.infer_d5_or_base_agg_info(rhs),
            ) {
                let lt = lt_raw.strip_ref();
                let rt = rt_raw.strip_ref();
                let l_arr = match lt.classify() {
                    TypeKind::Array(et, n) => Some((et, n)),
                    TypeKind::ArrayI32(n) => Some((TypeId::I32, n)),
                    _ => None,
                };
                let r_arr = match rt.classify() {
                    TypeKind::Array(et, n) => Some((et, n)),
                    TypeKind::ArrayI32(n) => Some((TypeId::I32, n)),
                    _ => None,
                };
                if let (Some((et, ln)), Some((_, rn))) = (l_arr, r_arr) {
                    if ln == rn {
                        return Some(self.lower_fixed_array_eq(
                            op == BinaryOp::Ne,
                            lhs,
                            rhs,
                            lt,
                            et,
                            ln,
                            ls.max(rs),
                        ));
                    }
                }
            }
        }
        if !(lhs_is_str && rhs_is_str) {
            return None;
        }
        let (l_src, l_tmp) = self.prepare_str_input(lhs);
        let (r_src, r_tmp) = self.prepare_str_input(rhs);
        let res = if is_eq {
            self.emit_rt(RtEmitOp::StrEq {
                lhs: l_src,
                rhs: r_src,
                is_ne: op == BinaryOp::Ne,
            })
        } else {
            self.emit_str_lex_cmp(op, l_src, r_src)
        };
        self.free_temp_str(r_tmp);
        self.free_temp_str(l_tmp);
        Some(res)
    }

    pub(in crate::mir::lower) fn prepare_str_input(&mut self, eid: ExprId) -> (StrSource, Option<u16>) {
        if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(eid) {
            if is_str_like_ty(ty.strip_ref()) {
                return (StrSource::DynStringSlot(slot), None);
            }
        }
        (StrSource::SliceHandle((self.eval_expr_cb)(self, eid)), None)
    }

    pub(in crate::mir::lower) fn free_temp_str(&mut self, tmp: Option<u16>) {
        if let Some(base_slot) = tmp {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot,
                elem_bytes: 1,
            }));
        }
    }

    pub(in crate::mir::lower) fn lower_string_push_str(&mut self, dest_slot: u16, arg_expr: ExprId) {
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
                if !self.allow_byte_slice_handle && self.is_slice_handle_expr(arg_expr) {
                    let tmp = self.alloc_agg(4);
                    let _ = self.lower_owned_agg_into_slots(arg_expr, tmp, TypeId::STR);
                    let lreg = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: lreg,
                        base_slot: tmp + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                    temp_to_free = Some(tmp);
                    (false, tmp, lreg)
                } else {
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

    pub(in crate::mir::lower) fn try_lower_builtin_call(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if let Some(dst) = self.try_lower_sys_bridge(callee_name, args, dest_base) {
            return Some(dst);
        }
        if let Some(dst) = self.try_lower_std_rt_call(callee_name, args, dest_base) {
            return Some(dst);
        }
        if let Some(dst) = self.try_lower_fmt_spec_builtin(callee_name, args) {
            return Some(dst);
        }
        if let Some(dst) = self.try_lower_d5_builtin_call(callee_name, args, dest_base) {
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
                let is_str_val = self
                    .infer_d5_or_base_agg_info(args[1])
                    .is_some_and(|(ty, _)| is_str_like_ty(ty.strip_ref()))
                    || self.is_slice_handle_expr(args[1]);
                if is_str_val {
                    self.lower_string_push_str(dest_slot, args[1]);
                } else {
                    let val_reg = (self.eval_expr_cb)(self, args[1]);
                    let buf_slot = self.alloc_agg(12);
                    self.emit_push_int_for_expr(dest_slot, args[1], val_reg, buf_slot);
                }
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
            "__rux_str_starts_with" | "__rux_str_ends_with" if args.len() >= 2 => {
                let (s_src, s_tmp) = self.prepare_str_input(args[0]);
                let (p_src, p_tmp) = self.prepare_str_input(args[1]);
                let op = if callee_name == "__rux_str_ends_with" {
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

    pub(in crate::mir::lower) fn lower_subslice_expr(&mut self, base: ExprId, start: ExprId, end: ExprId) -> u16 {
        let br = (self.eval_expr_cb)(self, base);
        let sr = (self.eval_expr_cb)(self, start);
        let er = (self.eval_expr_cb)(self, end);
        self.emit_rt(RtEmitOp::SubslicePack { br, sr, er })
    }

    pub(in crate::mir::lower) fn resolve_or_eval_vec_slot(&mut self, expr_id: ExprId) -> (u16, Option<(TypeId, u16)>) {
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

    pub(in crate::mir::lower) fn lower_print_value(&mut self, value: ExprId, newline: bool) -> u16 {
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
            .infer_d5_or_base_agg_info(value)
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

    fn resolve_transmute_src_ty(&self, expr: ExprId) -> Option<TypeId> {
        if let Some((agg_ty, _)) = self.infer_expr_agg_info(expr) {
            return Some(agg_ty);
        }
        if let Some(sc_ty) = self.infer_expr_scalar_ty(expr, 0) {
            return Some(sc_ty);
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v)? {
            ExprView::IntLit(_) => Some(TypeId::I32),
            ExprView::StrLit(_) => Some(TypeId::STR),
            ExprView::ByteStrLit(_) => Some(TypeId::BYTES),
            _ => None,
        }
    }

    pub(in crate::mir::lower) fn lower_transmute_scalar(&mut self, expr: ExprId, target_ty: TypeId) -> u16 {
        let target_ty = self.resolve_mir_ty(target_ty);
        if target_ty.is_raw_ptr() {
            let ptr_slot = self.alloc_agg(2);
            let _ = self.lower_transmute_agg(expr, ptr_slot, target_ty);
            return 0;
        }
        if self.is_agg_ty(target_ty) {
            let slots = self.agg_type_slots(target_ty).max(1);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_transmute_agg(expr, tmp, target_ty);
            return 0;
        }
        let src_ty = self.resolve_transmute_src_ty(expr).unwrap_or(TypeId::I32);
        let src_bare = src_ty.strip_ref();
        let dst_bare = target_ty.strip_ref();

        if src_bare == TypeId::F32 && matches!(dst_bare, TypeId::I32 | TypeId::U32 | TypeId::CHAR) {
            let src = (self.eval_expr_cb)(self, expr);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToBits,
                dst,
                src,
            }));
            return dst;
        }
        if matches!(src_bare, TypeId::I32 | TypeId::U32 | TypeId::CHAR) && dst_bare == TypeId::F32 {
            let src = (self.eval_expr_cb)(self, expr);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32FromBits,
                dst,
                src,
            }));
            return dst;
        }
        if src_bare == TypeId::F64 && dst_bare.is_64bit_int() {
            let src = (self.eval_expr_cb)(self, expr);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToBits,
                dst,
                src,
            }));
            return dst;
        }
        if src_bare.is_64bit_int() && dst_bare == TypeId::F64 {
            let src = self.coerce_reg_for_64(expr, TypeId::U64);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64FromBits,
                dst,
                src,
            }));
            return dst;
        }
        if src_bare.is_raw_ptr() {
            let ptr_slot = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(expr, ptr_slot);
            let addr = self.alloc_reg();
            self.insts
                .push(MirInst::PtrOp(MirPtrOp::PtrToInt { dst: addr, ptr_slot }));
            if dst_bare == TypeId::F64 {
                let dst = self.alloc_reg();
                self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                    kind: FloatCvtKind::F64FromBits,
                    dst,
                    src: addr,
                }));
                return dst;
            }
            return addr;
        }
        if (matches!(src_bare, TypeId::I32 | TypeId::U32 | TypeId::CHAR)
            && matches!(dst_bare, TypeId::I32 | TypeId::U32 | TypeId::CHAR))
            || (src_bare.is_64bit_int() && dst_bare.is_64bit_int())
            || src_bare == dst_bare
        {
            if dst_bare.is_64bit_int() {
                return self.coerce_reg_for_64(expr, dst_bare);
            }
            return (self.eval_expr_cb)(self, expr);
        }

        if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(expr) {
            if let Some(&(src_slot, _)) = self.agg_vars.get(&sym) {
                return self.emit_stack_load_bytes_exact(src_slot, 0, target_ty, false);
            }
        }
        let slots = resolve_type_layout_mir(self.table, self.all_modules, target_ty)
            .0
            .div_ceil(4)
            .max(1) as u16;
        let tmp = self.alloc_agg(slots);
        if self.is_agg_ty(src_ty) {
            let prev_own = self.own_agg_dest;
            self.own_agg_dest = false;
            let _ = (self.eval_agg_cb)(self, expr, tmp, src_ty);
            self.own_agg_dest = prev_own;
        } else {
            let r = (self.eval_expr_cb)(self, expr);
            self.emit_stack_store_bytes_exact(tmp, 0, r, src_ty, false);
        }
        self.emit_stack_load_bytes_exact(tmp, 0, target_ty, false)
    }

    pub(in crate::mir) fn lower_transmute_agg(
        &mut self,
        expr: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let dest_ty = self.resolve_mir_ty(dest_ty);
        let src_ty = self.resolve_transmute_src_ty(expr).unwrap_or(dest_ty);
        let src_bare = src_ty.strip_ref();
        if dest_ty.is_raw_ptr() {
            if src_bare.is_raw_ptr() {
                let _ = self.lower_raw_ptr_into_slot(expr, dest_base);
                return 0;
            }
            let addr_reg = if src_bare == TypeId::F64 {
                let f = (self.eval_expr_cb)(self, expr);
                let r = self.alloc_reg();
                self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                    kind: FloatCvtKind::F64ToBits,
                    dst: r,
                    src: f,
                }));
                r
            } else if src_bare.is_64bit_int() {
                self.coerce_reg_for_64(expr, TypeId::USIZE)
            } else {
                let tmp = self.alloc_agg(2);
                let prev_own = self.own_agg_dest;
                self.own_agg_dest = false;
                let _ = (self.eval_agg_cb)(self, expr, tmp, src_ty);
                self.own_agg_dest = prev_own;
                let r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad64 {
                    dst: r,
                    base_slot: tmp,
                    index_reg: 0,
                    has_index: false,
                });
                r
            };
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: dest_base,
                addr_reg,
            }));
            return 0;
        }
        if src_bare.is_raw_ptr() {
            let ptr_slot = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(expr, ptr_slot);
            let addr_reg = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst: addr_reg,
                ptr_slot,
            }));
            self.insts.push(MirInst::StackStore64 {
                base_slot: dest_base,
                index_reg: 0,
                has_index: false,
                src: addr_reg,
            });
            return 0;
        }
        if self.is_agg_ty(src_ty) {
            let prev_own = self.own_agg_dest;
            self.own_agg_dest = false;
            let r = (self.eval_agg_cb)(self, expr, dest_base, src_ty);
            self.own_agg_dest = prev_own;
            return r;
        }
        let r = (self.eval_expr_cb)(self, expr);
        let zr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
        self.insts.push(MirInst::StackStore {
            base_slot: dest_base,
            index_reg: 0,
            has_index: false,
            src: zr,
        });
        self.emit_stack_store_bytes_exact(dest_base, 0, r, src_ty, false);
        r
    }

    fn resolve_intrinsic_ptr_elem_bytes(&self, args: &[ExprId], ptr_arg_idx: usize) -> u32 {
        if let Some(&arg) = args.get(ptr_arg_idx) {
            if let Some((pty, _)) = self.infer_expr_agg_info(arg) {
                if let Some((pointee, _)) = pty.strip_one_raw_ptr() {
                    return resolve_type_layout_mir(self.table, self.all_modules, pointee).0;
                }
            }
        }
        1
    }

    fn ty_needs_drop_mir(&self, ty: TypeId) -> bool {
        self.ty_needs_drop_depth(ty, 0)
    }

    fn ty_needs_drop_depth(&self, ty: TypeId, depth: usize) -> bool {
        let ty = self.resolve_mir_ty(ty);
        if depth >= 16 || ty.is_explicit_ref() || ty.is_raw_ptr() {
            return false;
        }
        if ty == TypeId::STRING {
            return true;
        }
        if matches!(
            ty,
            TypeId::STR
                | TypeId::BYTES
                | TypeId::UNIT
                | TypeId::NEVER
                | TypeId::BOOL
                | TypeId::CHAR
                | TypeId::F32
                | TypeId::F64
                | TypeId::ORDERING
                | TypeId::UNKNOWN
                | TypeId::GENERIC_T
        ) || ty.is_integer()
            || ty.is_atomic()
        {
            return false;
        }
        match ty.classify() {
            TypeKind::Vec(_) | TypeKind::Map(_, _) => true,
            TypeKind::Array(elem, _) => self.ty_needs_drop_depth(elem, depth + 1),
            TypeKind::Struct(sidx) => {
                let Some(sdef) = self.table.structs.get(sidx) else {
                    return false;
                };
                if self
                    .table
                    .cold
                    .lang_item(LangItem::ManuallyDrop)
                    .is_some_and(|sym| sdef.name == sym)
                    || self
                        .table
                        .cold
                        .lang_item(LangItem::PhantomData)
                        .is_some_and(|sym| sdef.name == sym)
                {
                    return false;
                }
                if self.struct_has_direct_drop(sidx) {
                    return true;
                }
                sdef.fields.iter().enumerate().any(|(fi, f)| {
                    !self.struct_field_skips_drop(sidx, fi, f.ty)
                        && self.ty_needs_drop_depth(f.ty, depth + 1)
                })
            }
            TypeKind::Enum(eidx) => self.table.enums.get(eidx).is_some_and(|edef| {
                edef.variants.iter().any(|v| {
                    v.payload_types
                        .iter()
                        .any(|&pty| self.ty_needs_drop_depth(pty, depth + 1))
                })
            }),
            _ => false,
        }
    }

    pub(in crate::mir::lower) fn try_lower_intrinsic_call(
        &mut self,
        cname: &str,
        args: &[ExprId],
    ) -> Option<u16> {
        if !cname.starts_with("intrinsic::") {
            return None;
        }
        match cname {
            "intrinsic::copy_nonoverlapping" | "intrinsic::copy" if args.len() >= 3 => {
                let nonoverlapping = cname == "intrinsic::copy_nonoverlapping";
                let elem_bytes = self.resolve_intrinsic_ptr_elem_bytes(args, 0);
                let src_ptr_slot = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(args[0], src_ptr_slot);
                let dst_ptr_slot = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(args[1], dst_ptr_slot);
                let count_reg = self.coerce_reg_for_64(args[2], TypeId::USIZE);
                if elem_bytes > 0 {
                    self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                        dst_ptr_slot,
                        src_ptr_slot,
                        count_reg,
                        elem_bytes,
                        nonoverlapping,
                    }));
                }
                Some(0)
            }
            "intrinsic::write_bytes" if args.len() >= 3 => {
                let elem_bytes = self.resolve_intrinsic_ptr_elem_bytes(args, 0);
                let dst_ptr_slot = self.alloc_agg(2);
                let _ = self.lower_raw_ptr_into_slot(args[0], dst_ptr_slot);
                let byte_reg = (self.eval_expr_cb)(self, args[1]);
                let count_reg = self.coerce_reg_for_64(args[2], TypeId::USIZE);
                if elem_bytes > 0 {
                    self.insts
                        .push(MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                            dst_ptr_slot,
                            byte_reg,
                            count_reg,
                            elem_bytes,
                        }));
                }
                Some(0)
            }
            "intrinsic::ctlz"
            | "intrinsic::cttz"
            | "intrinsic::ctpop"
            | "intrinsic::bswap"
            | "intrinsic::rol"
            | "intrinsic::ror"
                if !args.is_empty() =>
            {
                let op = match cname {
                    "intrinsic::ctlz" => BitIntrinsicKind::Ctlz,
                    "intrinsic::cttz" => BitIntrinsicKind::Cttz,
                    "intrinsic::ctpop" => BitIntrinsicKind::Ctpop,
                    "intrinsic::bswap" => BitIntrinsicKind::Bswap,
                    "intrinsic::rol" => BitIntrinsicKind::Rol,
                    _ => BitIntrinsicKind::Ror,
                };
                let arg_ty = self
                    .infer_expr_scalar_ty(args[0], 0)
                    .map(|t| t.strip_ref())
                    .unwrap_or(TypeId::U32);
                let is_64 = arg_ty.is_64bit_int();
                let src = if is_64 {
                    self.coerce_reg_for_64(args[0], arg_ty)
                } else {
                    (self.eval_expr_cb)(self, args[0])
                };
                let shift_reg = if matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror)
                    && args.len() >= 2
                {
                    (self.eval_expr_cb)(self, args[1])
                } else {
                    0
                };
                let dst = self.alloc_reg();
                self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op,
                    is_64,
                    dst,
                    src,
                    shift_reg,
                }));
                Some(dst)
            }
            "intrinsic::likely" | "intrinsic::unlikely" if !args.is_empty() => {
                Some((self.eval_expr_cb)(self, args[0]))
            }
            "intrinsic::black_box" if !args.is_empty() => {
                if let Some((agg_ty, slots)) = self.infer_expr_agg_info(args[0]) {
                    if agg_ty.is_raw_ptr() {
                        let ptr_slot = self.alloc_agg(2);
                        let _ = self.lower_raw_ptr_into_slot(args[0], ptr_slot);
                        let r0 = self.alloc_reg();
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                            dst: r0,
                            ptr_slot,
                        }));
                        let r1 = self.alloc_reg();
                        self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                            dst: r1,
                            src: r0,
                            is_64: true,
                        }));
                        return Some(r1);
                    }
                    let tmp = self.alloc_agg(slots.max(1));
                    let _ = (self.eval_agg_cb)(self, args[0], tmp, agg_ty);
                    return Some(0);
                }
                let arg_ty = self
                    .infer_expr_scalar_ty(args[0], 0)
                    .map(|t| t.strip_ref())
                    .unwrap_or(TypeId::I32);
                if arg_ty.is_float() {
                    let is_f64 = arg_ty == TypeId::F64;
                    let fsrc = (self.eval_expr_cb)(self, args[0]);
                    let bits = self.alloc_reg();
                    self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                        kind: if is_f64 {
                            FloatCvtKind::F64ToBits
                        } else {
                            FloatCvtKind::F32ToBits
                        },
                        dst: bits,
                        src: fsrc,
                    }));
                    let bb = self.alloc_reg();
                    self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                        dst: bb,
                        src: bits,
                        is_64: is_f64,
                    }));
                    let fdst = self.alloc_reg();
                    self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                        kind: if is_f64 {
                            FloatCvtKind::F64FromBits
                        } else {
                            FloatCvtKind::F32FromBits
                        },
                        dst: fdst,
                        src: bb,
                    }));
                    return Some(fdst);
                }
                let is_64 = arg_ty.is_64bit_int();
                let src = if is_64 {
                    self.coerce_reg_for_64(args[0], arg_ty)
                } else {
                    (self.eval_expr_cb)(self, args[0])
                };
                let dst = self.alloc_reg();
                self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                    dst,
                    src,
                    is_64,
                }));
                Some(dst)
            }
            "intrinsic::abort" => {
                self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::Abort));
                Some(0)
            }
            "intrinsic::needs_drop" => {
                let carrier_ty = args.first().and_then(|&arg| {
                    match self.table.pod.expr_node(arg).map(|(v, _)| v) {
                        Some(ExprView::Cast { ty, .. }) => Some(ty),
                        _ => self
                            .infer_expr_agg_info(arg)
                            .map(|(t, _)| t)
                            .or_else(|| self.infer_expr_scalar_ty(arg, 0)),
                    }
                });
                let has_drop = carrier_ty.is_some_and(|ty| self.ty_needs_drop_mir(ty));
                let dst = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst,
                    imm: i32::from(has_drop),
                });
                Some(dst)
            }
            _ => None,
        }
    }

    pub(in crate::mir::lower) fn try_lower_intrinsic_agg(
        &mut self,
        cname: &str,
        args: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        match cname {
            "intrinsic::black_box" if !args.is_empty() => {
                if dest_ty.is_raw_ptr() {
                    let ptr_slot = self.alloc_agg(2);
                    let _ = self.lower_raw_ptr_into_slot(args[0], ptr_slot);
                    let r0 = self.alloc_reg();
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                        dst: r0,
                        ptr_slot,
                    }));
                    let r1 = self.alloc_reg();
                    self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                        dst: r1,
                        src: r0,
                        is_64: true,
                    }));
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: dest_base,
                        addr_reg: r1,
                    }));
                    return Some(0);
                }
                Some((self.eval_agg_cb)(self, args[0], dest_base, dest_ty))
            }
            "intrinsic::abort" => {
                self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::Abort));
                Some(0)
            }
            _ => None,
        }
    }
}

