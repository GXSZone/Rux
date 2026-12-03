//! Aggregate expression MIR lowering methods for [super::super::super::fn_ctx::FnLowerer].

mod inline;

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::{
    fn_uses_agg_sret, is_str_like_ty, resolve_composite_field_layout, resolve_nested_agg_slot,
    resolve_struct_field_layout, subword_array_elem_bytes, ty_byte_width_and_signed,
};
use crate::mir::drop_lower::DropScopeTracker;
use crate::mir::fn_ctx::{strip_ptr_callee_prefix, FnLowerer};
use crate::mir::ir::{MirInst, MirPtrOp, MirVecOp};
use crate::mir::rt::{RtEmitOp, StrSource};
use std::collections::HashMap;

impl<'a> FnLowerer<'a> {
    pub(super) fn append_str_arg_with_arr(&mut self, dest_slot: u16, arg_expr: ExprId) -> bool {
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

    pub(super) fn try_lower_str_builtin_with_arr(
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
            "__rux_str_starts_with"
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
                let res = self.emit_rt(RtEmitOp::StrStartsWith {
                    src: s_src,
                    prefix: p_src,
                });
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

    pub(super) fn lower_agg_into_slots(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        if (dest_ty.strip_ref().is_float() || dest_ty.strip_ref().is_64bit_int())
            && !dest_ty.is_explicit_ref()
        {
            let vr = (self.eval_expr_cb)(self, expr_id);
            self.emit_scalar_stack_store(dest_base, 0, false, vr, dest_ty);
            return vr;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        let is_mut_branch = matches!(
            view,
            ExprView::If { .. }
                | ExprView::Match { .. }
                | ExprView::Block { .. }
                | ExprView::UnsafeBlock { .. }
                | ExprView::Try(_)
                | ExprView::Call { .. }
        );
        if dest_ty.borrow_kind() == Some(BorrowKind::Mutable) && !is_mut_branch {
            self.emit_store_mut_ptr(expr_id, dest_base);
            return 0;
        }
        if dest_ty.borrow_kind() != Some(BorrowKind::Mutable)
            && !matches!(
                view,
                ExprView::StructInit { .. }
                    | ExprView::UnionInit { .. }
                    | ExprView::ArrayLit { .. }
                    | ExprView::EnumInit { .. }
                    | ExprView::Block { .. }
                    | ExprView::UnsafeBlock { .. }
                    | ExprView::RawAddrOf { .. }
                    | ExprView::Cast { .. }
                    | ExprView::Transmute { .. }
                    | ExprView::If { .. }
                    | ExprView::Match { .. }
                    | ExprView::Try(_)
            )
            && self.expr_yields_mut_ptr(expr_id, 0).is_none()
        {
            if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(expr_id) {
                let copy_ty = if dest_ty != TypeId::UNKNOWN && self.is_agg_ty(dest_ty) {
                    dest_ty
                } else {
                    bare_ty
                };
                let slots = self.agg_type_slots(copy_ty);
                if self.own_agg_dest
                    && !dest_ty.is_explicit_ref()
                    && !bare_ty.is_explicit_ref()
                    && (is_str_like_ty(bare_ty) || self.is_type_copy_mir(bare_ty))
                {
                    let tmp = self.alloc_agg(slots);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: tmp,
                        ptr_slot,
                        slot_count: slots,
                    }));
                    if is_str_like_ty(bare_ty) && is_str_like_ty(dest_ty) {
                        return self.clone_borrowed_str_slot(
                            tmp,
                            dest_base,
                            matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                        );
                    }
                    self.copy_agg_with_str_clone(tmp, dest_base, copy_ty, 0);
                    return 0;
                }
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: dest_base,
                    ptr_slot,
                    slot_count: slots,
                }));
                return 0;
            }
        }
        match view {
            ExprView::RawAddrOf { .. } => {
                let _ = self.lower_raw_ptr_into_slot(expr_id, dest_base);
                0
            }
            ExprView::Cast { ty, .. } if ty.is_raw_ptr() => {
                let _ = self.lower_raw_ptr_into_slot(expr_id, dest_base);
                0
            }
            ExprView::Transmute { expr, target_ty } => {
                self.lower_transmute_agg(expr, dest_base, target_ty)
            }
            ExprView::UnionInit {
                union_name,
                field,
                value,
            } => {
                let uinfo = self.find_union_by_name(union_name);
                let total_slots = uinfo
                    .map(|(uidx, _)| self.agg_type_slots(TypeId::union_type(uidx as u32)))
                    .unwrap_or(2)
                    .max(1);
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                for s in 0..total_slots {
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + s,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                }
                let fty = uinfo
                    .and_then(|(_, ud)| {
                        ud.fields
                            .iter()
                            .find(|f| f.name == field || self.table.symbols.resolve(f.name) == self.table.symbols.resolve(field))
                            .map(|f| f.ty)
                    })
                    .unwrap_or(TypeId::I32);
                if fty.is_raw_ptr() {
                    let _ = self.lower_raw_ptr_into_slot(value, dest_base);
                    0
                } else if self.is_agg_ty(fty) {
                    self.lower_owned_agg_into_slots(value, dest_base, fty)
                } else {
                    let vr = (self.eval_expr_cb)(self, value);
                    self.emit_stack_store_bytes_exact(dest_base, 0, vr, fty, true);
                    vr
                }
            }
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let sdef_entry = self.find_struct_by_name(struct_name);
                let sidx_opt = sdef_entry.as_ref().map(|&(idx, _)| idx);
                let sdef_opt = sdef_entry.map(|(_, d)| d);
                let dest_sdef_entry = match dest_ty.classify() {
                    TypeKind::Struct(dsidx) => self.table.structs.get(dsidx).map(|d| (dsidx, d)),
                    _ => None,
                };
                let use_dest_layout = dest_sdef_entry
                    .as_ref()
                    .zip(sdef_opt.as_ref())
                    .is_some_and(|((_, dd), sd)| dd.fields.len() == sd.fields.len());
                let eff_sty = if use_dest_layout {
                    dest_ty
                } else if let Some(si) = sidx_opt {
                    TypeId::struct_type(si as u32)
                } else {
                    dest_ty
                };
                let sty_packed = match eff_sty.classify() {
                    TypeKind::Struct(si) => self.table.cold.struct_repr(si).packed.is_some(),
                    _ => false,
                };
                let has_subword_or_packed = sty_packed
                    || sdef_opt.is_some_and(|sd| {
                        sd.fields.iter().any(|f| {
                            ty_byte_width_and_signed(f.ty).is_some_and(|(w, _)| w < 4)
                                || !f.offset_bytes.is_multiple_of(4)
                        })
                    });
                if has_subword_or_packed {
                    let total_slots = self.agg_type_slots(eff_sty).max(1);
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    for s in 0..total_slots {
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + s,
                            index_reg: 0,
                            has_index: false,
                            src: zr,
                        });
                    }
                }
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                let mut last_r = 0u16;
                for (fi, eid) in items.into_iter().enumerate() {
                    let (field_name_opt, fallback_slot, fallback_ty, field_sidx_opt) = if use_dest_layout {
                        let (dsidx, dsdef) = dest_sdef_entry.unwrap();
                        let f = &dsdef.fields[fi];
                        (Some(f.name), f.slot_index as u16, f.ty, Some(dsidx))
                    } else {
                        let (fnm, off, fty) = sdef_opt
                            .as_ref()
                            .and_then(|sdef| sdef.fields.get(fi))
                            .map(|f| (Some(f.name), f.slot_index as u16, f.ty))
                            .unwrap_or((None, fi as u16, TypeId::I32));
                        (fnm, off, fty, sidx_opt)
                    };
                    let layout = field_name_opt
                        .map(|fnm| {
                            resolve_composite_field_layout(
                                self.table,
                                self.all_modules,
                                eff_sty,
                                fnm,
                            )
                        })
                        .unwrap_or(crate::mir::agg_help::CompositeFieldLayout {
                            slot_index: fallback_slot,
                            offset_bytes: (fallback_slot as u32) * 4,
                            ty: fallback_ty,
                            is_packed_or_union: sty_packed,
                        });
                    let off = layout.slot_index;
                    let fty = layout.ty;
                    let is_mut_field = fty.borrow_kind() == Some(BorrowKind::Mutable)
                        || field_sidx_opt.is_some_and(|sidx| {
                            self.table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable)
                        });
                    if is_mut_field {
                        self.emit_store_mut_ptr(eid, dest_base + off);
                        last_r = 0;
                    } else if fty.is_raw_ptr() {
                        if layout.offset_bytes.is_multiple_of(4) {
                            let _ = self.lower_raw_ptr_into_slot(eid, dest_base + off);
                        } else {
                            let tmp_p = self.alloc_agg(2);
                            let _ = self.lower_raw_ptr_into_slot(eid, tmp_p);
                            let addr_r = self.alloc_reg();
                            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                                dst: addr_r,
                                ptr_slot: tmp_p,
                            }));
                            self.emit_stack_store_bytes_exact(
                                dest_base,
                                layout.offset_bytes,
                                addr_r,
                                fty,
                                true,
                            );
                        }
                        last_r = 0;
                    } else if self.is_agg_ty(fty) {
                        if layout.offset_bytes.is_multiple_of(4) {
                            if fty.is_explicit_ref()
                                || (!self.is_type_copy_mir(fty) && self.infer_expr_is_borrowed_agg(eid))
                            {
                                last_r = self.lower_temp_agg_with_ownership(eid, dest_base + off, fty, false);
                            } else {
                                last_r = self.lower_owned_agg_into_slots(eid, dest_base + off, fty);
                            }
                        } else {
                            let fslots = self.agg_type_slots(fty).max(1);
                            let tmp = self.alloc_agg(fslots);
                            last_r = self.lower_owned_agg_into_slots(eid, tmp, fty);
                            let bp = self.alloc_agg(2);
                            self.emit_addr_of_slot(bp, dest_base);
                            let op = self.offset_ptr_slot_by_bytes(bp, layout.offset_bytes);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                                ptr_slot: op,
                                src_slot: tmp,
                                slot_count: fslots,
                            }));
                        }
                    } else {
                        let vr = (self.eval_expr_cb)(self, eid);
                        self.emit_stack_store_bytes_exact(
                            dest_base,
                            layout.offset_bytes,
                            vr,
                            fty,
                            layout.is_packed_or_union,
                        );
                        last_r = vr;
                    }
                }
                last_r
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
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
                    if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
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
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let tr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: tr,
                    imm: discr,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base,
                    index_reg: 0,
                    has_index: false,
                    src: tr,
                });
                let v_payload_types: Option<Vec<TypeId>> = {
                    let src_is_ph = matches!(
                        self.table.symbols.resolve(enum_name),
                        "Option" | "Result"
                    );
                    let dest_pts = if src_is_ph {
                        if let TypeKind::Enum(deidx) = dest_ty.classify() {
                            self.table.enums.get(deidx).and_then(|edef| {
                                edef.variants
                                    .iter()
                                    .find(|v| v.name == variant || v.discriminant == discr)
                                    .map(|v| v.payload_types.clone())
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    dest_pts.or_else(|| {
                        self.find_enum_by_name(enum_name).and_then(|(_, edef)| {
                            edef.variants
                                .iter()
                                .find(|v| v.name == variant || v.discriminant == discr)
                                .map(|v| v.payload_types.clone())
                        })
                    })
                };
                let items = self
                    .table
                    .pod
                    .expr_list(list_start, payload_len as u16)
                    .to_vec();
                if items.is_empty() {
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + 1,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                } else {
                    let mut slot_off = 1u16;
                    for (pi, eid) in items.into_iter().enumerate() {
                        let raw_decl_pty = v_payload_types
                            .as_ref()
                            .and_then(|pts| pts.get(pi).copied());
                        if raw_decl_pty.is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
                        {
                            self.emit_store_mut_ptr(eid, dest_base + slot_off);
                            slot_off = slot_off.saturating_add(2);
                            continue;
                        }
                        let decl_pty = raw_decl_pty
                            .filter(|&t| self.is_agg_ty(t))
                            .map(|t| (t, self.agg_type_slots(t)));
                        if let Some((pty, pslots)) = decl_pty.or_else(|| self.infer_expr_agg_info(eid)) {
                            if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                                self.emit_store_mut_ptr(eid, dest_base + slot_off);
                                slot_off = slot_off.saturating_add(2);
                            } else {
                                let own_payload = !pty.is_explicit_ref();
                                let _ = self.lower_temp_agg_with_ownership(
                                    eid,
                                    dest_base + slot_off,
                                    pty,
                                    own_payload,
                                );
                                slot_off = slot_off.saturating_add(pslots);
                            }
                        } else if self.expr_yields_mut_ptr(eid, 0).is_some() {
                            self.emit_store_mut_ptr(eid, dest_base + slot_off);
                            slot_off = slot_off.saturating_add(2);
                        } else {
                            let val_ty = raw_decl_pty
                                .or_else(|| self.infer_expr_scalar_ty(eid, 0))
                                .unwrap_or(TypeId::I32);
                            let pr = (self.eval_expr_cb)(self, eid);
                            self.emit_scalar_stack_store(dest_base + slot_off, 0, false, pr, val_ty);
                            slot_off = slot_off.saturating_add(self.scalar_slot_count(val_ty));
                        }
                    }
                }
                tr
            }
            ExprView::Var(sym) => {
                if let Some(&(src_base, sty)) = self.agg_vars.get(&sym) {
                    if dest_ty.is_explicit_ref() || sty.is_explicit_ref() {
                        let slots = self.agg_type_slots(sty).max(self.agg_type_slots(dest_ty));
                        return self.copy_agg_slots(src_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest
                        && (self.dyn_slice_vars.contains(&sym) || self.ref_agg_vars.contains(&sym))
                        && is_str_like_ty(sty)
                    {
                        return self.clone_borrowed_str_slot(src_base, dest_base, allow_alias);
                    }
                    let (slots, copy_ty, placeholder_pty, is_copy) =
                        self.resolve_var_effective_agg(sym, sty, dest_ty);
                    if self.own_agg_dest && is_copy {
                        if src_base != dest_base {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                slots
                            };
                            if dest_slots > slots {
                                let zr = self.alloc_reg();
                                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                                for off in slots..dest_slots {
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: dest_base + off,
                                        index_reg: 0,
                                        has_index: false,
                                        src: zr,
                                    });
                                }
                            }
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                        }
                        return 0;
                    }
                    let r = self.copy_agg_slots(src_base, dest_base, slots);
                    if src_base != dest_base && !is_copy {
                        self.mark_sym_moved_and_zero(sym, src_base, sty);
                    }
                    r
                } else if is_str_like_ty(dest_ty) && self.slice_vars.contains(&sym) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    self.lower_string_push_str(dest_base, expr_id);
                    0
                } else {
                    0
                }
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)
                if matches!(dest_ty, TypeId::STR | TypeId::BYTES) =>
            {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: dest_base,
                    str_idx: sidx,
                }));
                0
            }
            ExprView::StrLit(_) | ExprView::ByteStrLit(_) if dest_ty == TypeId::STRING => {
                self.insts
                    .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                self.lower_string_push_str(dest_base, expr_id);
                0
            }
            ExprView::SubSlice { base, start, end } => {
                let (src, tmp) = if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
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
            ExprView::UnsafeBlock(inner) => self.lower_agg_into_slots(inner, dest_base, dest_ty),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let saved_shadowed_regs_len = self.shadowed_regs.len();
                let mut shadowed_syms = HashMap::new();
                self.drop_tracker.push_frame();
                self.stmt_temp_drop_frames.push(Vec::new());
                let prev_own = self.own_agg_dest;
                self.own_agg_dest = false;
                let mut last = (self.eval_stmts_tracked_cb)(
                    self,
                    stmt_start as usize,
                    stmt_len as usize,
                    Some(&mut shadowed_syms),
                );
                self.own_agg_dest = prev_own;
                let moved_tail_sym = if tail != ExprId::NONE {
                    let tail_sym = match self.table.pod.expr_node(tail).map(|(v, _)| v) {
                        Some(ExprView::Var(s))
                            if !self.ref_agg_vars.contains(&s)
                                && !self.dyn_slice_vars.contains(&s)
                                && !(self.own_agg_dest
                                    && self
                                        .agg_vars
                                        .get(&s)
                                        .is_some_and(|&(_, sty)| self.is_expr_var_copy_mir(s, sty))) =>
                        {
                            Some(s)
                        }
                        _ => None,
                    };
                    last = self.lower_agg_into_slots(tail, dest_base, dest_ty);
                    tail_sym.filter(|s| self.agg_vars.contains_key(s))
                } else {
                    None
                };
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                let entries = self.drop_tracker.pop_frame_entries();
                for entry in entries {
                    if moved_tail_sym != Some(entry.sym) {
                        self.emit_drop_entry(entry);
                    }
                }
                self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
                last
            }
            ExprView::Borrow { .. } | ExprView::BorrowField { .. } => {
                if let Some((src_base, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
                {
                    if dest_ty.is_explicit_ref() || sty.is_explicit_ref() {
                        let slots = self.agg_type_slots(sty).max(self.agg_type_slots(dest_ty));
                        return self.copy_agg_slots(src_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest && is_str_like_ty(sty) && is_str_like_ty(dest_ty) {
                        self.clone_borrowed_str_slot(src_base, dest_base, allow_alias)
                    } else {
                        let placeholder_pty = if self.is_placeholder_enum_ty(sty) {
                            if !self.is_placeholder_enum_ty(dest_ty)
                                && matches!(dest_ty.classify(), TypeKind::Enum(_))
                            {
                                None
                            } else {
                                self.root_var_sym_with_borrow(expr_id)
                                    .and_then(|s| self.enum_payload_tys.get(&s).copied())
                                    .or_else(|| self.infer_init_enum_payload_ty(expr_id))
                            }
                        } else {
                            None
                        };
                        let copy_ty = if self.is_placeholder_enum_ty(sty)
                            && !self.is_placeholder_enum_ty(dest_ty)
                            && matches!(dest_ty.classify(), TypeKind::Enum(_))
                        {
                            dest_ty
                        } else {
                            sty
                        };
                        let is_copy = placeholder_pty
                            .map(|p| self.is_type_copy_mir(p))
                            .unwrap_or_else(|| self.is_type_copy_mir(copy_ty));
                        if self.own_agg_dest && is_copy {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                0
                            };
                            let payload_slots = placeholder_pty
                                .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
                                .unwrap_or(0);
                            let slots = self
                                .agg_type_slots(copy_ty)
                                .max(dest_slots)
                                .max(payload_slots);
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                            0
                        } else {
                            let slots = self.agg_type_slots(sty);
                            self.copy_agg_slots(src_base, dest_base, slots)
                        }
                    }
                } else if is_str_like_ty(dest_ty) && self.is_slice_handle_expr(expr_id) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    self.lower_string_push_str(dest_base, expr_id);
                    0
                } else {
                    0
                }
            }
            ExprView::Deref(inner) => {
                if let Some((pty, _)) = self.infer_expr_agg_info(inner) {
                    if pty.is_raw_ptr() {
                        let ptr_slot = self.alloc_agg(2);
                        let _ = self.lower_raw_ptr_into_slot(inner, ptr_slot);
                        let elem = pty
                            .strip_one_raw_ptr()
                            .map(|(t, _)| t)
                            .unwrap_or(dest_ty);
                        let slots = self
                            .agg_type_slots(elem)
                            .max(self.agg_type_slots(dest_ty))
                            .max(1);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: dest_base,
                            ptr_slot,
                            slot_count: slots,
                        }));
                        return 0;
                    }
                }
                if let Some((src_base, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, inner)
                {
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest && is_str_like_ty(sty) && is_str_like_ty(dest_ty) {
                        self.clone_borrowed_str_slot(src_base, dest_base, allow_alias)
                    } else {
                        let placeholder_pty = if self.is_placeholder_enum_ty(sty) {
                            if !self.is_placeholder_enum_ty(dest_ty)
                                && matches!(dest_ty.classify(), TypeKind::Enum(_))
                            {
                                None
                            } else {
                                self.root_var_sym_with_borrow(inner)
                                    .and_then(|s| self.enum_payload_tys.get(&s).copied())
                                    .or_else(|| self.infer_init_enum_payload_ty(inner))
                            }
                        } else {
                            None
                        };
                        let copy_ty = if self.is_placeholder_enum_ty(sty)
                            && !self.is_placeholder_enum_ty(dest_ty)
                            && matches!(dest_ty.classify(), TypeKind::Enum(_))
                        {
                            dest_ty
                        } else {
                            sty
                        };
                        let is_copy = placeholder_pty
                            .map(|p| self.is_type_copy_mir(p))
                            .unwrap_or_else(|| self.is_type_copy_mir(copy_ty));
                        if self.own_agg_dest && is_copy {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                0
                            };
                            let payload_slots = placeholder_pty
                                .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
                                .unwrap_or(0);
                            let slots = self
                                .agg_type_slots(copy_ty)
                                .max(dest_slots)
                                .max(payload_slots);
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                            0
                        } else {
                            let slots = self.agg_type_slots(sty);
                            self.copy_agg_slots(src_base, dest_base, slots)
                        }
                    }
                } else {
                    self.lower_agg_into_slots(inner, dest_base, dest_ty)
                }
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((ptr_slot, sty)) = self.resolve_raw_deref_base_ptr(base) {
                    let layout =
                        resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                    let eff_p = self.offset_ptr_slot_by_bytes(ptr_slot, layout.offset_bytes);
                    let slots = self.agg_type_slots(layout.ty).max(1);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: dest_base,
                        ptr_slot: eff_p,
                        slot_count: slots,
                    }));
                    return 0;
                }
                if let Some((bslot, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
                {
                    let layout =
                        resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                    let fslot = layout.slot_index;
                    let fty = layout.ty;
                    if fty.is_raw_ptr() && !layout.offset_bytes.is_multiple_of(4) {
                        let addr_r = self.emit_stack_load_bytes_exact(
                            bslot,
                            layout.offset_bytes,
                            fty,
                            true,
                        );
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                            dst_ptr_slot: dest_base,
                            addr_reg: addr_r,
                        }));
                        return 0;
                    }
                    if !layout.offset_bytes.is_multiple_of(4) {
                        let bp = self.alloc_agg(2);
                        self.emit_addr_of_slot(bp, bslot);
                        let op = self.offset_ptr_slot_by_bytes(bp, layout.offset_bytes);
                        let slots = self.agg_type_slots(fty).max(1);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: dest_base,
                            ptr_slot: op,
                            slot_count: slots,
                        }));
                        return 0;
                    }
                    let src_field_base = bslot + fslot;
                    if dest_ty.is_explicit_ref() || fty.is_explicit_ref() {
                        let slots = self.agg_type_slots(fty);
                        return self.copy_agg_slots(src_field_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.infer_expr_is_borrowed_agg(expr_id)
                        || self.infer_expr_is_borrowed_agg(base)
                    {
                        if self.own_agg_dest && is_str_like_ty(fty) && is_str_like_ty(dest_ty) {
                            return self.clone_borrowed_str_slot(
                                src_field_base,
                                dest_base,
                                allow_alias,
                            );
                        }
                        if self.own_agg_dest && self.is_type_copy_mir(fty) {
                            self.copy_agg_with_str_clone(src_field_base, dest_base, fty, 0);
                            return 0;
                        }
                        let slots = self.agg_type_slots(fty);
                        return self.copy_agg_slots(src_field_base, dest_base, slots);
                    }
                    if self.own_agg_dest && is_str_like_ty(fty) && fty != TypeId::STRING {
                        return self.clone_borrowed_str_slot(
                            src_field_base,
                            dest_base,
                            allow_alias,
                        );
                    }
                    if self.own_agg_dest && self.is_type_copy_mir(fty) {
                        self.copy_agg_with_str_clone(src_field_base, dest_base, fty, 0);
                        return 0;
                    }
                    let slots = self.agg_type_slots(fty);
                    let r = self.copy_agg_slots(src_field_base, dest_base, slots);
                    if src_field_base != dest_base && !self.is_type_copy_mir(fty) {
                        if let Some(root_sym) = self.root_var_sym(base) {
                            self.mark_field_moved_and_zero(root_sym, src_field_base, fty);
                        }
                    }
                    return r;
                }
                if let Some((sty, bslots)) = self.infer_expr_agg_info(base) {
                    let tmp_base = self.alloc_agg(bslots);
                    let prev_own = self.own_agg_dest;
                    let base_owns = self.expr_owns_temp_agg(base);
                    if !base_owns {
                        self.own_agg_dest = false;
                    }
                    let _ = self.lower_agg_into_slots(base, tmp_base, sty);
                    self.own_agg_dest = prev_own;
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, sty, field);
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    let need_clone_for_drop_owner = base_owns
                        && match sty.classify() {
                            TypeKind::Struct(sidx) => self.struct_has_direct_drop(sidx),
                            _ => false,
                        }
                        && self.is_type_copy_mir(fty);
                    let r = if dest_ty.is_explicit_ref() || fty.is_explicit_ref() {
                        let slots = self.agg_type_slots(fty);
                        self.copy_agg_slots(tmp_base + fslot, dest_base, slots)
                    } else if (!base_owns || need_clone_for_drop_owner)
                        && prev_own
                        && is_str_like_ty(fty)
                        && is_str_like_ty(dest_ty)
                    {
                        self.clone_borrowed_str_slot(tmp_base + fslot, dest_base, allow_alias)
                    } else if (!base_owns || need_clone_for_drop_owner)
                        && prev_own
                        && self.is_type_copy_mir(fty)
                    {
                        self.copy_agg_with_str_clone(tmp_base + fslot, dest_base, fty, 0);
                        0
                    } else {
                        let slots = self.agg_type_slots(fty);
                        self.copy_agg_slots(tmp_base + fslot, dest_base, slots)
                    };
                    if base_owns {
                        if need_clone_for_drop_owner {
                            if let Some(res) = self.drop_resource_for_ty(tmp_base, sty) {
                                self.emit_drop_resource(res, 0);
                            }
                        } else if let TypeKind::Struct(sidx) = sty.classify() {
                            if !self.struct_has_direct_drop(sidx) {
                                let fields: Vec<(u16, TypeId)> = self
                                    .table
                                    .structs
                                    .get(sidx)
                                    .map(|s| {
                                        s.fields
                                            .iter()
                                            .rev()
                                            .map(|f| (f.slot_index as u16, f.ty))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                for (foff, other_ty) in fields {
                                    if foff != fslot {
                                        if let Some(fres) =
                                            self.drop_resource_for_ty(tmp_base + foff, other_ty)
                                        {
                                            self.emit_drop_resource(fres, 0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return r;
                }
                0
            }
            ExprView::ArrayIndex { base, index } => {
                let ir = (self.eval_expr_cb)(self, index);
                if let Some(&(bslot, ty)) = self.agg_vars.get(&base) {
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
                }
                0
            }
            ExprView::SliceIndex { base, index } => {
                let ir = (self.eval_expr_cb)(self, index);
                let vec_src = self.eval_temp_agg_borrowed_slot_arr(base);
                if let Some((bslot, ty)) = vec_src {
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
                }
                0
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match_impl(scrutinee, arm_start, arm_count, Some((dest_base, dest_ty))),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let cname = self.table.symbols.resolve(callee);
                if let Some(ares) = self.try_lower_atomic_agg_call(cname, &exprs, dest_base) {
                    return ares;
                }
                if let Some(ires) = self.try_lower_intrinsic_agg(cname, &exprs, dest_base, dest_ty) {
                    return ires;
                }
                if let Some(pm) = strip_ptr_callee_prefix(cname) {
                    match pm {
                        "null" | "null_mut" | "add" | "sub" | "offset" | "byte_add"
                        | "byte_sub" | "cast" => {
                            let _ = self.lower_raw_ptr_into_slot(expr_id, dest_base);
                            return 0;
                        }
                        "read" if !exprs.is_empty() => {
                            let ptr_slot = self.alloc_agg(2);
                            let pty = self.lower_raw_ptr_into_slot(exprs[0], ptr_slot);
                            let elem = pty
                                .and_then(|t| t.strip_one_raw_ptr())
                                .map(|(t, _)| t)
                                .unwrap_or(dest_ty);
                            let slots = self
                                .agg_type_slots(elem)
                                .max(self.agg_type_slots(dest_ty))
                                .max(1);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: dest_base,
                                ptr_slot,
                                slot_count: slots,
                            }));
                            return 0;
                        }
                        _ => {}
                    }
                }
                if cname == "__elem_borrow" {
                    if let Some(&last_arg) = exprs.last() {
                        self.elem_borrow_depth = self.elem_borrow_depth.saturating_add(1);
                        let r = self.lower_agg_into_slots(last_arg, dest_base, dest_ty);
                        self.elem_borrow_depth = self.elem_borrow_depth.saturating_sub(1);
                        return r;
                    }
                    return 0;
                }
                if matches!(cname, "Vec::new" | "String::new") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname.starts_with("HashMap::") {
                    if cname == "HashMap::index"
                        && self.own_agg_dest
                        && !dest_ty.is_explicit_ref()
                        && is_str_like_ty(dest_ty)
                    {
                        let tmp_val = self.alloc_agg(4);
                        if self.lower_hashmap_call(cname, &exprs, Some(tmp_val)).is_some() {
                            return self.clone_borrowed_str_slot(
                                tmp_val,
                                dest_base,
                                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                            );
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
                            return 0;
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
                                    return 0;
                                }
                            }
                        }
                    }
                    if self.lower_hashmap_call(cname, &exprs, Some(dest_base)).is_some() {
                        return 0;
                    }
                }
                if matches!(cname, "String::from" | "to_string") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    if let Some(&arg0) = exprs.first() {
                        if !self.append_str_arg_with_arr(dest_base, arg0) {
                            self.lower_string_push_str(dest_base, arg0);
                        }
                    }
                    return 0;
                }
                if matches!(cname, "String::as_str" | "String::as_bytes") {
                    if let Some(&arg0) = exprs.first() {
                        if self.own_agg_dest {
                            if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg0) {
                                if is_str_like_ty(sty) {
                                    return self.clone_borrowed_str_slot(
                                        src_slot,
                                        dest_base,
                                        matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                                    );
                                }
                            }
                        } else if let Some((src_slot, sty)) =
                            self.eval_temp_agg_borrowed_slot_arr(arg0)
                        {
                            if is_str_like_ty(sty) {
                                return self.copy_agg_slots(src_slot, dest_base, 4);
                            }
                        }
                    }
                    return 0;
                }
                if cname == "Vec::with_capacity" {
                    for &arg in &exprs {
                        let _ = (self.eval_expr_cb)(self, arg);
                    }
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname == "Vec::pop" {
                    let (vslot, elem_ty) = exprs
                        .first()
                        .map(|&e| self.resolve_vec_slot_and_elem(e))
                        .unwrap_or((0, TypeId::I32));
                    let stride = self.vec_elem_stride(elem_ty);
                    self.lower_dyn_pop(vslot, dest_base, stride);
                    return 0;
                }
                if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val")
                    && self.own_agg_dest
                    && !dest_ty.is_explicit_ref()
                {
                    if is_str_like_ty(dest_ty) {
                        let tmp = self.alloc_agg(4);
                        if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                            return self.clone_borrowed_str_slot(
                                tmp,
                                dest_base,
                                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                            );
                        }
                    } else if self.is_type_copy_mir(dest_ty)
                        && self.agg_contains_str_like(dest_ty, 0)
                    {
                        let slots = self.agg_type_slots(dest_ty);
                        let tmp = self.alloc_agg(slots);
                        if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                            self.copy_agg_with_str_clone(tmp, dest_base, dest_ty, 0);
                            return 0;
                        }
                    }
                }
                if let Some(r) = self.try_lower_str_builtin_with_arr(cname, &exprs, Some(dest_base))
                {
                    return r;
                }
                if let Some(r) = self.try_lower_builtin_call(cname, &exprs, Some(dest_base)) {
                    return r;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, func)) = self.resolve_ast_callee(callee) {
                        return self.lower_inline_fn_call(
                            ctable,
                            cprefix,
                            func,
                            &exprs,
                            Some((dest_base, dest_ty)),
                        );
                    }
                }
                if let Some((ctable, _, func)) = self.resolve_ast_callee(callee) {
                    if fn_uses_agg_sret(ctable, self.all_modules, func).is_some() {
                        return self.lower_noninline_call(
                            cname,
                            callee,
                            &exprs,
                            Some(dest_base),
                        );
                    }
                    if is_str_like_ty(dest_ty) {
                        let sreg = self.lower_noninline_call(cname, callee, &exprs, None);
                        let lreg = self.alloc_reg();
                        self.insts
                            .push(MirInst::SliceLen { dst: lreg, src: sreg });
                        self.insts
                            .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                        self.emit_rt(RtEmitOp::StringAppend {
                            dest_slot: dest_base,
                            is_lit: true,
                            src_id: sreg,
                            len_reg: lreg,
                        });
                        return sreg;
                    }
                }
                0
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let le = self.alloc_label();
                let ld = self.alloc_label();
                self.stmt_temp_drop_frames.push(Vec::new());
                let cr = (self.eval_expr_cb)(self, cond);
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let snap_before = self.drop_tracker.clone();
                let last_r = self.lower_agg_into_slots(then_expr, dest_base, dest_ty);
                let snap_after_then = self.drop_tracker.clone();
                let snap_after_else = if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.drop_tracker = snap_before.clone();
                    self.lower_agg_into_slots(else_expr, dest_base, dest_ty);
                    self.drop_tracker.clone()
                } else {
                    snap_before.clone()
                };
                self.drop_tracker =
                    DropScopeTracker::reconcile_branch(snap_before, snap_after_then, snap_after_else);
                self.insts.push(MirInst::Label(ld));
                last_r
            }
            ExprView::Try(inner) => self.lower_try_expr_impl(inner, Some((dest_base, dest_ty))),
            _ if is_str_like_ty(dest_ty) && self.is_slice_handle_expr(expr_id) => {
                self.insts
                    .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                self.lower_string_push_str(dest_base, expr_id);
                0
            }
            _ => (self.eval_expr_cb)(self, expr_id),
        }
    }

}
