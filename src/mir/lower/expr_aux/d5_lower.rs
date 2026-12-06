//! Wave D5 MIR lowering helpers:
//! - Unit struct / tuple struct / struct enum variant constructor calls
//! - Qualified `const fn` / module callee fallback

use crate::core::cold_meta::ColdReprTarget;
use crate::core::pod_ast::{AstTable, FunctionDef, StructDef};
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId};
use crate::mir::agg_help::{resolve_composite_field_layout_d5, ty_byte_width_and_signed};
use crate::mir::fn_ctx::{is_char_replacement_name, FnLowerer};
use crate::mir::ir::{MirInst, MirPtrOp};

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn resolve_d5_ast_callee(
        &self,
        callee: SymbolId,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        if let Some(found) = self.resolve_ast_callee(callee) {
            return Some(found);
        }
        let raw = self.table.symbols.resolve(callee);
        let trimmed = raw
            .strip_prefix("crate::")
            .or_else(|| raw.strip_prefix("self::"))
            .unwrap_or(raw);
        if trimmed != raw {
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == trimmed)
            {
                return Some((self.table, self.module_prefix, f));
            }
        }
        if let Some(alias) = self.import_aliases.get(raw) {
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == alias)
            {
                return Some((self.table, self.module_prefix, f));
            }
        }
        None
    }


    pub(in crate::mir::lower) fn resolve_unit_enum_variant_sym(
        &self,
        sym: SymbolId,
    ) -> Option<(usize, i32)> {
        let cname = self.table.symbols.resolve(sym);
        let (eidx, discr, pts) = self.resolve_enum_variant_call(cname)?;
        if pts.is_empty() {
            Some((eidx, discr))
        } else {
            None
        }
    }

    pub(in crate::mir::lower) fn lower_struct_fields_positional(
        &mut self,
        sidx: usize,
        sdef: &StructDef,
        items: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let eff_sty = TypeId::struct_type(sidx as u32);
        let sty_packed = self
            .table
            .cold
            .repr(ColdReprTarget::Struct(sidx))
            .packed
            .is_some();
        let has_subword_or_empty = items.is_empty()
            || sty_packed
            || sdef.fields.iter().any(|f| {
                ty_byte_width_and_signed(self.resolve_mir_ty(f.ty))
                    .is_some_and(|(w, _)| w < 4)
                    || !f.offset_bytes.is_multiple_of(4)
            });
        if has_subword_or_empty {
            let total_slots = self
                .agg_type_slots(eff_sty)
                .max(self.agg_type_slots(dest_ty))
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
        }
        let mut last_r = 0u16;
        for (fi, &eid) in items.iter().enumerate() {
            let Some(fdef) = sdef.fields.get(fi) else {
                break;
            };
            let layout = resolve_composite_field_layout_d5(
                self.table,
                self.all_modules,
                eff_sty,
                fdef.name,
            );
            let fty = layout.ty;
            if fty == TypeId::UNIT || fty == TypeId::NEVER {
                let _ = (self.eval_expr_cb)(self, eid);
                continue;
            }
            let is_mut_field = !fty.is_dyn_fat_ptr()
                && (fty.borrow_kind() == Some(BorrowKind::Mutable)
                    || self.table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable));
            if is_mut_field && layout.offset_bytes.is_multiple_of(4) {
                self.emit_store_mut_ptr(eid, dest_base + layout.slot_index);
            } else if fty.is_raw_ptr() && !fty.is_dyn_fat_ptr() {
                if layout.offset_bytes.is_multiple_of(4) {
                    let _ = self.lower_raw_ptr_into_slot(eid, dest_base + layout.slot_index);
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
            } else if !layout.is_packed_or_union
                && layout.offset_bytes.is_multiple_of(4)
                && self.is_agg_ty(fty)
            {
                if fty.is_explicit_ref()
                    || (!self.is_type_copy_mir(fty) && self.infer_expr_is_borrowed_agg(eid))
                {
                    last_r = self.lower_temp_agg_with_ownership(
                        eid,
                        dest_base + layout.slot_index,
                        fty,
                        false,
                    );
                } else {
                    last_r =
                        self.lower_owned_agg_into_slots(eid, dest_base + layout.slot_index, fty);
                }
            } else if self.is_agg_ty(fty) {
                let fslots = self.agg_type_slots(fty).max(1);
                let tmp = self.alloc_agg(fslots);
                let _ = self.lower_owned_agg_into_slots(eid, tmp, fty);
                let tp = self.alloc_agg(2);
                self.emit_addr_of_slot(tp, dest_base);
                let op = self.offset_ptr_slot_by_bytes(tp, layout.offset_bytes);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: op,
                    src_slot: tmp,
                    slot_count: fslots,
                }));
            } else if !layout.is_packed_or_union && layout.offset_bytes.is_multiple_of(4) {
                let r = if fty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, fty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_scalar_stack_store(
                    dest_base + layout.slot_index,
                    0,
                    false,
                    r,
                    fty,
                );
                last_r = r;
            } else {
                let r = if fty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, fty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_stack_store_bytes_exact(
                    dest_base,
                    layout.offset_bytes,
                    r,
                    fty,
                    layout.is_packed_or_union,
                );
                last_r = r;
            }
        }
        last_r
    }

    pub(in crate::mir::lower) fn lower_enum_variant_positional(
        &mut self,
        discr: i32,
        payload_tys: &[TypeId],
        items: &[ExprId],
        dest_base: u16,
    ) -> u16 {
        let tr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: tr, imm: discr });
        self.insts.push(MirInst::StackStore {
            base_slot: dest_base,
            index_reg: 0,
            has_index: false,
            src: tr,
        });
        if items.is_empty() {
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: dest_base + 1,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
            return 0;
        }
        let mut slot_off = 1u16;
        for (pi, &eid) in items.iter().enumerate() {
            let raw_pty = payload_tys.get(pi).copied().map(|t| self.resolve_mir_ty(t));
            if raw_pty.is_some_and(|t| {
                t.borrow_kind() == Some(BorrowKind::Mutable) && !t.is_dyn_fat_ptr()
            }) {
                self.emit_store_mut_ptr(eid, dest_base + slot_off);
                slot_off = slot_off.saturating_add(2);
                continue;
            }
            let decl_agg = raw_pty
                .filter(|&t| self.is_agg_ty(t))
                .map(|t| (t, self.agg_type_slots(t)));
            if let Some((pty, pslots)) = decl_agg.or_else(|| self.infer_d5_or_base_agg_info(eid))
            {
                let own_p = !pty.is_explicit_ref();
                let _ = self.lower_temp_agg_with_ownership(eid, dest_base + slot_off, pty, own_p);
                slot_off = slot_off.saturating_add(pslots.max(1));
            } else {
                let val_ty = raw_pty
                    .or_else(|| self.infer_expr_scalar_ty(eid, 0))
                    .unwrap_or(TypeId::I32);
                let pr = if val_ty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, val_ty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_scalar_stack_store(dest_base + slot_off, 0, false, pr, val_ty);
                slot_off = slot_off.saturating_add(self.scalar_slot_count(val_ty).max(1));
            }
        }
        0
    }

    pub(in crate::mir::lower) fn try_lower_d5_agg_call(
        &mut self,
        callee: SymbolId,
        cname: &str,
        exprs: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if self.resolve_ast_callee(callee).is_some() {
            return None;
        }
        if let Some((sidx, sdef)) = self.find_struct_by_name(callee) {
            return Some(self.lower_struct_fields_positional(
                sidx,
                &sdef,
                exprs,
                dest_base,
                dest_ty,
            ));
        }
        if let Some((_, discr, pts)) = self.resolve_enum_variant_call(cname) {
            return Some(self.lower_enum_variant_positional(discr, &pts, exprs, dest_base));
        }
        None
    }

    pub(in crate::mir::lower) fn try_lower_d5_scalar_call(
        &mut self,
        callee: SymbolId,
        cname: &str,
        exprs: &[ExprId],
    ) -> Option<u16> {
        if self.resolve_ast_callee(callee).is_some() {
            return None;
        }
        if let Some((sidx, sdef)) = self.find_struct_by_name(callee) {
            let sty = TypeId::struct_type(sidx as u32);
            let slots = self.agg_type_slots(sty).max(1);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_struct_fields_positional(sidx, &sdef, exprs, tmp, sty);
            return Some(0);
        }
        if let Some((eidx, discr, pts)) = self.resolve_enum_variant_call(cname) {
            if pts.is_empty() && exprs.is_empty() {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
                return Some(d);
            }
            let ety = TypeId::enum_type(eidx as u32);
            let slots = self.agg_type_slots(ety).max(2);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_enum_variant_positional(discr, &pts, exprs, tmp);
            let d = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
            return Some(d);
        }
        None
    }

    pub(in crate::mir::lower) fn try_lower_d5_scalar_var(&mut self, sym: SymbolId) -> Option<u16> {
        let sname = self.table.symbols.resolve(sym);
        if is_char_replacement_name(sname) {
            let d = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: d,
                imm: 0xFFFD,
            });
            return Some(d);
        }
        if let Some(r) = self.try_lower_local_static_scalar_read(sym) {
            return Some(r);
        }
        if !self.is_sym_locally_bound(sym) {
            if let Some((_, discr)) = self.resolve_unit_enum_variant_sym(sym) {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
                return Some(d);
            }
            if let Some((_, sdef)) = self.find_struct_by_name(sym) {
                if sdef.fields.is_empty() {
                    return Some(0);
                }
            }
        }
        None
    }

    pub(in crate::mir::lower) fn try_lower_d5_agg_var(
        &mut self,
        sym: SymbolId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if let Some(r) = self.try_lower_local_static_agg_read(sym, dest_base, dest_ty) {
            return Some(r);
        }
        if !self.is_sym_locally_bound(sym) {
            if let Some((sidx, sdef)) = self.find_struct_by_name(sym) {
                if sdef.fields.is_empty() {
                    let sty = TypeId::struct_type(sidx as u32);
                    let slots = self
                        .agg_type_slots(sty)
                        .max(self.agg_type_slots(dest_ty))
                        .max(1);
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    for s in 0..slots {
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + s,
                            index_reg: 0,
                            has_index: false,
                            src: zr,
                        });
                    }
                    return Some(0);
                }
            }
        }
        None
    }
}
