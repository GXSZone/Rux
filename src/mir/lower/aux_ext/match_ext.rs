//! Extended MIR pattern-matching, N-element tuple destructuring, `let-else`,
//! match arm guards, or-patterns, and range patterns.

use crate::core::cold_meta::{LetElseMeta, MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{ExprView, MatchArm};
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    is_option_enum_name, is_result_enum_name, is_str_like_ty, resolve_composite_field_layout_d5,
    resolve_nested_agg_slot, resolve_tuple_layout, strip_mut_ref_target,
    subword_array_elem_bytes,
};
use crate::mir::drop_lower::{emit_set_drop_flag, DropScopeTracker};
use crate::mir::fn_ctx::{FnLowerer, PtrOrigin, SavedSymBinding};
use crate::mir::ir::{MirFloatOp, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp};
use crate::mir::rt::{RtEmitOp, StrSource};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(in crate::mir::lower) struct ScrutineeContext {
    pub(in crate::mir::lower) scrutinee: ExprId,
    pub(in crate::mir::lower) tag_reg: u16,
    pub(in crate::mir::lower) payload_base: Option<u16>,
    pub(in crate::mir::lower) scrut_sym_opt: Option<SymbolId>,
    pub(in crate::mir::lower) scrut_agg_ty: Option<TypeId>,
    pub(in crate::mir::lower) scrut_is_temp_owned: bool,
    pub(in crate::mir::lower) dest_agg: Option<(u16, TypeId)>,
    pub(in crate::mir::lower) float_res: Option<(u16, bool)>,
    pub(in crate::mir::lower) result_reg: u16,
}

#[derive(Clone, Copy)]
enum PatVal {
    ScalarReg { reg: u16, ty: TypeId },
    AggSlot { base_slot: u16, offset_bytes: u32, ty: TypeId, is_borrowed: bool },
    IndirectPtr { ptr_slot: u16, ty: TypeId, is_borrowed: bool },
}

#[derive(Clone, Copy)]
struct PatBinding {
    sym: SymbolId,
    val: PatVal,
    is_ref: bool,
}

#[derive(Clone, Copy)]
enum OrUnifiedTarget {
    Scalar { reg: u16, ty: TypeId, is_ref: bool },
    Indirect { ptr_slot: u16, ty: TypeId, is_ref: bool, is_borrowed: bool },
}

impl<'a> FnLowerer<'a> {
    fn pat_is_irrefutable(pat: &MatchPatKind) -> bool {
        match pat {
            MatchPatKind::Wildcard | MatchPatKind::Binding(_) => true,
            MatchPatKind::Tuple(subs) => subs.iter().all(Self::pat_is_irrefutable),
            MatchPatKind::Or(alts) => alts.iter().any(Self::pat_is_irrefutable),
            _ => false,
        }
    }

    fn pat_has_bindings(pat: &MatchPatKind) -> bool {
        match pat {
            MatchPatKind::Binding(sym) => *sym != SymbolId::NONE,
            MatchPatKind::Or(alts) => alts.iter().any(Self::pat_has_bindings),
            MatchPatKind::Tuple(subs) | MatchPatKind::Variant { subpats: subs, .. } => {
                subs.iter().any(Self::pat_has_bindings)
            }
            _ => false,
        }
    }

    fn resolve_pat_enum_variant(
        &self,
        ty: TypeId,
        enum_name: SymbolId,
        variant_name: SymbolId,
    ) -> Option<(i32, Vec<TypeId>, bool)> {
        let bare = ty.strip_ref();
        let target_vname = self.table.symbols.resolve(variant_name);
        if let TypeKind::Enum(eidx) = bare.classify() {
            if let Some(edef) = self.table.enums.get(eidx) {
                let ename = self.table.symbols.resolve(edef.name);
                let is_ph = is_option_enum_name(ename) || is_result_enum_name(ename);
                if let Some(vdef) = edef
                    .variants
                    .iter()
                    .find(|v| v.name == variant_name || self.table.symbols.resolve(v.name) == target_vname)
                {
                    let pts = vdef.payload_types.iter().map(|&t| self.resolve_mir_ty(t)).collect();
                    return Some((vdef.discriminant, pts, is_ph));
                }
            }
        }
        let target_ename = (enum_name != SymbolId::NONE).then(|| self.table.symbols.resolve(enum_name));
        for mt in std::iter::once(self.table).chain(self.all_modules.iter().map(|(_, t)| t)) {
            for edef in &mt.enums {
                let ename = mt.symbols.resolve(edef.name);
                if target_ename.is_some_and(|te| ename != te && !ename.ends_with(&format!("::{te}"))) {
                    continue;
                }
                if let Some(vdef) = edef.variants.iter().find(|v| mt.symbols.resolve(v.name) == target_vname) {
                    let is_ph = is_option_enum_name(ename) || is_result_enum_name(ename);
                    let pts = vdef.payload_types.iter().map(|&t| self.resolve_mir_ty(t)).collect();
                    return Some((vdef.discriminant, pts, is_ph));
                }
            }
        }
        match target_vname {
            "Some" | "Ok" => Some((1, Vec::new(), true)),
            "None" | "Err" => Some((0, Vec::new(), true)),
            _ => None,
        }
    }

    fn pat_val_scalar_reg(&mut self, val: PatVal) -> (u16, TypeId) {
        match val {
            PatVal::ScalarReg { reg, ty } => (reg, self.resolve_mir_ty(ty)),
            PatVal::AggSlot { base_slot, offset_bytes, ty, .. } => {
                let ty = self.resolve_mir_ty(ty);
                (self.emit_stack_load_bytes_exact(base_slot, offset_bytes, ty, false), ty)
            }
            PatVal::IndirectPtr { ptr_slot, ty, .. } => {
                let ty = self.resolve_mir_ty(ty);
                (self.emit_ptr_load_bytes_exact(ptr_slot, 0, ty), ty)
            }
        }
    }

    fn emit_pat_cmp_imm(&mut self, lhs: u16, ty: TypeId, op: BinaryOp, imm: i64, fail_lbl: u16) {
        let bare = ty.strip_ref();
        let rhs = self.alloc_reg();
        let cmp = self.alloc_reg();
        if bare.is_64bit_int() {
            let bits = imm as u64;
            self.insts.push(MirInst::LoadImm64 { dst: rhs, lo: bits as u32, hi: (bits >> 32) as u32 });
            self.insts.push(MirInst::BinOp64 { op, dst: cmp, lhs, rhs });
        } else {
            let norm = match bare {
                TypeId::U8 | TypeId::BOOL => (imm as u8) as i32,
                TypeId::I8 => (imm as i8) as i32,
                TypeId::U16 => (imm as u16) as i32,
                TypeId::I16 => (imm as i16) as i32,
                _ => imm as i32,
            };
            self.insts.push(MirInst::LoadImm { dst: rhs, imm: norm });
            self.insts.push(MirInst::BinOp { op, dst: cmp, lhs, rhs });
        }
        self.insts.push(MirInst::JumpIfZero { cond_reg: cmp, target_label: fail_lbl });
    }

    fn emit_pat_range_cmp(&mut self, val: PatVal, start: i64, end: i64, inclusive: bool, fail_lbl: u16) {
        let (lhs, ty) = self.pat_val_scalar_reg(val);
        let bare = ty.strip_ref();
        let is_unsigned = matches!(
            bare,
            TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::U64 | TypeId::USIZE | TypeId::CHAR | TypeId::BOOL
        );
        let ge_op = if is_unsigned { BinaryOp::UGe } else { BinaryOp::Ge };
        let upper_op = match (inclusive, is_unsigned) {
            (true, true) => BinaryOp::ULe,
            (true, false) => BinaryOp::Le,
            (false, true) => BinaryOp::ULt,
            (false, false) => BinaryOp::Lt,
        };
        self.emit_pat_cmp_imm(lhs, ty, ge_op, start, fail_lbl);
        self.emit_pat_cmp_imm(lhs, ty, upper_op, end, fail_lbl);
    }

    fn pat_val_to_indirect_ptr(&mut self, val: PatVal) -> (u16, TypeId, bool) {
        match val {
            PatVal::AggSlot { base_slot, offset_bytes, ty, is_borrowed } => {
                let bp = self.alloc_agg(2);
                self.emit_addr_of_slot(bp, base_slot);
                let ptr_slot = if offset_bytes == 0 { bp } else { self.offset_ptr_slot_by_bytes(bp, offset_bytes) };
                (ptr_slot, ty, is_borrowed)
            }
            PatVal::IndirectPtr { ptr_slot, ty, is_borrowed } => (ptr_slot, ty, is_borrowed),
            PatVal::ScalarReg { reg, ty } => {
                let slots = self.scalar_slot_count(ty);
                let tmp = self.alloc_agg(slots);
                self.emit_scalar_stack_store(tmp, 0, false, reg, ty);
                let ptr_slot = self.alloc_agg(2);
                self.emit_addr_of_slot(ptr_slot, tmp);
                (ptr_slot, ty, false)
            }
        }
    }

    fn materialize_agg_pat_val(&mut self, val: PatVal, fallback_ty: TypeId) -> (u16, u32, TypeId, bool) {
        match val {
            PatVal::AggSlot { base_slot, offset_bytes, ty, is_borrowed } => {
                (base_slot, offset_bytes, self.resolve_mir_ty(ty), is_borrowed)
            }
            PatVal::IndirectPtr { ptr_slot, ty, is_borrowed } => {
                let ty = self.resolve_mir_ty(ty);
                let slots = self.agg_type_slots(ty).max(1);
                let tmp = self.alloc_agg(slots);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: tmp,
                    ptr_slot,
                    slot_count: slots,
                }));
                (tmp, 0, ty, is_borrowed)
            }
            PatVal::ScalarReg { reg, ty } => {
                let ty = self.resolve_mir_ty(if ty == TypeId::UNKNOWN { fallback_ty } else { ty });
                let slots = self.scalar_slot_count(ty).max(1);
                let tmp = self.alloc_agg(slots);
                self.emit_scalar_stack_store(tmp, 0, false, reg, ty);
                (tmp, 0, ty, false)
            }
        }
    }

    fn deref_agg_pat_val(&mut self, val: PatVal, fallback_ty: TypeId) -> (u16, u32, TypeId, bool) {
        let (mut base_slot, mut base_off, mut ty, mut is_borrowed) =
            self.materialize_agg_pat_val(val, fallback_ty);
        for _ in 0..8 {
            if ty.borrow_kind() == Some(BorrowKind::Shared)
                && !ty.is_dyn_fat_ptr()
                && !ty.strip_one_ref().is_slice()
                && !is_str_like_ty(ty)
                && ty.strip_one_ref().borrow_kind() == Some(BorrowKind::Mutable)
            {
                ty = self.resolve_mir_ty(ty.strip_one_ref());
                is_borrowed = true;
                continue;
            }
            if ty.borrow_kind() != Some(BorrowKind::Mutable)
                || ty.is_dyn_fat_ptr()
                || ty.strip_one_ref().is_slice()
                || is_str_like_ty(ty)
            {
                break;
            }
            let bare = self.resolve_mir_ty(ty.strip_one_ref());
            let ptr_r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad64 {
                dst: ptr_r,
                base_slot: base_slot + (base_off / 4) as u16,
                index_reg: 0,
                has_index: false,
            });
            let ptr_slot = self.alloc_agg(2);
            self.insts.push(MirInst::StackStore64 {
                base_slot: ptr_slot,
                index_reg: 0,
                has_index: false,
                src: ptr_r,
            });
            let slots = self.agg_type_slots(bare).max(1);
            let tmp = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: tmp,
                ptr_slot,
                slot_count: slots,
            }));
            base_slot = tmp;
            base_off = 0;
            ty = bare;
            is_borrowed = true;
        }
        (base_slot, base_off, ty, is_borrowed)
    }

    fn emit_pat_match(
        &mut self,
        pat: &MatchPatKind,
        val: PatVal,
        fail_lbl: u16,
        bindings: &mut Vec<PatBinding>,
        is_ref_ctx: bool,
        fallback_enum_payload_ty: Option<TypeId>,
    ) {
        match pat {
            MatchPatKind::Wildcard => {}
            MatchPatKind::Binding(sym) => {
                if *sym != SymbolId::NONE {
                    bindings.push(PatBinding { sym: *sym, val, is_ref: is_ref_ctx });
                }
            }
            MatchPatKind::IntLit(v) => {
                let (lhs, ty) = self.pat_val_scalar_reg(val);
                self.emit_pat_cmp_imm(lhs, ty, BinaryOp::Eq, *v, fail_lbl);
            }
            MatchPatKind::CharLit(c) => {
                let (lhs, ty) = self.pat_val_scalar_reg(val);
                self.emit_pat_cmp_imm(lhs, ty, BinaryOp::Eq, *c as i64, fail_lbl);
            }
            MatchPatKind::BoolLit(b) => {
                let (lhs, ty) = self.pat_val_scalar_reg(val);
                self.emit_pat_cmp_imm(lhs, ty, BinaryOp::Eq, i64::from(*b), fail_lbl);
            }
            MatchPatKind::StrLit(lit_sym) => {
                let lhs_src = if let PatVal::ScalarReg { reg, .. } = val {
                    StrSource::SliceHandle(reg)
                } else {
                    let (mut base_slot, mut base_off, mut ty, _) =
                        self.materialize_agg_pat_val(val, TypeId::STR);
                    if !is_str_like_ty(ty)
                        && ty.borrow_kind() == Some(BorrowKind::Mutable)
                        && is_str_like_ty(ty.strip_one_ref())
                    {
                        let bare = self.resolve_mir_ty(ty.strip_one_ref());
                        let ptr_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad64 {
                            dst: ptr_r,
                            base_slot: base_slot + (base_off / 4) as u16,
                            index_reg: 0,
                            has_index: false,
                        });
                        let ptr_slot = self.alloc_agg(2);
                        self.insts.push(MirInst::StackStore64 {
                            base_slot: ptr_slot,
                            index_reg: 0,
                            has_index: false,
                            src: ptr_r,
                        });
                        let tmp = self.alloc_agg(4);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: tmp,
                            ptr_slot,
                            slot_count: 4,
                        }));
                        base_slot = tmp;
                        base_off = 0;
                        ty = bare;
                    }
                    let _ = ty;
                    let str_slot = if base_off == 0 {
                        base_slot
                    } else {
                        let tmp = self.alloc_agg(4);
                        let w_off = (base_off / 4) as u16;
                        self.copy_agg_slots(base_slot + w_off, tmp, 4);
                        tmp
                    };
                    StrSource::DynStringSlot(str_slot)
                };
                let sidx = self.intern_str(self.table.symbols.resolve(*lit_sym));
                let lit_slot = self.alloc_agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: lit_slot,
                    str_idx: sidx,
                }));
                let eq_r = self.emit_rt(RtEmitOp::StrEq {
                    lhs: lhs_src,
                    rhs: StrSource::DynStringSlot(lit_slot),
                    is_ne: false,
                });
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: eq_r,
                    target_label: fail_lbl,
                });
            }
            MatchPatKind::Range { start, end, inclusive } => {
                self.emit_pat_range_cmp(val, *start, *end, *inclusive, fail_lbl);
            }
            MatchPatKind::Tuple(subpats) => {
                if subpats.is_empty() {
                    return;
                }
                let (base_slot, base_off, ty, is_borrowed) = self.deref_agg_pat_val(val, TypeId::UNKNOWN);
                let child_borrowed = is_borrowed || ty.is_explicit_ref();
                let bare_pat_ty = self.resolve_mir_ty(ty.strip_ref());
                if let Some(layout) = bare_pat_ty
                    .tuple_idx()
                    .and_then(|tidx| resolve_tuple_layout(self.table, self.all_modules, tidx, 0))
                {
                    for (i, sp) in subpats.iter().enumerate() {
                        let Some(elem) = layout.elems.get(i) else { break };
                        let elem_val = PatVal::AggSlot {
                            base_slot,
                            offset_bytes: base_off.saturating_add(elem.offset_bytes),
                            ty: elem.ty,
                            is_borrowed: child_borrowed,
                        };
                        self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                    }
                    return;
                }
                match bare_pat_ty.classify() {
                    TypeKind::Array(elem_ty, _) => {
                        let elem_ty = self.resolve_mir_ty(elem_ty);
                        let elem_bytes: u32 = subword_array_elem_bytes(elem_ty)
                            .map(|(w, _)| w as u32)
                            .unwrap_or_else(|| {
                                (self
                                    .agg_type_slots(elem_ty)
                                    .max(self.scalar_slot_count(elem_ty))
                                    .max(1) as u32)
                                    * 4
                            });
                        for (i, sp) in subpats.iter().enumerate() {
                            let elem_val = PatVal::AggSlot {
                                base_slot,
                                offset_bytes: base_off.saturating_add((i as u32) * elem_bytes),
                                ty: elem_ty,
                                is_borrowed: child_borrowed,
                            };
                            self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                        }
                        return;
                    }
                    TypeKind::ArrayI32(_) => {
                        for (i, sp) in subpats.iter().enumerate() {
                            let elem_val = PatVal::AggSlot {
                                base_slot,
                                offset_bytes: base_off.saturating_add((i as u32) * 4),
                                ty: TypeId::I32,
                                is_borrowed: child_borrowed,
                            };
                            self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                        }
                        return;
                    }
                    TypeKind::Struct(sidx) => {
                        let field_names: Vec<SymbolId> = self
                            .table
                            .structs
                            .get(sidx)
                            .map(|sd| sd.fields.iter().map(|f| f.name).collect())
                            .unwrap_or_default();
                        for (i, sp) in subpats.iter().enumerate() {
                            let Some(&fname) = field_names.get(i) else { break };
                            let layout = resolve_composite_field_layout_d5(
                                self.table,
                                self.all_modules,
                                bare_pat_ty,
                                fname,
                            );
                            let elem_val = PatVal::AggSlot {
                                base_slot,
                                offset_bytes: base_off.saturating_add(layout.offset_bytes),
                                ty: layout.ty,
                                is_borrowed: child_borrowed,
                            };
                            self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                        }
                        return;
                    }
                    _ => {}
                }
                for (i, sp) in subpats.iter().enumerate() {
                    let elem_val = PatVal::AggSlot {
                        base_slot,
                        offset_bytes: base_off.saturating_add((i as u32) * 4),
                        ty: TypeId::I32,
                        is_borrowed: child_borrowed,
                    };
                    self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                }
            }
            MatchPatKind::Variant { enum_name, variant_name, subpats } => {
                let (base_slot, base_off, ty, is_borrowed) = self.deref_agg_pat_val(val, TypeId::I32);
                let (expected_disc, payload_tys, is_ph) = self
                    .resolve_pat_enum_variant(ty, *enum_name, *variant_name)
                    .unwrap_or((0, Vec::new(), false));
                let tag_val = PatVal::AggSlot { base_slot, offset_bytes: base_off, ty: TypeId::I32, is_borrowed };
                let (tag_r, tag_ty) = self.pat_val_scalar_reg(tag_val);
                self.emit_pat_cmp_imm(tag_r, tag_ty, BinaryOp::Eq, expected_disc as i64, fail_lbl);
                let child_borrowed = is_borrowed || ty.is_explicit_ref();
                let mut cur_slot_off = 1u16;
                for (pi, sp) in subpats.iter().enumerate() {
                    let pty = if is_ph && pi == 0 {
                        fallback_enum_payload_ty.or_else(|| payload_tys.first().copied()).unwrap_or(TypeId::I32)
                    } else {
                        payload_tys
                            .get(pi)
                            .copied()
                            .or_else(|| (pi == 0).then_some(fallback_enum_payload_ty).flatten())
                            .unwrap_or(TypeId::I32)
                    };
                    let step = if is_ph { 1u16 } else { self.vec_elem_stride(pty).max(1) };
                    let elem_val = PatVal::AggSlot {
                        base_slot,
                        offset_bytes: base_off.saturating_add((cur_slot_off as u32) * 4),
                        ty: pty,
                        is_borrowed: child_borrowed,
                    };
                    cur_slot_off = cur_slot_off.saturating_add(step);
                    self.emit_pat_match(sp, elem_val, fail_lbl, bindings, is_ref_ctx, None);
                }
            }
            MatchPatKind::Or(alts) => {
                if alts.is_empty() {
                    self.insts.push(MirInst::Jump(fail_lbl));
                    return;
                }
                let has_binds = alts.iter().any(Self::pat_has_bindings);
                let or_ok = self.alloc_label();
                let mut unified: Vec<(SymbolId, OrUnifiedTarget)> = Vec::new();
                for (ai, alt) in alts.iter().enumerate() {
                    let is_last = ai + 1 == alts.len();
                    let alt_fail = if is_last { fail_lbl } else { self.alloc_label() };
                    let mut alt_binds = Vec::new();
                    let dst_binds: &mut Vec<PatBinding> = if has_binds { &mut alt_binds } else { bindings };
                    self.emit_pat_match(alt, val, alt_fail, dst_binds, is_ref_ctx, fallback_enum_payload_ty);
                    if has_binds {
                        if ai == 0 {
                            for b in &alt_binds {
                                let bty = match b.val {
                                    PatVal::ScalarReg { ty, .. }
                                    | PatVal::AggSlot { ty, .. }
                                    | PatVal::IndirectPtr { ty, .. } => self.resolve_mir_ty(ty),
                                };
                                let ut = if self.is_agg_ty(bty) || bty.borrow_kind() == Some(BorrowKind::Mutable) {
                                    let ptr_slot = self.alloc_agg(2);
                                    let is_b = matches!(
                                        b.val,
                                        PatVal::AggSlot { is_borrowed: true, .. }
                                            | PatVal::IndirectPtr { is_borrowed: true, .. }
                                    );
                                    OrUnifiedTarget::Indirect { ptr_slot, ty: bty, is_ref: b.is_ref, is_borrowed: is_b }
                                } else {
                                    OrUnifiedTarget::Scalar { reg: self.alloc_reg(), ty: bty, is_ref: b.is_ref }
                                };
                                unified.push((b.sym, ut));
                            }
                        }
                        for b in &alt_binds {
                            if let Some((_, ut)) = unified.iter().find(|(s, _)| *s == b.sym) {
                                match *ut {
                                    OrUnifiedTarget::Scalar { reg, .. } => {
                                        let (sr, _) = self.pat_val_scalar_reg(b.val);
                                        self.insts.push(MirInst::MoveReg { dst: reg, src: sr });
                                    }
                                    OrUnifiedTarget::Indirect { ptr_slot, .. } => {
                                        let (src_p, _, _) = self.pat_val_to_indirect_ptr(b.val);
                                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                                            dst_ptr_slot: ptr_slot,
                                            src_ptr_slot: src_p,
                                        }));
                                    }
                                }
                            }
                        }
                    }
                    if !is_last {
                        self.insts.push(MirInst::Jump(or_ok));
                        self.insts.push(MirInst::Label(alt_fail));
                    }
                }
                self.insts.push(MirInst::Label(or_ok));
                for (sym, ut) in unified {
                    let (val, is_ref) = match ut {
                        OrUnifiedTarget::Scalar { reg, ty, is_ref } => (PatVal::ScalarReg { reg, ty }, is_ref),
                        OrUnifiedTarget::Indirect { ptr_slot, ty, is_ref, is_borrowed } => {
                            (PatVal::IndirectPtr { ptr_slot, ty, is_borrowed }, is_ref)
                        }
                    };
                    bindings.push(PatBinding { sym, val, is_ref });
                }
            }
        }
    }

    fn install_pat_bindings(
        &mut self,
        bindings: &[PatBinding],
        scrut_borrowed: bool,
        allow_owned_move: bool,
        bind_depth: usize,
        mut shadowed: Option<&mut HashMap<SymbolId, SavedSymBinding>>,
    ) -> Vec<(u16, TypeId)> {
        let mut moved_sources = Vec::new();
        for b in bindings {
            if b.sym == SymbolId::NONE {
                continue;
            }
            if let Some(map) = shadowed.as_deref_mut() {
                self.record_shadowed_sym(b.sym, map);
            }
            let pty = match b.val {
                PatVal::ScalarReg { ty, .. } | PatVal::AggSlot { ty, .. } | PatVal::IndirectPtr { ty, .. } => {
                    self.resolve_mir_ty(ty)
                }
            };
            self.clear_sym_var_maps(b.sym);
            if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                let (slot, off, _, _) = self.materialize_agg_pat_val(b.val, pty);
                let mut_slot = if off == 0 { slot } else { slot + (off / 4) as u16 };
                self.mut_ptr_vars.insert(b.sym, (mut_slot, strip_mut_ref_target(pty)));
                continue;
            }
            if self.is_agg_ty(pty) {
                let pslots = self.vec_elem_stride(pty).max(1);
                let is_ref_bind = b.is_ref || pty.is_explicit_ref();
                let bind_borrowed = scrut_borrowed
                    || is_ref_bind
                    || !allow_owned_move
                    || matches!(
                        b.val,
                        PatVal::AggSlot { is_borrowed: true, .. } | PatVal::IndirectPtr { is_borrowed: true, .. }
                    );
                if is_str_like_ty(pty) {
                    self.dyn_slice_vars.insert(b.sym);
                }
                if bind_borrowed {
                    let is_narrow_ref = pty.borrow_kind() == Some(BorrowKind::Mutable)
                        && !pty.is_dyn_fat_ptr()
                        && !pty.strip_one_ref().is_slice()
                        && !is_str_like_ty(pty);
                    let (src_slot, src_off, eff_ty, _) = if is_narrow_ref {
                        self.deref_agg_pat_val(b.val, pty)
                    } else {
                        self.materialize_agg_pat_val(b.val, pty)
                    };
                    let eff_slots = self.vec_elem_stride(eff_ty).max(1);
                    let view_slot = if src_off == 0 {
                        src_slot
                    } else if src_off.is_multiple_of(4) {
                        src_slot + (src_off / 4) as u16
                    } else {
                        let tmp = self.alloc_agg(eff_slots);
                        let (ptr_slot, _, _) = self.pat_val_to_indirect_ptr(b.val);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: tmp,
                            ptr_slot,
                            slot_count: eff_slots,
                        }));
                        tmp
                    };
                    self.ref_agg_vars.insert(b.sym);
                    self.agg_vars.insert(b.sym, (view_slot, eff_ty));
                    self.agg_var_slots.insert(b.sym, eff_slots);
                } else {
                    let bind_slot = self.alloc_agg(pslots);
                    let is_copy = self.is_type_copy_mir(pty);
                    match b.val {
                        PatVal::AggSlot { base_slot, offset_bytes, .. } if offset_bytes.is_multiple_of(4) => {
                            let sslot = base_slot + (offset_bytes / 4) as u16;
                            if is_copy {
                                self.copy_agg_with_str_clone(sslot, bind_slot, pty, 0);
                            } else {
                                self.copy_agg_slots(sslot, bind_slot, pslots);
                                moved_sources.push((sslot, pty));
                            }
                        }
                        PatVal::AggSlot { .. } | PatVal::IndirectPtr { .. } => {
                            let (ptr_slot, _, _) = self.pat_val_to_indirect_ptr(b.val);
                            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                                dst_slot: bind_slot,
                                ptr_slot,
                                slot_count: pslots,
                            }));
                            if !is_copy {
                                let (byte_len, _) = self.resolve_type_layout(pty);
                                if byte_len > 0 {
                                    let z = self.alloc_reg();
                                    let cnt = self.alloc_reg();
                                    self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                                    self.insts.push(MirInst::LoadImm { dst: cnt, imm: byte_len as i32 });
                                    self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                                        dst_ptr_slot: ptr_slot,
                                        byte_reg: z,
                                        count_reg: cnt,
                                        elem_bytes: 1,
                                    }));
                                }
                            }
                        }
                        PatVal::ScalarReg { reg, .. } => {
                            self.emit_scalar_stack_store(bind_slot, 0, false, reg, pty);
                        }
                    }
                    self.agg_vars.insert(b.sym, (bind_slot, pty));
                    self.agg_var_slots.insert(b.sym, pslots);
                    self.var_scope_depths.insert(b.sym, bind_depth);
                    self.register_var_drops_with_flags(b.sym, bind_slot, pty);
                }
                continue;
            }
            self.var_tys.insert(b.sym, pty);
            if matches!(pty.strip_ref(), TypeId::STR | TypeId::BYTES) {
                self.slice_vars.insert(b.sym);
            }
            if b.is_ref || pty.is_explicit_ref() {
                if let PatVal::AggSlot { base_slot, offset_bytes, .. } = b.val {
                    if offset_bytes.is_multiple_of(4) {
                        self.ptr_origins.insert(b.sym, PtrOrigin::AggSlot(base_slot + (offset_bytes / 4) as u16));
                    }
                }
            }
            let (pr, _) = self.pat_val_scalar_reg(b.val);
            if self.reassigned_vars.contains(&b.sym) {
                let sslot = self.alloc_agg(self.scalar_slot_count(pty).max(1));
                self.emit_scalar_stack_store(sslot, 0, false, pr, pty);
                self.scalar_addr_slots.insert(b.sym, sslot);
            } else {
                self.var_regs.insert(b.sym, pr);
            }
        }
        moved_sources
    }

    fn clear_sym_var_maps(&mut self, sym: SymbolId) {
        self.var_regs.remove(&sym);
        self.agg_vars.remove(&sym);
        self.agg_var_slots.remove(&sym);
        self.enum_payload_tys.remove(&sym);
        self.ref_agg_vars.remove(&sym);
        self.ptr_origins.remove(&sym);
        self.mut_ptr_vars.remove(&sym);
        self.scalar_addr_slots.remove(&sym);
        self.var_scope_depths.remove(&sym);
        self.slice_vars.remove(&sym);
        self.dyn_slice_vars.remove(&sym);
    }

    fn finalize_scrutinee_moves(
        &mut self,
        scrut_sym_opt: Option<SymbolId>,
        scrut_agg_ty: Option<TypeId>,
        payload_base: Option<u16>,
        scrut_is_temp_owned: bool,
        scrut_is_borrowed: bool,
        moved_sources: &[(u16, TypeId)],
    ) {
        if scrut_is_borrowed || moved_sources.is_empty() {
            if !scrut_is_borrowed && scrut_is_temp_owned {
                if let (Some(bslot), Some(sty)) = (payload_base, scrut_agg_ty) {
                    if let Some(res) = self.drop_resource_for_ty(bslot, sty) {
                        self.emit_drop_resource(res, 0);
                    }
                }
            }
            return;
        }
        for &(mslot, mty) in moved_sources {
            self.emit_zero_moved_agg(mslot, mty, 0);
        }
        if let (Some(ssym), Some(bslot), Some(sty)) = (scrut_sym_opt, payload_base, scrut_agg_ty) {
            if !self.ref_agg_vars.contains(&ssym) {
                let slots = self.agg_var_slots.get(&ssym).copied().unwrap_or_else(|| self.agg_type_slots(sty));
                let moved = self.drop_tracker.move_out_slot_range(ssym, bslot, bslot.saturating_add(slots));
                for entry in moved {
                    if let Some(fslot) = entry.flag_slot {
                        emit_set_drop_flag(&mut self.insts, &mut self.next_reg, fslot, 0);
                    }
                }
                self.emit_zero_moved_agg(bslot, sty, 0);
            }
        }
    }

    fn eval_match_arm_body(&mut self, ctx: ScrutineeContext, body: ExprId) {
        if let Some((dbase, dty)) = ctx.dest_agg {
            let _ = (self.eval_agg_cb)(self, body, dbase, dty);
        } else if let Some((fslot, is_f64)) = ctx.float_res {
            let body_r = (self.eval_expr_cb)(self, body);
            self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot: fslot,
                index_reg: 0,
                has_index: false,
                src: body_r,
                is_f64,
            }));
        } else {
            let body_r = (self.eval_expr_cb)(self, body);
            self.insts.push(MirInst::MoveReg { dst: ctx.result_reg, src: body_r });
        }
    }

    fn build_scrutinee_pat_val(&self, ctx: ScrutineeContext) -> (PatVal, bool, Option<TypeId>) {
        let scrut_borrowed = self.infer_expr_is_borrowed_agg(ctx.scrutinee);
        let fallback_pty = self.infer_d5_or_base_enum_payload_ty(ctx.scrutinee);
        let val = if let (Some(bslot), Some(sty)) = (ctx.payload_base, ctx.scrut_agg_ty) {
            PatVal::AggSlot {
                base_slot: bslot,
                offset_bytes: 0,
                ty: sty,
                is_borrowed: scrut_borrowed || sty.is_explicit_ref(),
            }
        } else {
            let sty = self.infer_expr_scalar_ty(ctx.scrutinee, 0).unwrap_or(TypeId::I32);
            PatVal::ScalarReg { reg: ctx.tag_reg, ty: sty }
        };
        (val, scrut_borrowed, fallback_pty)
    }

    pub(in crate::mir::lower) fn lower_match_ext_arm(
        &mut self,
        ctx: ScrutineeContext,
        arm: &MatchArm,
        arm_ref_mask: u8,
        done_lbl: u16,
        arm_snaps: &mut Vec<DropScopeTracker>,
    ) -> Option<bool> {
        let ext: MatchArmExtMeta = self.table.cold.match_arm_ext_by_span(arm.span)?.clone();
        let is_unconditional = ext.guard.is_none() && Self::pat_is_irrefutable(&ext.pat);
        let next_arm_lbl = if is_unconditional { 0 } else { self.alloc_label() };
        let (scrut_val, scrut_borrowed, fallback_pty) = self.build_scrutinee_pat_val(ctx);
        let mut bindings = Vec::new();
        self.emit_pat_match(
            &ext.pat,
            scrut_val,
            next_arm_lbl,
            &mut bindings,
            arm_ref_mask != 0,
            fallback_pty,
        );

        let saved_len = self.shadowed_regs.len();
        let mut shadowed: HashMap<SymbolId, SavedSymBinding> = HashMap::new();
        if let Some(guard_eid) = ext.guard {
            self.drop_tracker.push_frame();
            let guard_depth = self.drop_tracker.depth().saturating_sub(1);
            let _ = self.install_pat_bindings(&bindings, true, false, guard_depth, Some(&mut shadowed));
            let guard_r = (self.eval_expr_cb)(self, guard_eid);
            self.pop_drops();
            let guard_ok_lbl = self.alloc_label();
            let guard_fail_lbl = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero { cond_reg: guard_r, target_label: guard_fail_lbl });
            self.insts.push(MirInst::Jump(guard_ok_lbl));
            self.insts.push(MirInst::Label(guard_fail_lbl));
            self.restore_shadowed_syms(std::mem::take(&mut shadowed), saved_len);
            self.insts.push(MirInst::Jump(next_arm_lbl));
            self.insts.push(MirInst::Label(guard_ok_lbl));
        }

        self.drop_tracker.push_frame();
        let arm_depth = self.drop_tracker.depth().saturating_sub(1);
        let moved = self.install_pat_bindings(&bindings, scrut_borrowed, true, arm_depth, Some(&mut shadowed));
        self.finalize_scrutinee_moves(
            ctx.scrut_sym_opt,
            ctx.scrut_agg_ty,
            ctx.payload_base,
            ctx.scrut_is_temp_owned,
            scrut_borrowed,
            &moved,
        );
        self.eval_match_arm_body(ctx, arm.body);
        self.pop_drops();
        self.restore_shadowed_syms(shadowed, saved_len);
        arm_snaps.push(self.drop_tracker.clone());
        self.insts.push(MirInst::Jump(done_lbl));
        if !is_unconditional {
            self.insts.push(MirInst::Label(next_arm_lbl));
        }
        Some(is_unconditional)
    }

    pub(in crate::mir::lower) fn lower_let_else_stmt(
        &mut self,
        meta_idx: u32,
        shadowed_syms: Option<&mut HashMap<SymbolId, SavedSymBinding>>,
    ) -> u16 {
        let Some(meta): Option<LetElseMeta> = self.table.cold.let_else(meta_idx).cloned() else {
            return 0;
        };
        let (scrut_val, scrut_sym_opt, scrut_agg_ty, payload_base, scrut_temp_owned, scrut_borrowed) =
            match self.table.pod.expr_node(meta.init).map(|(v, _)| v) {
                Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => {
                    let (bslot, sty) = self.agg_vars[&sym];
                    let is_b = self.ref_agg_vars.contains(&sym) || sty.is_explicit_ref();
                    (
                        PatVal::AggSlot { base_slot: bslot, offset_bytes: 0, ty: sty, is_borrowed: is_b },
                        Some(sym),
                        Some(sty),
                        Some(bslot),
                        false,
                        is_b,
                    )
                }
                _ => {
                    if let Some((ptr_slot, sty)) = self.resolve_indirect_target(meta.init) {
                        let slots = self.agg_type_slots(sty).max(2);
                        let bslot = self.alloc_agg(slots);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: bslot,
                            ptr_slot,
                            slot_count: slots,
                        }));
                        (PatVal::AggSlot { base_slot: bslot, offset_bytes: 0, ty: sty, is_borrowed: true }, None, Some(sty), Some(bslot), false, true)
                    } else if let Some((bslot, sty)) =
                        resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, meta.init)
                    {
                        (PatVal::AggSlot { base_slot: bslot, offset_bytes: 0, ty: sty, is_borrowed: true }, None, Some(sty), Some(bslot), false, true)
                    } else if let Some((agg_ty, slots)) = self.infer_d5_or_base_agg_info(meta.init) {
                        let bslot = self.alloc_agg(slots.max(2));
                        let owned = self.expr_owns_temp_agg(meta.init);
                        let _ = self.lower_temp_agg_with_ownership(meta.init, bslot, agg_ty, owned);
                        let is_b = self.infer_expr_is_borrowed_agg(meta.init) || agg_ty.is_explicit_ref();
                        (PatVal::AggSlot { base_slot: bslot, offset_bytes: 0, ty: agg_ty, is_borrowed: is_b }, None, Some(agg_ty), Some(bslot), owned, is_b)
                    } else {
                        let r = (self.eval_expr_cb)(self, meta.init);
                        let sty = self.infer_expr_scalar_ty(meta.init, 0).unwrap_or(TypeId::I32);
                        (PatVal::ScalarReg { reg: r, ty: sty }, None, None, None, false, false)
                    }
                }
            };

        let fallback_pty = self.infer_d5_or_base_enum_payload_ty(meta.init);
        let snap_before = self.drop_tracker.clone();
        let else_lbl = self.alloc_label();
        let ok_lbl = self.alloc_label();
        let mut bindings = Vec::new();
        self.emit_pat_match(&meta.pat, scrut_val, else_lbl, &mut bindings, false, fallback_pty);

        let outer_depth = self.drop_tracker.depth().saturating_sub(1);
        let moved = self.install_pat_bindings(&bindings, scrut_borrowed, true, outer_depth, shadowed_syms);
        self.finalize_scrutinee_moves(
            scrut_sym_opt,
            scrut_agg_ty,
            payload_base,
            scrut_temp_owned,
            scrut_borrowed,
            &moved,
        );
        let snap_after_ok = self.drop_tracker.clone();
        self.insts.push(MirInst::Jump(ok_lbl));

        self.insts.push(MirInst::Label(else_lbl));
        self.drop_tracker = snap_before;
        if scrut_temp_owned {
            if let (Some(bslot), Some(sty)) = (payload_base, scrut_agg_ty) {
                if let Some(res) = self.drop_resource_for_ty(bslot, sty) {
                    self.emit_drop_resource(res, 0);
                }
            }
        }
        let _ = (self.eval_stmts_cb)(self, meta.else_start as usize, meta.else_len as usize, true);
        self.insts.push(MirInst::Intrinsic(MirIntrinsicOp::Abort));

        self.drop_tracker = snap_after_ok;
        self.insts.push(MirInst::Label(ok_lbl));
        0
    }
}
