//! Zero-CRT open-addressing `HashMap<K, V>` MIR lowering engine.
//!
//! Uses anonymous OS pages (`AllocZero` / `GetSlotField` / `SetSlotField` / `Free`) with
//! power-of-two capacity, FNV-1a hashing, linear probing, and tombstones so all
//! four native targets + JIT + Arm64VerifierVm + MirVm share identical code paths.

use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;
use crate::mir::agg_help::{
    elem_stride, is_str_like_ty, resolve_mir_type, resolve_nested_agg_slot,
};
use crate::mir::ir::{MirInst, MirVecOp};

const EMPTY_STATE: i32 = 0;
const TOMBSTONE_STATE: i32 = 2;

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) struct MapLayout {
    pub(in crate::mir) base_slot: u16,
    pub(in crate::mir) key_ty: TypeId,
    pub(in crate::mir) val_ty: TypeId,
    pub(in crate::mir) key_is_string: bool,
    pub(in crate::mir) key_owned_free: bool,
    pub(in crate::mir) key_stride: u16,
    pub(in crate::mir) val_stride: u16,
    pub(in crate::mir) bucket_stride: u16,
    pub(in crate::mir) val_free_elem_bytes: u16,
}

pub(in crate::mir) fn map_layout_from_slot_and_ty(
    table: &AstTable,
    base_slot: u16,
    ty: TypeId,
) -> Option<MapLayout> {
    let ty = resolve_mir_type(table, ty);
    let TypeKind::Map(key_ty, val_ty) = ty.classify() else {
        return None;
    };
    let key_ty = resolve_mir_type(table, key_ty);
    let val_ty = resolve_mir_type(table, val_ty);
    let key_is_string = is_str_like_ty(key_ty);
    let key_owned_free = !key_ty.is_explicit_ref() && key_is_string;
    let key_stride = if key_is_string { 4 } else { 1 };
    let val_stride = elem_stride(table, val_ty);
    let val_free_elem_bytes = if val_ty.is_explicit_ref() {
        0
    } else if is_str_like_ty(val_ty) {
        1
    } else if let TypeKind::Vec(elem_ty) = val_ty.classify() {
        if !is_str_like_ty(elem_ty)
            && !matches!(
                elem_ty.classify(),
                TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) | TypeKind::Enum(_)
            )
        {
            elem_stride(table, elem_ty) * 4
        } else {
            0
        }
    } else {
        0
    };
    Some(MapLayout {
        base_slot,
        key_ty,
        val_ty,
        key_is_string,
        key_owned_free,
        key_stride,
        val_stride,
        bucket_stride: 2 + key_stride + val_stride,
        val_free_elem_bytes,
    })
}

pub(in crate::mir) fn resolve_map_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<MapLayout> {
    let (base_slot, ty) = match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => *agg_vars.get(&s)?,
        ExprView::FieldAccess { .. } => {
            resolve_nested_agg_slot(table, all_modules, agg_vars, expr_id)?
        }
        ExprView::Deref(inner) => return resolve_map_layout(table, all_modules, agg_vars, inner),
        _ => return None,
    };
    map_layout_from_slot_and_ty(table, base_slot, ty)
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) enum MapKeyInput {
    ScalarReg(u16),
    DynString { slot: u16, owned_temp: bool },
    SliceLit(u16),
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) enum MapEmitOp {
    Init { base_slot: u16 },
    Cap { layout: MapLayout },
    SlotOccupied { layout: MapLayout, idx_reg: u16 },
    ContainsKey { layout: MapLayout, key: MapKeyInput },
    InsertOption { layout: MapLayout, key: MapKeyInput, val_src_slot: u16, dst_opt_slot: Option<u16> },
    GetOption { layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16 },
    RemoveOption { layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16 },
    IndexVal { layout: MapLayout, key: MapKeyInput, dest_slot_opt: Option<u16> },
    SlotKey { layout: MapLayout, idx_reg: u16, dest_slot_opt: Option<u16> },
    SlotVal { layout: MapLayout, idx_reg: u16, dest_slot_opt: Option<u16> },
}

pub(in crate::mir) struct HashMapBuilder<'a> {
    insts: &'a mut Vec<MirInst>,
    next_reg: &'a mut u16,
    next_lbl: &'a mut u16,
    next_agg: &'a mut u16,
    peak_agg: &'a mut usize,
}

impl<'a> HashMapBuilder<'a> {
    pub(in crate::mir) fn new(
        insts: &'a mut Vec<MirInst>,
        next_reg: &'a mut u16,
        next_lbl: &'a mut u16,
        next_agg: &'a mut u16,
        peak_agg: &'a mut usize,
    ) -> Self {
        Self {
            insts,
            next_reg,
            next_lbl,
            next_agg,
            peak_agg,
        }
    }

    pub(in crate::mir) fn emit(&mut self, op: MapEmitOp) -> u16 {
        match op {
            MapEmitOp::Init { base_slot } => {
                self.emit_init(base_slot);
                0
            }
            MapEmitOp::Cap { layout } => self.emit_cap(layout),
            MapEmitOp::SlotOccupied { layout, idx_reg } => self.emit_slot_occupied(layout, idx_reg),
            MapEmitOp::ContainsKey { layout, key } => self.emit_contains_key(layout, key),
            MapEmitOp::InsertOption { layout, key, val_src_slot, dst_opt_slot } => {
                self.emit_insert_option(layout, key, val_src_slot, dst_opt_slot);
                0
            }
            MapEmitOp::GetOption { layout, key, dst_opt_slot } => {
                self.emit_get_option(layout, key, dst_opt_slot);
                0
            }
            MapEmitOp::RemoveOption { layout, key, dst_opt_slot } => {
                self.emit_remove_option(layout, key, dst_opt_slot);
                0
            }
            MapEmitOp::IndexVal { layout, key, dest_slot_opt } => {
                self.emit_index_val(layout, key, dest_slot_opt)
            }
            MapEmitOp::SlotKey { layout, idx_reg, dest_slot_opt } => {
                self.emit_slot_key(layout, idx_reg, dest_slot_opt)
            }
            MapEmitOp::SlotVal { layout, idx_reg, dest_slot_opt } => {
                self.emit_slot_val(layout, idx_reg, dest_slot_opt)
            }
        }
    }

    #[inline]
    fn reg(&mut self) -> u16 {
        let r = *self.next_reg;
        *self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline]
    fn lbl(&mut self) -> u16 {
        let l = *self.next_lbl;
        *self.next_lbl = self.next_lbl.saturating_add(1);
        l
    }

    #[inline]
    fn agg(&mut self, slots: u16) -> u16 {
        let b = *self.next_agg;
        *self.next_agg = self.next_agg.saturating_add(slots.max(1));
        *self.peak_agg = (*self.peak_agg).max(*self.next_agg as usize);
        b
    }

    #[inline]
    fn load_imm(&mut self, imm: i32) -> u16 {
        let dst = self.reg();
        self.insts.push(MirInst::LoadImm { dst, imm });
        dst
    }

    #[inline]
    fn load_slot(&mut self, slot: u16) -> u16 {
        let dst = self.reg();
        self.insts.push(MirInst::StackLoad {
            dst,
            base_slot: slot,
            index_reg: 0,
            has_index: false,
        });
        dst
    }

    #[inline]
    fn store_slot(&mut self, slot: u16, src: u16) {
        self.insts.push(MirInst::StackStore {
            base_slot: slot,
            index_reg: 0,
            has_index: false,
            src,
        });
    }

    #[inline]
    fn bin(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
        let dst = self.reg();
        self.insts.push(MirInst::BinOp { op, dst, lhs, rhs });
        dst
    }

    fn copy_slots(&mut self, src: u16, dst: u16, count: u16) {
        for off in 0..count {
            let r = self.load_slot(src + off);
            self.store_slot(dst + off, r);
        }
    }

    #[inline]
    fn get_slot_field(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        stride_slots: u16,
        field_offset_slots: u16,
    ) -> u16 {
        let dst = self.reg();
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlotField {
            dst,
            base_slot,
            index_reg,
            stride_slots,
            field_offset_slots,
        }));
        dst
    }

    #[inline]
    fn set_slot_field(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        src: u16,
        stride_slots: u16,
        field_offset_slots: u16,
    ) {
        self.insts.push(MirInst::VecOp(MirVecOp::SetSlotField {
            base_slot,
            index_reg,
            src,
            stride_slots,
            field_offset_slots,
        }));
    }

    fn read_bucket_range(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        stride_slots: u16,
        start_off: u16,
        count: u16,
        dst_slot: u16,
    ) {
        for off in 0..count {
            let r = self.get_slot_field(base_slot, index_reg, stride_slots, start_off + off);
            self.store_slot(dst_slot + off, r);
        }
    }

    fn write_bucket_range(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        stride_slots: u16,
        start_off: u16,
        count: u16,
        src_slot: u16,
    ) {
        for off in 0..count {
            let r = self.load_slot(src_slot + off);
            self.set_slot_field(base_slot, index_reg, r, stride_slots, start_off + off);
        }
    }

    /// Zero-initializes all 6 stack descriptor slots (`[ptr_lo, ptr_hi, cap_len, cap, map_len, used]`).
    fn emit_init(&mut self, base_slot: u16) {
        let z = self.load_imm(0);
        for off in 0..6u16 {
            self.store_slot(base_slot + off, z);
        }
    }

    /// Computes shift-free deterministic 32-bit FNV-1a hash (identical signedness across MIR & all 4 ISAs).
    fn emit_key_hash(&mut self, key: MapKeyInput) -> u16 {
        const FNV_OFFSET: i32 = 0x811C_9DC5u32 as i32;
        const FNV_PRIME: i32 = 0x0100_0193i32;

        let h = self.load_imm(FNV_OFFSET);
        let prime = self.load_imm(FNV_PRIME);
        match key {
            MapKeyInput::ScalarReg(kr) => {
                let x = self.bin(BinaryOp::BitXor, h, kr);
                let p1 = self.bin(BinaryOp::Mul, x, prime);
                let c13 = self.load_imm(13);
                let s13 = self.bin(BinaryOp::Shl, p1, c13);
                let x2 = self.bin(BinaryOp::BitXor, p1, s13);
                self.bin(BinaryOp::Mul, x2, prime)
            }
            MapKeyInput::DynString { slot, .. } => {
                let len_r = self.load_slot(slot + 2);
                self.emit_byte_loop_hash(h, prime, len_r, false, slot)
            }
            MapKeyInput::SliceLit(slice_r) => {
                let len_r = self.reg();
                self.insts.push(MirInst::SliceLen {
                    dst: len_r,
                    src: slice_r,
                });
                self.emit_byte_loop_hash(h, prime, len_r, true, slice_r)
            }
        }
    }

    fn emit_byte_loop_hash(
        &mut self,
        h: u16,
        prime: u16,
        len_r: u16,
        is_slice: bool,
        src_id: u16,
    ) -> u16 {
        let idx = self.load_imm(0);
        let one = self.load_imm(1);
        let lh = self.lbl();
        let lx = self.lbl();
        self.insts.push(MirInst::Label(lh));
        let cond = self.bin(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: lx,
        });
        let b = self.reg();
        if is_slice {
            self.insts.push(MirInst::SliceLoadByte {
                dst: b,
                slice: src_id,
                index: idx,
            });
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                dst: b,
                base_slot: src_id,
                index_reg: idx,
            }));
        }
        let x = self.bin(BinaryOp::BitXor, h, b);
        let nh = self.bin(BinaryOp::Mul, x, prime);
        self.insts.push(MirInst::MoveReg { dst: h, src: nh });
        let ni = self.bin(BinaryOp::Add, idx, one);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni });
        self.insts.push(MirInst::Jump(lh));
        self.insts.push(MirInst::Label(lx));
        h
    }

    fn emit_key_eq(&mut self, layout: MapLayout, idx_reg: u16, key: MapKeyInput) -> u16 {
        match key {
            MapKeyInput::ScalarReg(kr) => {
                let stored =
                    self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, 2);
                self.bin(BinaryOp::Eq, stored, kr)
            }
            MapKeyInput::DynString { slot, .. } => {
                let b_len =
                    self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, 4);
                let q_len = self.load_slot(slot + 2);
                self.emit_str_bucket_eq(layout, idx_reg, b_len, q_len, false, slot)
            }
            MapKeyInput::SliceLit(slice_r) => {
                let b_len =
                    self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, 4);
                let q_len = self.reg();
                self.insts.push(MirInst::SliceLen {
                    dst: q_len,
                    src: slice_r,
                });
                self.emit_str_bucket_eq(layout, idx_reg, b_len, q_len, true, slice_r)
            }
        }
    }

    fn emit_str_bucket_eq(
        &mut self,
        layout: MapLayout,
        idx_reg: u16,
        b_len: u16,
        q_len: u16,
        is_slice: bool,
        src_id: u16,
    ) -> u16 {
        let eq_res = self.load_imm(0);
        let len_eq = self.bin(BinaryOp::Eq, b_len, q_len);
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: len_eq,
            target_label: l_done,
        });
        let bucket_str_slot = self.agg(4);
        self.read_bucket_range(
            layout.base_slot,
            idx_reg,
            layout.bucket_stride,
            2,
            4,
            bucket_str_slot,
        );
        let idx = self.load_imm(0);
        let one = self.load_imm(1);
        let lh = self.lbl();
        let l_match = self.lbl();
        self.insts.push(MirInst::Label(lh));
        let cond = self.bin(BinaryOp::Lt, idx, b_len);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: l_match,
        });
        let bb = self.reg();
        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
            dst: bb,
            base_slot: bucket_str_slot,
            index_reg: idx,
        }));
        let qb = self.reg();
        if is_slice {
            self.insts.push(MirInst::SliceLoadByte {
                dst: qb,
                slice: src_id,
                index: idx,
            });
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                dst: qb,
                base_slot: src_id,
                index_reg: idx,
            }));
        }
        let ceq = self.bin(BinaryOp::Eq, bb, qb);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ceq,
            target_label: l_done,
        });
        let ni = self.bin(BinaryOp::Add, idx, one);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni });
        self.insts.push(MirInst::Jump(lh));

        self.insts.push(MirInst::Label(l_match));
        self.insts.push(MirInst::MoveReg { dst: eq_res, src: one });
        self.insts.push(MirInst::Label(l_done));
        eq_res
    }

    fn emit_rehash(&mut self, layout: MapLayout) {
        let map_slot = layout.base_slot;
        let old_cap = self.load_slot(map_slot + 3);
        let new_desc = self.agg(4);
        self.store_slot(new_desc + 3, old_cap);
        self.insts.push(MirInst::VecOp(MirVecOp::AllocZero {
            base_slot: new_desc,
            stride_slots: layout.bucket_stride,
        }));

        let l_skip_migrate = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: old_cap,
            target_label: l_skip_migrate,
        });

        let new_cap = self.load_slot(new_desc + 3);
        let one = self.load_imm(1);
        let new_mask = self.bin(BinaryOp::Sub, new_cap, one);

        let i = self.load_imm(0);
        let l_outer = self.lbl();
        let l_outer_done = self.lbl();
        self.insts.push(MirInst::Label(l_outer));
        let cond_outer = self.bin(BinaryOp::Lt, i, old_cap);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond_outer,
            target_label: l_outer_done,
        });
        let st = self.get_slot_field(map_slot, i, layout.bucket_stride, 0);
        let is_occ = self.bin(BinaryOp::Eq, st, one);
        let l_next_old = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_occ,
            target_label: l_next_old,
        });

        let bh = self.get_slot_field(map_slot, i, layout.bucket_stride, 1);
        let pidx = self.bin(BinaryOp::BitAnd, bh, new_mask);
        let l_probe = self.lbl();
        let l_probe_hit = self.lbl();
        self.insts.push(MirInst::Label(l_probe));
        let pst = self.get_slot_field(new_desc, pidx, layout.bucket_stride, 0);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: pst,
            target_label: l_probe_hit,
        });
        let p_inc = self.bin(BinaryOp::Add, pidx, one);
        let p_wrap = self.bin(BinaryOp::BitAnd, p_inc, new_mask);
        self.insts.push(MirInst::MoveReg {
            dst: pidx,
            src: p_wrap,
        });
        self.insts.push(MirInst::Jump(l_probe));

        self.insts.push(MirInst::Label(l_probe_hit));
        self.set_slot_field(new_desc, pidx, one, layout.bucket_stride, 0);
        self.set_slot_field(new_desc, pidx, bh, layout.bucket_stride, 1);
        for off in 2..layout.bucket_stride {
            let word = self.get_slot_field(map_slot, i, layout.bucket_stride, off);
            self.set_slot_field(new_desc, pidx, word, layout.bucket_stride, off);
        }

        self.insts.push(MirInst::Label(l_next_old));
        let ni = self.bin(BinaryOp::Add, i, one);
        self.insts.push(MirInst::MoveReg { dst: i, src: ni });
        self.insts.push(MirInst::Jump(l_outer));
        self.insts.push(MirInst::Label(l_outer_done));

        self.insts.push(MirInst::VecOp(MirVecOp::Free {
            base_slot: map_slot,
            elem_bytes: layout.bucket_stride * 4,
        }));

        self.insts.push(MirInst::Label(l_skip_migrate));
        self.copy_slots(new_desc, map_slot, 4);
        let cur_len = self.load_slot(map_slot + 4);
        self.store_slot(map_slot + 5, cur_len);
    }

    /// Shared lookup probe returning `(found_reg, bucket_idx_reg)`.
    fn emit_lookup_probe(
        &mut self,
        layout: MapLayout,
        key: MapKeyInput,
        hash_reg: u16,
    ) -> (u16, u16) {
        let map_slot = layout.base_slot;
        let found_r = self.load_imm(0);
        let idx_r = self.load_imm(0);
        let cap_r = self.load_slot(map_slot + 3);
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cap_r,
            target_label: l_done,
        });

        let one = self.load_imm(1);
        let mask = self.bin(BinaryOp::Sub, cap_r, one);
        let init_idx = self.bin(BinaryOp::BitAnd, hash_reg, mask);
        self.insts.push(MirInst::MoveReg {
            dst: idx_r,
            src: init_idx,
        });

        let l_loop = self.lbl();
        let l_advance = self.lbl();
        self.insts.push(MirInst::Label(l_loop));
        let st = self.get_slot_field(map_slot, idx_r, layout.bucket_stride, 0);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: st,
            target_label: l_done,
        });
        let is_occ = self.bin(BinaryOp::Eq, st, one);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_occ,
            target_label: l_advance,
        });
        let bh = self.get_slot_field(map_slot, idx_r, layout.bucket_stride, 1);
        let heq = self.bin(BinaryOp::Eq, bh, hash_reg);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: heq,
            target_label: l_advance,
        });
        let keq = self.emit_key_eq(layout, idx_r, key);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: keq,
            target_label: l_advance,
        });
        self.insts.push(MirInst::MoveReg {
            dst: found_r,
            src: one,
        });
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_advance));
        let ni = self.bin(BinaryOp::Add, idx_r, one);
        let wrapped = self.bin(BinaryOp::BitAnd, ni, mask);
        self.insts.push(MirInst::MoveReg {
            dst: idx_r,
            src: wrapped,
        });
        self.insts.push(MirInst::Jump(l_loop));

        self.insts.push(MirInst::Label(l_done));
        if let MapKeyInput::DynString {
            slot,
            owned_temp: true,
        } = key
        {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: slot,
                elem_bytes: 1,
            }));
        }
        (found_r, idx_r)
    }

    fn emit_get_option(&mut self, layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16) {
        let hash_r = self.emit_key_hash(key);
        let (found_r, idx_r) = self.emit_lookup_probe(layout, key, hash_r);
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        let one = self.load_imm(1);
        self.store_slot(dst_opt_slot, one);
        let val_off = 2 + layout.key_stride;
        self.read_bucket_range(
            layout.base_slot,
            idx_r,
            layout.bucket_stride,
            val_off,
            layout.val_stride,
            dst_opt_slot + 1,
        );
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_none));
        let z = self.load_imm(0);
        for off in 0..(1 + layout.val_stride) {
            self.store_slot(dst_opt_slot + off, z);
        }
        self.insts.push(MirInst::Label(l_done));
    }

    fn emit_contains_key(&mut self, layout: MapLayout, key: MapKeyInput) -> u16 {
        let hash_r = self.emit_key_hash(key);
        let (found_r, _) = self.emit_lookup_probe(layout, key, hash_r);
        found_r
    }

    fn emit_index_val(
        &mut self,
        layout: MapLayout,
        key: MapKeyInput,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        let hash_r = self.emit_key_hash(key);
        let (found_r, idx_r) = self.emit_lookup_probe(layout, key, hash_r);
        let val_off = 2 + layout.key_stride;
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        if let Some(dslot) = dest_slot_opt {
            self.read_bucket_range(
                layout.base_slot,
                idx_r,
                layout.bucket_stride,
                val_off,
                layout.val_stride,
                dslot,
            );
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_none));
            let z = self.load_imm(0);
            for off in 0..layout.val_stride {
                self.store_slot(dslot + off, z);
            }
            self.insts.push(MirInst::Label(l_done));
            0
        } else {
            let out_r = self.load_imm(0);
            let vr = self.get_slot_field(layout.base_slot, idx_r, layout.bucket_stride, val_off);
            self.insts.push(MirInst::MoveReg { dst: out_r, src: vr });
            self.insts.push(MirInst::Label(l_none));
            out_r
        }
    }

    fn emit_remove_option(&mut self, layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16) {
        let hash_r = self.emit_key_hash(key);
        let (found_r, idx_r) = self.emit_lookup_probe(layout, key, hash_r);
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        let one = self.load_imm(1);
        self.store_slot(dst_opt_slot, one);
        let val_off = 2 + layout.key_stride;
        self.read_bucket_range(
            layout.base_slot,
            idx_r,
            layout.bucket_stride,
            val_off,
            layout.val_stride,
            dst_opt_slot + 1,
        );

        if layout.key_owned_free {
            let key_tmp = self.agg(4);
            self.read_bucket_range(layout.base_slot, idx_r, layout.bucket_stride, 2, 4, key_tmp);
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: key_tmp,
                elem_bytes: 1,
            }));
        }
        let tomb = self.load_imm(TOMBSTONE_STATE);
        self.set_slot_field(layout.base_slot, idx_r, tomb, layout.bucket_stride, 0);
        let old_len = self.load_slot(layout.base_slot + 4);
        let new_len = self.bin(BinaryOp::Sub, old_len, one);
        self.store_slot(layout.base_slot + 4, new_len);
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_none));
        let z = self.load_imm(0);
        for off in 0..(1 + layout.val_stride) {
            self.store_slot(dst_opt_slot + off, z);
        }
        self.insts.push(MirInst::Label(l_done));
    }

    fn emit_insert_option(
        &mut self,
        layout: MapLayout,
        key: MapKeyInput,
        val_src_slot: u16,
        dst_opt_slot: Option<u16>,
    ) {
        let map_slot = layout.base_slot;
        let used = self.load_slot(map_slot + 5);
        let two = self.load_imm(2);
        let used2 = self.bin(BinaryOp::Mul, used, two);
        let cap_r = self.load_slot(map_slot + 3);
        let need_grow = self.bin(BinaryOp::Ge, used2, cap_r);
        let l_no_grow = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: need_grow,
            target_label: l_no_grow,
        });
        self.emit_rehash(layout);
        self.insts.push(MirInst::Label(l_no_grow));

        let hash_r = self.emit_key_hash(key);
        let cap_now = self.load_slot(map_slot + 3);
        let one = self.load_imm(1);
        let mask = self.bin(BinaryOp::Sub, cap_now, one);
        let idx_r = self.bin(BinaryOp::BitAnd, hash_r, mask);
        let first_tomb = self.load_imm(-1);
        let neg_one = self.load_imm(-1);
        let tomb_state = self.load_imm(TOMBSTONE_STATE);
        let hit_existing = self.load_imm(0);

        let l_probe = self.lbl();
        let l_check_occ = self.lbl();
        let l_found_slot = self.lbl();
        let l_next = self.lbl();

        self.insts.push(MirInst::Label(l_probe));
        let st = self.get_slot_field(map_slot, idx_r, layout.bucket_stride, 0);
        let empty_s = self.load_imm(EMPTY_STATE);
        let is_empty = self.bin(BinaryOp::Eq, st, empty_s);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_empty,
            target_label: l_check_occ,
        });
        let no_tomb = self.bin(BinaryOp::Eq, first_tomb, neg_one);
        let l_use_tomb = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: no_tomb,
            target_label: l_use_tomb,
        });
        self.insts.push(MirInst::Jump(l_found_slot));

        self.insts.push(MirInst::Label(l_use_tomb));
        self.insts.push(MirInst::MoveReg {
            dst: idx_r,
            src: first_tomb,
        });
        self.insts.push(MirInst::Jump(l_found_slot));

        self.insts.push(MirInst::Label(l_check_occ));
        let is_occ = self.bin(BinaryOp::Eq, st, one);
        let l_is_tomb = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_occ,
            target_label: l_is_tomb,
        });
        let bh = self.get_slot_field(map_slot, idx_r, layout.bucket_stride, 1);
        let heq = self.bin(BinaryOp::Eq, bh, hash_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: heq,
            target_label: l_next,
        });
        let keq = self.emit_key_eq(layout, idx_r, key);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: keq,
            target_label: l_next,
        });
        self.insts.push(MirInst::MoveReg {
            dst: hit_existing,
            src: one,
        });
        self.insts.push(MirInst::Jump(l_found_slot));

        self.insts.push(MirInst::Label(l_is_tomb));
        let is_tb = self.bin(BinaryOp::Eq, st, tomb_state);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_tb,
            target_label: l_next,
        });
        let tomb_unset = self.bin(BinaryOp::Eq, first_tomb, neg_one);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: tomb_unset,
            target_label: l_next,
        });
        self.insts.push(MirInst::MoveReg {
            dst: first_tomb,
            src: idx_r,
        });

        self.insts.push(MirInst::Label(l_next));
        let ni = self.bin(BinaryOp::Add, idx_r, one);
        let wrapped = self.bin(BinaryOp::BitAnd, ni, mask);
        self.insts.push(MirInst::MoveReg {
            dst: idx_r,
            src: wrapped,
        });
        self.insts.push(MirInst::Jump(l_probe));

        self.insts.push(MirInst::Label(l_found_slot));
        let val_off = 2 + layout.key_stride;
        let l_write_new = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: hit_existing,
            target_label: l_write_new,
        });

        if let Some(dopt) = dst_opt_slot {
            self.store_slot(dopt, one);
            self.read_bucket_range(
                map_slot,
                idx_r,
                layout.bucket_stride,
                val_off,
                layout.val_stride,
                dopt + 1,
            );
        } else if layout.val_free_elem_bytes > 0 {
            let old_val_tmp = self.agg(4);
            self.read_bucket_range(
                map_slot,
                idx_r,
                layout.bucket_stride,
                val_off,
                4,
                old_val_tmp,
            );
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: old_val_tmp,
                elem_bytes: layout.val_free_elem_bytes,
            }));
        }
        if let MapKeyInput::DynString { slot, owned_temp } = key {
            if layout.key_owned_free || owned_temp {
                self.insts.push(MirInst::VecOp(MirVecOp::Free {
                    base_slot: slot,
                    elem_bytes: 1,
                }));
            }
        }
        self.write_bucket_range(
            map_slot,
            idx_r,
            layout.bucket_stride,
            val_off,
            layout.val_stride,
            val_src_slot,
        );
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_write_new));
        if let Some(dopt) = dst_opt_slot {
            let z = self.load_imm(0);
            for off in 0..(1 + layout.val_stride) {
                self.store_slot(dopt + off, z);
            }
        }
        self.set_slot_field(map_slot, idx_r, one, layout.bucket_stride, 0);
        self.set_slot_field(map_slot, idx_r, hash_r, layout.bucket_stride, 1);
        match key {
            MapKeyInput::ScalarReg(kr) => {
                self.set_slot_field(map_slot, idx_r, kr, layout.bucket_stride, 2);
            }
            MapKeyInput::DynString { slot, .. } => {
                self.write_bucket_range(map_slot, idx_r, layout.bucket_stride, 2, 4, slot);
            }
            MapKeyInput::SliceLit(slice_r) => {
                let s_tmp = self.agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: s_tmp }));
                let len_r = self.reg();
                self.insts.push(MirInst::SliceLen {
                    dst: len_r,
                    src: slice_r,
                });
                super::vec_str::MirEmitView::new(self.insts, self.next_reg, self.next_lbl)
                    .emit(super::vec_str::RtEmitOp::StringAppend {
                        dest_slot: s_tmp,
                        is_lit: true,
                        src_id: slice_r,
                        len_reg: len_r,
                    });
                self.write_bucket_range(map_slot, idx_r, layout.bucket_stride, 2, 4, s_tmp);
            }
        }
        self.write_bucket_range(
            map_slot,
            idx_r,
            layout.bucket_stride,
            val_off,
            layout.val_stride,
            val_src_slot,
        );
        let old_len = self.load_slot(map_slot + 4);
        let new_len = self.bin(BinaryOp::Add, old_len, one);
        self.store_slot(map_slot + 4, new_len);

        let reused_tomb = self.bin(BinaryOp::Ne, first_tomb, neg_one);
        let l_inc_used = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: reused_tomb,
            target_label: l_inc_used,
        });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_inc_used));
        let old_used = self.load_slot(map_slot + 5);
        let new_used = self.bin(BinaryOp::Add, old_used, one);
        self.store_slot(map_slot + 5, new_used);

        self.insts.push(MirInst::Label(l_done));
    }

    fn emit_cap(&mut self, layout: MapLayout) -> u16 {
        self.load_slot(layout.base_slot + 3)
    }

    fn emit_slot_occupied(&mut self, layout: MapLayout, idx_reg: u16) -> u16 {
        let st = self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, 0);
        let one = self.load_imm(1);
        self.bin(BinaryOp::Eq, st, one)
    }

    fn emit_slot_key(
        &mut self,
        layout: MapLayout,
        idx_reg: u16,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        if let Some(dslot) = dest_slot_opt {
            self.read_bucket_range(
                layout.base_slot,
                idx_reg,
                layout.bucket_stride,
                2,
                layout.key_stride,
                dslot,
            );
            0
        } else {
            self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, 2)
        }
    }

    fn emit_slot_val(
        &mut self,
        layout: MapLayout,
        idx_reg: u16,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        let val_off = 2 + layout.key_stride;
        if let Some(dslot) = dest_slot_opt {
            self.read_bucket_range(
                layout.base_slot,
                idx_reg,
                layout.bucket_stride,
                val_off,
                layout.val_stride,
                dslot,
            );
            0
        } else {
            self.get_slot_field(layout.base_slot, idx_reg, layout.bucket_stride, val_off)
        }
    }
}

