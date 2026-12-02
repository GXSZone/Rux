//! Zero-CRT open-addressing `HashMap<K, V>` MIR lowering engine.
//!
//! Uses anonymous OS pages (`AllocZero` / `GetSlots` / `SetSlots` / `Free`) with
//! power-of-two capacity, FNV-1a hashing, linear probing, and tombstones so all
//! four native targets + JIT + Arm64VerifierVm + MirVm share identical code paths.

use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;
use super::agg_help::{elem_stride, is_str_like_ty, resolve_nested_agg_slot};
use super::ir::{MirInst, MirVecOp};

pub(super) const EMPTY_STATE: i32 = 0;
pub(super) const TOMBSTONE_STATE: i32 = 2;

#[derive(Debug, Clone, Copy)]
pub(super) struct MapLayout {
    pub(super) base_slot: u16,
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
    pub(super) key_is_string: bool,
    pub(super) key_owned_free: bool,
    pub(super) key_stride: u16,
    pub(super) val_stride: u16,
    pub(super) bucket_stride: u16,
    pub(super) val_free_elem_bytes: u16,
}

pub(super) fn map_layout_from_slot_and_ty(
    table: &AstTable,
    base_slot: u16,
    ty: TypeId,
) -> Option<MapLayout> {
    let TypeKind::Map(key_ty, val_ty) = ty.classify() else {
        return None;
    };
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

pub(super) fn resolve_map_layout(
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
pub(super) enum MapKeyInput {
    ScalarReg(u16),
    DynString { slot: u16, owned_temp: bool },
    SliceLit(u16),
}

pub(super) struct HashMapBuilder<'a> {
    pub(super) insts: &'a mut Vec<MirInst>,
    pub(super) next_reg: &'a mut u16,
    pub(super) next_lbl: &'a mut u16,
    pub(super) next_agg: &'a mut u16,
    pub(super) peak_agg: &'a mut usize,
}

impl<'a> HashMapBuilder<'a> {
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

    /// Zero-initializes all 6 stack descriptor slots (`[ptr_lo, ptr_hi, cap_len, cap, map_len, used]`).
    pub(super) fn emit_init(&mut self, base_slot: u16) {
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

    fn emit_key_eq(&mut self, bucket_tmp: u16, key: MapKeyInput) -> u16 {
        match key {
            MapKeyInput::ScalarReg(kr) => {
                let stored = self.load_slot(bucket_tmp + 2);
                self.bin(BinaryOp::Eq, stored, kr)
            }
            MapKeyInput::DynString { slot, .. } => {
                let b_len = self.load_slot(bucket_tmp + 4);
                let q_len = self.load_slot(slot + 2);
                self.emit_byte_loop_eq(bucket_tmp + 2, b_len, q_len, false, slot)
            }
            MapKeyInput::SliceLit(slice_r) => {
                let b_len = self.load_slot(bucket_tmp + 4);
                let q_len = self.reg();
                self.insts.push(MirInst::SliceLen {
                    dst: q_len,
                    src: slice_r,
                });
                self.emit_byte_loop_eq(bucket_tmp + 2, b_len, q_len, true, slice_r)
            }
        }
    }

    fn emit_byte_loop_eq(
        &mut self,
        bucket_str_slot: u16,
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
        let old_bucket = self.agg(layout.bucket_stride);
        let probe_bucket = self.agg(layout.bucket_stride);

        let i = self.load_imm(0);
        let l_outer = self.lbl();
        let l_outer_done = self.lbl();
        self.insts.push(MirInst::Label(l_outer));
        let cond_outer = self.bin(BinaryOp::Lt, i, old_cap);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond_outer,
            target_label: l_outer_done,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: old_bucket,
            base_slot: map_slot,
            index_reg: i,
            stride_slots: layout.bucket_stride,
        }));
        let st = self.load_slot(old_bucket);
        let is_occ = self.bin(BinaryOp::Eq, st, one);
        let l_next_old = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_occ,
            target_label: l_next_old,
        });

        let bh = self.load_slot(old_bucket + 1);
        let pidx = self.bin(BinaryOp::BitAnd, bh, new_mask);
        let l_probe = self.lbl();
        let l_probe_hit = self.lbl();
        self.insts.push(MirInst::Label(l_probe));
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: probe_bucket,
            base_slot: new_desc,
            index_reg: pidx,
            stride_slots: layout.bucket_stride,
        }));
        let pst = self.load_slot(probe_bucket);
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
        self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
            base_slot: new_desc,
            index_reg: pidx,
            src_slot: old_bucket,
            stride_slots: layout.bucket_stride,
        }));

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

    /// Shared lookup probe returning `(found_reg, bucket_idx_reg, tmp_bucket_slot)`.
    fn emit_lookup_probe(
        &mut self,
        layout: MapLayout,
        key: MapKeyInput,
        hash_reg: u16,
    ) -> (u16, u16, u16) {
        let map_slot = layout.base_slot;
        let tmp_bucket = self.agg(layout.bucket_stride);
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
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_bucket,
            base_slot: map_slot,
            index_reg: idx_r,
            stride_slots: layout.bucket_stride,
        }));
        let st = self.load_slot(tmp_bucket);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: st,
            target_label: l_done,
        });
        let is_occ = self.bin(BinaryOp::Eq, st, one);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_occ,
            target_label: l_advance,
        });
        let bh = self.load_slot(tmp_bucket + 1);
        let heq = self.bin(BinaryOp::Eq, bh, hash_reg);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: heq,
            target_label: l_advance,
        });
        let keq = self.emit_key_eq(tmp_bucket, key);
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
        (found_r, idx_r, tmp_bucket)
    }

    pub(super) fn emit_get_option(&mut self, layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16) {
        let hash_r = self.emit_key_hash(key);
        let (found_r, _, tmp_bucket) = self.emit_lookup_probe(layout, key, hash_r);
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        let one = self.load_imm(1);
        self.store_slot(dst_opt_slot, one);
        let val_off = 2 + layout.key_stride;
        self.copy_slots(tmp_bucket + val_off, dst_opt_slot + 1, layout.val_stride);
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_none));
        let z = self.load_imm(0);
        for off in 0..(1 + layout.val_stride) {
            self.store_slot(dst_opt_slot + off, z);
        }
        self.insts.push(MirInst::Label(l_done));
    }

    pub(super) fn emit_contains_key(&mut self, layout: MapLayout, key: MapKeyInput) -> u16 {
        let hash_r = self.emit_key_hash(key);
        let (found_r, _, _) = self.emit_lookup_probe(layout, key, hash_r);
        found_r
    }

    pub(super) fn emit_index_val(
        &mut self,
        layout: MapLayout,
        key: MapKeyInput,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        let hash_r = self.emit_key_hash(key);
        let (found_r, _, tmp_bucket) = self.emit_lookup_probe(layout, key, hash_r);
        let val_off = 2 + layout.key_stride;
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        if let Some(dslot) = dest_slot_opt {
            self.copy_slots(tmp_bucket + val_off, dslot, layout.val_stride);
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
            let vr = self.load_slot(tmp_bucket + val_off);
            self.insts.push(MirInst::MoveReg { dst: out_r, src: vr });
            self.insts.push(MirInst::Label(l_none));
            out_r
        }
    }

    pub(super) fn emit_remove_option(&mut self, layout: MapLayout, key: MapKeyInput, dst_opt_slot: u16) {
        let hash_r = self.emit_key_hash(key);
        let (found_r, idx_r, tmp_bucket) = self.emit_lookup_probe(layout, key, hash_r);
        let l_none = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: found_r,
            target_label: l_none,
        });
        let one = self.load_imm(1);
        self.store_slot(dst_opt_slot, one);
        let val_off = 2 + layout.key_stride;
        self.copy_slots(tmp_bucket + val_off, dst_opt_slot + 1, layout.val_stride);

        if layout.key_owned_free {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: tmp_bucket + 2,
                elem_bytes: 1,
            }));
        }
        let tomb = self.load_imm(TOMBSTONE_STATE);
        self.store_slot(tmp_bucket, tomb);
        self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
            base_slot: layout.base_slot,
            index_reg: idx_r,
            src_slot: tmp_bucket,
            stride_slots: layout.bucket_stride,
        }));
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

    pub(super) fn emit_insert_option(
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
        let tmp_bucket = self.agg(layout.bucket_stride);
        let hit_existing = self.load_imm(0);

        let l_probe = self.lbl();
        let l_check_occ = self.lbl();
        let l_found_slot = self.lbl();
        let l_next = self.lbl();

        self.insts.push(MirInst::Label(l_probe));
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_bucket,
            base_slot: map_slot,
            index_reg: idx_r,
            stride_slots: layout.bucket_stride,
        }));
        let st = self.load_slot(tmp_bucket);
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
        let bh = self.load_slot(tmp_bucket + 1);
        let heq = self.bin(BinaryOp::Eq, bh, hash_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: heq,
            target_label: l_next,
        });
        let keq = self.emit_key_eq(tmp_bucket, key);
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
            self.copy_slots(tmp_bucket + val_off, dopt + 1, layout.val_stride);
        } else if layout.val_free_elem_bytes > 0 {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: tmp_bucket + val_off,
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
        self.copy_slots(val_src_slot, tmp_bucket + val_off, layout.val_stride);
        self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
            base_slot: map_slot,
            index_reg: idx_r,
            src_slot: tmp_bucket,
            stride_slots: layout.bucket_stride,
        }));
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_write_new));
        if let Some(dopt) = dst_opt_slot {
            let z = self.load_imm(0);
            for off in 0..(1 + layout.val_stride) {
                self.store_slot(dopt + off, z);
            }
        }
        self.store_slot(tmp_bucket, one);
        self.store_slot(tmp_bucket + 1, hash_r);
        match key {
            MapKeyInput::ScalarReg(kr) => self.store_slot(tmp_bucket + 2, kr),
            MapKeyInput::DynString { slot, .. } => self.copy_slots(slot, tmp_bucket + 2, 4),
            MapKeyInput::SliceLit(slice_r) => {
                let s_tmp = self.agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: s_tmp }));
                let len_r = self.reg();
                self.insts.push(MirInst::SliceLen {
                    dst: len_r,
                    src: slice_r,
                });
                super::vec_str::MirEmitView {
                    insts: self.insts,
                    next_reg: self.next_reg,
                    next_lbl: self.next_lbl,
                }
                .emit_string_append(s_tmp, true, slice_r, len_r);
                self.copy_slots(s_tmp, tmp_bucket + 2, 4);
            }
        }
        self.copy_slots(val_src_slot, tmp_bucket + val_off, layout.val_stride);
        self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
            base_slot: map_slot,
            index_reg: idx_r,
            src_slot: tmp_bucket,
            stride_slots: layout.bucket_stride,
        }));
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

    pub(super) fn emit_cap(&mut self, layout: MapLayout) -> u16 {
        self.load_slot(layout.base_slot + 3)
    }

    pub(super) fn emit_slot_occupied(&mut self, layout: MapLayout, idx_reg: u16) -> u16 {
        let tmp_bucket = self.agg(layout.bucket_stride);
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_bucket,
            base_slot: layout.base_slot,
            index_reg: idx_reg,
            stride_slots: layout.bucket_stride,
        }));
        let st = self.load_slot(tmp_bucket);
        let one = self.load_imm(1);
        self.bin(BinaryOp::Eq, st, one)
    }

    pub(super) fn emit_slot_key(
        &mut self,
        layout: MapLayout,
        idx_reg: u16,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        let tmp_bucket = self.agg(layout.bucket_stride);
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_bucket,
            base_slot: layout.base_slot,
            index_reg: idx_reg,
            stride_slots: layout.bucket_stride,
        }));
        if let Some(dslot) = dest_slot_opt {
            self.copy_slots(tmp_bucket + 2, dslot, layout.key_stride);
            0
        } else {
            self.load_slot(tmp_bucket + 2)
        }
    }

    pub(super) fn emit_slot_val(
        &mut self,
        layout: MapLayout,
        idx_reg: u16,
        dest_slot_opt: Option<u16>,
    ) -> u16 {
        let tmp_bucket = self.agg(layout.bucket_stride);
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: tmp_bucket,
            base_slot: layout.base_slot,
            index_reg: idx_reg,
            stride_slots: layout.bucket_stride,
        }));
        let val_off = 2 + layout.key_stride;
        if let Some(dslot) = dest_slot_opt {
            self.copy_slots(tmp_bucket + val_off, dslot, layout.val_stride);
            0
        } else {
            self.load_slot(tmp_bucket + val_off)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::core::pod_ast::{
        AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
    };
    use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span {
        Span::new(0, 1)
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

    #[test]
    fn test_builtin_hashmap_bucket_scan_iterates_live_entries_and_zero_leak() {
        let mut t = AstTable::default();
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::I32);
        let m_sym = t.symbols.intern("m");
        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let m_ref = t.pod.push_expr(
            ExprView::Borrow {
                target: m_sym,
                kind: BorrowKind::Shared,
            },
            sp(),
        );

        let k_alpha = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
        let k_beta = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("beta")), sp());
        let k_gamma = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("gamma")), sp());
        let v10 = t.pod.push_expr(ExprView::IntLit(10), sp());
        let v20 = t.pod.push_expr(ExprView::IntLit(20), sp());
        let v30 = t.pod.push_expr(ExprView::IntLit(30), sp());

        let ins1 = call(&mut t, "HashMap::insert", &[m_var, k_alpha, v10]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, k_beta, v20]);
        let ins3 = call(&mut t, "HashMap::insert", &[m_var, k_gamma, v30]);
        // Remove "beta" to verify tombstones are skipped by `__rux_hashmap_slot_occupied`.
        let rem2 = call(&mut t, "HashMap::remove", &[m_var, k_beta]);

        let i_sym = t.symbols.intern("i");
        let sum_sym = t.symbols.intern("sum");
        let k_len_sum_sym = t.symbols.intern("k_len_sum");
        let k_sym = t.symbols.intern("k");
        let v_sym = t.symbols.intern("v");

        let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
        let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
        let k_len_sum_var = t.pod.push_expr(ExprView::Var(k_len_sum_sym), sp());
        let k_var = t.pod.push_expr(ExprView::Var(k_sym), sp());
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());

        let cap_call = call(&mut t, "__rux_hashmap_cap", &[m_ref]);
        let cond_while = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Lt,
                lhs: i_var,
                rhs: cap_call,
            },
            sp(),
        );
        let occ_call = call(&mut t, "__rux_hashmap_slot_occupied", &[m_ref, i_var]);
        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let cond_occ = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: occ_call,
                rhs: c0,
            },
            sp(),
        );

        let key_call = call(&mut t, "__rux_hashmap_slot_key", &[m_ref, i_var]);
        let val_call = call(&mut t, "__rux_hashmap_slot_val", &[m_ref, i_var]);
        let k_len = call(&mut t, "String::len", &[k_var]);
        let new_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: sum_var,
                rhs: v_var,
            },
            sp(),
        );
        let new_k_len_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: k_len_sum_var,
                rhs: k_len,
            },
            sp(),
        );
        let (ts, tl) = t.pod.push_stmts(&[
            (
                StmtView::Let {
                    name: k_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: key_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: v_sym,
                    mutable: false,
                    ty: TypeId::I32,
                    init: val_call,
                },
                sp(),
            ),
            (StmtView::Assign { target: sum_sym, value: new_sum }, sp()),
            (
                StmtView::Assign {
                    target: k_len_sum_sym,
                    value: new_k_len_sum,
                },
                sp(),
            ),
        ]);
        let next_i = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: i_var,
                rhs: c1,
            },
            sp(),
        );
        let (ws, wl) = t.pod.push_stmts(&[
            (
                StmtView::IfStmt {
                    cond: cond_occ,
                    then_start: ts,
                    then_len: tl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Assign { target: i_sym, value: next_i }, sp()),
        ]);

        let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
        let scaled_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Mul,
                lhs: sum_var,
                rhs: c100,
            },
            sp(),
        );
        let final_ret = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: scaled_sum,
                rhs: k_len_sum_var,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (
                StmtView::Let {
                    name: m_sym,
                    mutable: true,
                    ty: map_ty,
                    init: m_new,
                },
                sp(),
            ),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(ins3), sp()),
            (StmtView::Expr(rem2), sp()),
            (
                StmtView::Let {
                    name: i_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: sum_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: k_len_sum_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond: cond_while,
                    body_start: ws,
                    body_len: wl,
                },
                sp(),
            ),
            (StmtView::Return(final_ret), sp()),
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

        let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).unwrap();
        let r2 = MirVm::execute_audited(&m2, &[]).unwrap();
        assert_eq!(r0.0, r2.0);
        assert_eq!(r0.1, r2.1);
        // Live entries: "alpha"(len 5)->10, "gamma"(len 5)->30 => sum=40, k_len_sum=10 => 4010
        assert_eq!(r2.0, 4010);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r0.2.live_allocs, 0);
    }

    #[test]
    fn test_r4_hashmap_insert_overwrite_user_drop_and_nested_vec_zero_leak() {
        let mut t = AstTable::default();
        let p_sym = t.symbols.intern("DropProbe");
        let f_id = t.symbols.intern("id");
        let f_buf = t.symbols.intern("buf");
        t.structs.push(StructDef {
            name: p_sym,
            name_span: sp(),
            fields: vec![
                StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
                StructFieldDef { name: f_buf, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp() },
            ],
            size_bytes: 20,
            align_bytes: 4,
            total_slots: 5,
            is_copy: false,
            span: sp(),
        });
        t.set_struct_has_drop(0, true);
        let probe_ty = TypeId::struct_type(0);

        let self_sym = t.symbols.intern("self");
        let pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("D:")), sp());
        let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
        let acc = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_id }, sp());
        let (ds, dl) = t.pod.push_stmts(&[
            (StmtView::Print { value: pfx, newline: false }, sp()),
            (StmtView::Print { value: acc, newline: true }, sp()),
        ]);
        let drop_name = t.symbols.intern("DropProbe::drop");
        t.functions.push(FunctionDef {
            name: drop_name,
            name_span: sp(),
            params: vec![(self_sym, probe_ty)],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: Some(0),
            receiver_borrow: Some(BorrowKind::Mutable),
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ds,
            stmt_len: dl,
            span: sp(),
        });

        let pid = t.symbols.intern("id");
        let v_sym = t.symbols.intern("v");
        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let pid_var = t.pod.push_expr(ExprView::Var(pid), sp());
        let v_push = call(&mut t, "Vec::push", &[v_var, pid_var]);
        let (pl, pll) = t.pod.push_expr_list(&[pid_var, v_var]);
        let p_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: p_sym, list_start: pl, list_len: pll },
            sp(),
        );
        let (pms, pml) = t.pod.push_stmts(&[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Return(p_init), sp()),
        ]);
        let mk_name = t.symbols.intern("make_probe");
        t.functions.push(FunctionDef {
            name: mk_name,
            name_span: sp(),
            params: vec![(pid, TypeId::I32)],
            return_ty: probe_ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: pms,
            stmt_len: pml,
            span: sp(),
        });

        let str_from_fn = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let m_sym = t.symbols.intern("m");
        let m_ty = TypeId::map_of(TypeId::STRING, probe_ty);
        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka1 = str_from_fn(&mut t, "a");
        let ka2 = str_from_fn(&mut t, "a");
        let kb1 = str_from_fn(&mut t, "b");
        let kb2 = str_from_fn(&mut t, "b");
        let ka3 = str_from_fn(&mut t, "a");
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
        let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
        let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
        let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
        let p1 = call(&mut t, "make_probe", &[c1]);
        let p2 = call(&mut t, "make_probe", &[c2]);
        let p3 = call(&mut t, "make_probe", &[c3]);
        let p4 = call(&mut t, "make_probe", &[c4]);
        let p5 = call(&mut t, "make_probe", &[c5]);
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka1, p1]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, ka2, p2]);
        let ins3 = call(&mut t, "HashMap::insert", &[m_var, kb1, p3]);
        let ins4 = call(&mut t, "HashMap::insert", &[m_var, kb2, p4]);
        let ins5 = call(&mut t, "HashMap::insert", &[m_var, ka3, p5]);
        let old_sym = t.symbols.intern("old_opt");

        let mv_sym = t.symbols.intern("mv");
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);
        let mv_ty = TypeId::map_of(TypeId::STRING, vec_str_ty);
        let mv_new = call(&mut t, "HashMap::new", &[]);
        let mv_var = t.pod.push_expr(ExprView::Var(mv_sym), sp());
        let vs1_sym = t.symbols.intern("vs1");
        let vs2_sym = t.symbols.intern("vs2");
        let vs1_new = call(&mut t, "Vec::new", &[]);
        let vs2_new = call(&mut t, "Vec::new", &[]);
        let vs1_var = t.pod.push_expr(ExprView::Var(vs1_sym), sp());
        let vs2_var = t.pod.push_expr(ExprView::Var(vs2_sym), sp());
        let s_hello = str_from_fn(&mut t, "hello");
        let s_world = str_from_fn(&mut t, "world");
        let push_vs1 = call(&mut t, "Vec::push", &[vs1_var, s_hello]);
        let push_vs2 = call(&mut t, "Vec::push", &[vs2_var, s_world]);
        let kv1 = str_from_fn(&mut t, "k");
        let kv2 = str_from_fn(&mut t, "k");
        let insv1 = call(&mut t, "HashMap::insert", &[mv_var, kv1, vs1_var]);
        let insv2 = call(&mut t, "HashMap::insert", &[mv_var, kv2, vs2_var]);
        let m_len = call(&mut t, "HashMap::len", &[m_var]);

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: m_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(ins3), sp()),
            (StmtView::Expr(ins4), sp()),
            (StmtView::Let { name: old_sym, mutable: false, ty: TypeId::enum_type(0), init: ins5 }, sp()),
            (StmtView::Let { name: mv_sym, mutable: true, ty: mv_ty, init: mv_new }, sp()),
            (StmtView::Let { name: vs1_sym, mutable: true, ty: vec_str_ty, init: vs1_new }, sp()),
            (StmtView::Expr(push_vs1), sp()),
            (StmtView::Let { name: vs2_sym, mutable: true, ty: vec_str_ty, init: vs2_new }, sp()),
            (StmtView::Expr(push_vs2), sp()),
            (StmtView::Expr(insv1), sp()),
            (StmtView::Expr(insv2), sp()),
            (StmtView::Return(m_len), sp()),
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

        let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).unwrap();
        let r2 = MirVm::execute_audited(&m2, &[]).unwrap();
        assert_eq!(r0.0, r2.0);
        assert_eq!(r0.1, r2.1);
        assert_eq!(r2.0, 2);
        assert!(r2.1.starts_with("D:1\nD:3\n"));
        assert_eq!(r2.1.matches("D:").count(), 5);
        assert_eq!(r0.2.live_allocs, 0);
        assert_eq!(r0.2.live_bytes, 0);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r2.2.double_frees, 0);
        assert_eq!(r2.2.use_after_frees, 0);
    }

    #[test]
    fn test_r21_bug2_hashmap_borrowed_string_key_overwrite_no_double_free() {
        use crate::core::pod_ast::{EnumDef, EnumVariantDef};
        let mut t = AstTable::default();
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
        let opt_s = t.symbols.intern("Option");
        t.enums.push(EnumDef {
            name: opt_s,
            name_span: sp(),
            variants: vec![
                EnumVariantDef { name: none_s, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
                EnumVariantDef { name: some_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp(),
        });

        let str_from_fn = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let k1_sym = t.symbols.intern("k1");
        let v1_sym = t.symbols.intern("v1");
        let v2_sym = t.symbols.intern("v2");
        let m_sym = t.symbols.intern("m");

        let k1_init = str_from_fn(&mut t, "alpha_key_heap");
        let v1_new = call(&mut t, "Vec::new", &[]);
        let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
        let s_one = str_from_fn(&mut t, "one");
        let push_v1 = call(&mut t, "Vec::push", &[v1_var, s_one]);

        let v2_new = call(&mut t, "Vec::new", &[]);
        let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
        let s_two = str_from_fn(&mut t, "two");
        let s_three = str_from_fn(&mut t, "three");
        let push_v2_a = call(&mut t, "Vec::push", &[v2_var, s_two]);
        let push_v2_b = call(&mut t, "Vec::push", &[v2_var, s_three]);

        let ref_str_ty = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Shared);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);
        let ref_vec_ty = TypeId::ref_of_elem(vec_str_ty, BorrowKind::Shared);
        let map_ty = TypeId::map_of(ref_str_ty, ref_vec_ty);

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let rk1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: k1_sym }, sp());
        let rv1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v1_sym }, sp());
        let rv2 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2_sym }, sp());
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, rk1, rv1]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, rk1, rv2]);
        let k1_var = t.pod.push_expr(ExprView::Var(k1_sym), sp());
        let got = call(&mut t, "HashMap::index", &[m_var, rk1]);
        let got_len = call(&mut t, "Vec::len", &[got]);
        let k1_len = call(&mut t, "String::len", &[k1_var]);
        let v1_len = call(&mut t, "Vec::len", &[v1_var]);
        let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: got_len, rhs: k1_len }, sp());
        let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: v1_len }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: k1_sym, mutable: false, ty: TypeId::STRING, init: k1_init }, sp()),
            (StmtView::Let { name: v1_sym, mutable: true, ty: vec_str_ty, init: v1_new }, sp()),
            (StmtView::Expr(push_v1), sp()),
            (StmtView::Let { name: v2_sym, mutable: true, ty: vec_str_ty, init: v2_new }, sp()),
            (StmtView::Expr(push_v2_a), sp()),
            (StmtView::Expr(push_v2_b), sp()),
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Return(s2), sp()),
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

        for opt in [OptLevel::O0, OptLevel::O2] {
            let mir = MirLowerer::lower_module(&t, opt);
            let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).unwrap();
            assert_eq!(ret, 17, "opt={opt:?}");
            assert_eq!(audit.live_allocs, 0, "opt={opt:?} leak: {audit:?}");
            assert_eq!(audit.live_bytes, 0, "opt={opt:?} byte leak: {audit:?}");
            assert_eq!(audit.double_frees, 0, "opt={opt:?} df: {audit:?}");
            assert_eq!(audit.use_after_frees, 0, "opt={opt:?} uaf: {audit:?}");
        }
    }
}
