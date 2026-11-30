//! Zero-CRT open-addressing `HashMap<K, V>` MIR lowering engine.
//!
//! Uses anonymous OS pages (`AllocZero` / `GetSlots` / `SetSlots` / `Free`) with
//! power-of-two capacity, FNV-1a hashing, linear probing, and tombstones so all
//! four native targets + JIT + Arm64VerifierVm + MirVm share identical code paths.

use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;
use super::agg_help::elem_stride;
use super::ir::{MirInst, MirVecOp};

pub(super) const EMPTY_STATE: i32 = 0;
pub(super) const TOMBSTONE_STATE: i32 = 2;

#[derive(Debug, Clone, Copy)]
pub(super) struct MapLayout {
    pub(super) base_slot: u16,
    pub(super) val_ty: TypeId,
    pub(super) key_is_string: bool,
    pub(super) key_stride: u16,
    pub(super) val_stride: u16,
    pub(super) bucket_stride: u16,
}

pub(super) fn resolve_map_layout(
    table: &AstTable,
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<MapLayout> {
    let sym = match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => s,
        ExprView::Deref(inner) => return resolve_map_layout(table, agg_vars, inner),
        _ => return None,
    };
    let &(base_slot, ty) = agg_vars.get(&sym)?;
    let TypeKind::Map(key_ty, val_ty) = ty.classify() else {
        return None;
    };
    let key_is_string = key_ty == TypeId::STRING || key_ty == TypeId::STR;
    let key_stride = if key_is_string { 4 } else { 1 };
    let val_stride = elem_stride(table, val_ty);
    Some(MapLayout {
        base_slot,
        val_ty,
        key_is_string,
        key_stride,
        val_stride,
        bucket_stride: 2 + key_stride + val_stride,
    })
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

        if layout.key_is_string {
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
        }
        if let MapKeyInput::DynString { slot, .. } = key {
            self.insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot: slot,
                elem_bytes: 1,
            }));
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
}
