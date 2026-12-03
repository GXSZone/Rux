//! # DP4 `mir::opt` — Fixed-Point MIR Super-Optimizer
//!
//! Performs constant folding & propagation, bitwise/arithmetic algebraic simplification,
//! power-of-two strength reduction (`x * 2^k -> x << k`), jump threading across short-circuit
//! boolean joins, unreachable block pruning, and dynamic `u16` backward-liveness DCE.

use crate::core::BinaryOp;
use super::a3_opt::{inline_asm_in_vregs, inline_asm_out_vregs, rewrite_a3_inst_uses, wave_a3_barrier_flags, wave_a3_max_vreg};
use super::flat::FlatEpochTable;
use super::float_fold::{
    float_op_dst, float_op_gp_dst, float_op_has_side_effect, float_op_max_vreg, float_op_uses,
    pass_float_const_fold, rewrite_float_op_gp_uses,
};
use super::passes::{
    pass_canonical_renumber, pass_canonical_renumber_with_pools, pass_jump_threading_into,
    pass_local_cse_into,
};
use crate::mir::vm::MirVm;
pub use crate::mir::MirOptStats;
use crate::mir::{
    call_args_slice, call_args_slice_mut, CallArgEntry, MirAsmSpec, MirInst, MirPtrOffsetSpec,
    MirPtrOp, MirVecOp, SysIntrinsic,
};
use std::collections::HashSet;

#[derive(Clone, PartialEq, Eq)]
struct RegBitSet {
    words: Vec<u64>,
}

impl RegBitSet {
    fn new(word_len: usize) -> Self {
        Self {
            words: vec![0u64; word_len],
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline(always)]
    fn insert(&mut self, r: u16) {
        let w = (r >> 6) as usize;
        if w < self.words.len() {
            self.words[w] |= 1u64 << (r & 63);
        }
    }

    #[inline(always)]
    fn remove(&mut self, r: u16) {
        let w = (r >> 6) as usize;
        if w < self.words.len() {
            self.words[w] &= !(1u64 << (r & 63));
        }
    }

    #[inline(always)]
    fn contains(&self, r: u16) -> bool {
        let w = (r >> 6) as usize;
        w < self.words.len() && (self.words[w] & (1u64 << (r & 63))) != 0
    }

    #[inline(always)]
    fn or_from(&mut self, rhs: &Self) {
        for (a, &b) in self.words.iter_mut().zip(rhs.words.iter()) {
            *a |= b;
        }
    }
}

pub struct MirOptimizer;

impl MirOptimizer {
    /// Runs intraprocedural fixed-point optimization over a single function's MIR stream.
    pub fn optimize(mir: &[MirInst]) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, None, None, &mut [], &[])
    }

    /// Runs fixed-point optimization including IEEE-754 constant folding against `float_consts`.
    pub fn optimize_with_floats(mir: &[MirInst], float_consts: &mut Vec<u64>) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, Some(float_consts), None, &mut [], &[])
    }

    pub fn optimize_with_asms(mir: &[MirInst], float_consts: &mut Vec<u64>, inline_asms: &mut [MirAsmSpec]) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, Some(float_consts), Some(inline_asms), &mut [], &[])
    }

    pub fn optimize_with_pools(
        mir: &[MirInst],
        float_consts: &mut Vec<u64>,
        inline_asms: &mut [MirAsmSpec],
        call_args_pool: &mut [CallArgEntry],
        ptr_offsets: &[MirPtrOffsetSpec],
    ) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, Some(float_consts), Some(inline_asms), call_args_pool, ptr_offsets)
    }

    fn optimize_impl(
        mir: &[MirInst],
        mut float_consts: Option<&mut Vec<u64>>,
        mut inline_asms: Option<&mut [MirAsmSpec]>,
        call_args_pool: &mut [CallArgEntry],
        ptr_offsets: &[MirPtrOffsetSpec],
    ) -> (Vec<MirInst>, MirOptStats) {
        let mut stats = MirOptStats { raw_inst_count: mir.len(), ..Default::default() };
        let mut cur = mir.to_vec();
        let mut prev = Vec::with_capacity(mir.len() + 16);
        let mut scratch = Vec::with_capacity(mir.len() + 16);
        for _ in 0..8 {
            stats.passes_run += 1;
            prev.clear();
            prev.extend_from_slice(&cur);
            Self::pass_const_copy_algebraic_into(
                &cur,
                &mut scratch,
                inline_asms.as_deref(),
                call_args_pool,
                ptr_offsets,
                &mut stats,
            );
            std::mem::swap(&mut cur, &mut scratch);
            if let Some(fc) = float_consts.as_deref_mut() {
                cur = pass_float_const_fold(&cur, fc, &mut stats);
            }
            pass_local_cse_into(&cur, &mut scratch, call_args_pool, &mut stats);
            std::mem::swap(&mut cur, &mut scratch);
            pass_jump_threading_into(&cur, &mut scratch, &mut stats);
            std::mem::swap(&mut cur, &mut scratch);
            Self::pass_unreachable_and_labels_into(&cur, &mut scratch, &mut stats);
            std::mem::swap(&mut cur, &mut scratch);
            Self::pass_liveness_dce_into(
                &cur,
                &mut scratch,
                inline_asms.as_deref(),
                call_args_pool,
                &mut stats,
            );
            std::mem::swap(&mut cur, &mut scratch);
            if cur == prev {
                break;
            }
        }
        cur = pass_canonical_renumber_with_pools(&cur, inline_asms.as_deref_mut(), call_args_pool);
        stats.opt_inst_count = cur.len();
        (cur, stats)
    }

    pub fn pass_canonical_renumber(mir: &[MirInst]) -> Vec<MirInst> {
        pass_canonical_renumber(mir)
    }

    fn find_max_vreg(mir: &[MirInst], call_args_pool: &[CallArgEntry]) -> u16 {
        let mut max_r = 0u16;
        for &inst in mir {
            match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::SysCall { dst, .. } => max_r = max_r.max(dst),
                MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                    max_r = max_r.max(dst).max(src);
                }
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => {
                    max_r = max_r.max(dst).max(cond_reg).max(true_val).max(false_val);
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    max_r = max_r.max(dst).max(slice).max(index);
                }
                MirInst::BinOp { dst, lhs, rhs, .. } => {
                    max_r = max_r.max(dst).max(lhs).max(rhs);
                }
                MirInst::StackLoad { dst, index_reg, .. } => max_r = max_r.max(dst).max(index_reg),
                MirInst::StackStore { index_reg, src, .. } => max_r = max_r.max(index_reg).max(src),
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    max_r = max_r.max(dst);
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if !entry.is_ptr() {
                            max_r = max_r.max(entry.reg_or_slot);
                        }
                    }
                }
                MirInst::PrintInt { src, .. }
                | MirInst::Ret { src }
                | MirInst::JumpIfZero { cond_reg: src, .. } => max_r = max_r.max(src),
                MirInst::PtrOp(pop) => match pop {
                    MirPtrOp::AddrOfSlot {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::OffsetPtr {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::OffsetBytes {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                        max_r = max_r.max(index_reg);
                    }
                    MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | MirPtrOp::StackLoadBytes { dst, .. }
                    | MirPtrOp::PtrToInt { dst, .. } => {
                        max_r = max_r.max(dst);
                    }
                    MirPtrOp::StoreToPtrBytes { src, .. }
                    | MirPtrOp::StoreFloatToPtr { src, .. }
                    | MirPtrOp::StackStoreBytes { src, .. }
                    | MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        max_r = max_r.max(src);
                    }
                    _ => {}
                },
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        max_r = max_r.max(val_reg);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetUnchecked { dst, index_reg, .. }
                    | MirVecOp::GetSlotField { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        max_r = max_r.max(dst).max(index_reg);
                    }
                    MirVecOp::Set {
                        index_reg, val_reg, ..
                    }
                    | MirVecOp::SetUnchecked {
                        index_reg, val_reg, ..
                    }
                    | MirVecOp::SetSlotField {
                        index_reg,
                        src: val_reg,
                        ..
                    } => max_r = max_r.max(index_reg).max(val_reg),
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => max_r = max_r.max(index_reg),
                    MirVecOp::Init { .. }
                    | MirVecOp::InitStaticStr { .. }
                    | MirVecOp::PopOption { .. }
                    | MirVecOp::PushSlots { .. }
                    | MirVecOp::PrintDynStr { .. }
                    | MirVecOp::AllocZero { .. }
                    | MirVecOp::Free { .. } => {}
                },
                MirInst::FloatOp(fop) => max_r = max_r.max(float_op_max_vreg(fop)),
                other => max_r = max_r.max(wave_a3_max_vreg(other)),
            }
        }
        max_r
    }

    fn pass_const_copy_algebraic_into(
        mir: &[MirInst],
        out: &mut Vec<MirInst>,
        inline_asms: Option<&[MirAsmSpec]>,
        call_args_pool: &mut [CallArgEntry],
        ptr_offsets: &[MirPtrOffsetSpec],
        stats: &mut MirOptStats,
    ) {
        out.clear();
        if out.capacity() < mir.len() + 8 {
            out.reserve((mir.len() + 8) - out.capacity());
        }
        let max_r = Self::find_max_vreg(mir, call_args_pool);
        let reg_cap = (max_r as usize).saturating_add(64);
        let mut consts = FlatEpochTable::<i32>::with_capacity(reg_cap);
        let mut copies = FlatEpochTable::<u16>::with_capacity(reg_cap);
        let mut slot_regs = FlatEpochTable::<u16>::with_capacity(64);
        let mut slot_consts = FlatEpochTable::<i32>::with_capacity(64);
        let mut next_synth_reg = max_r.saturating_add(1);

        let invalidate = |r: u16,
                          c: &mut FlatEpochTable<i32>,
                          cp: &mut FlatEpochTable<u16>,
                          sr: &mut FlatEpochTable<u16>| {
            c.remove(r);
            cp.remove(r);
            cp.remove_if_val_eq(r);
            sr.remove_if_val_eq(r);
        };
        let invalidate_slot_range =
            |base: u16, len: u16, sr: &mut FlatEpochTable<u16>, sc: &mut FlatEpochTable<i32>| {
                sr.remove_range(base, len);
                sc.remove_range(base, len);
            };
        let resolve = |mut r: u16, cp: &FlatEpochTable<u16>| -> u16 {
            let mut hops = 0;
            while let Some(s) = cp.get(r) {
                if s == r || hops >= 16 {
                    break;
                }
                r = s;
                hops += 1;
            }
            r
        };

        for &inst in mir {
            match inst {
                MirInst::Label(l) => {
                    consts.clear();
                    copies.clear();
                    slot_regs.clear();
                    slot_consts.clear();
                    out.push(MirInst::Label(l));
                }
                MirInst::Jump(l) => {
                    consts.clear();
                    copies.clear();
                    slot_regs.clear();
                    slot_consts.clear();
                    out.push(MirInst::Jump(l));
                }
                MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::LoadImm64 { dst, .. }
                | MirInst::LoadParam64 { dst, .. } => {
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(inst);
                }
                MirInst::SliceLen { dst, src } => {
                    let s = resolve(src, &copies);
                    if s != src {
                        stats.copies_propagated += 1;
                    }
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::SliceLen { dst, src: s });
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    let s = resolve(slice, &copies);
                    let idx = resolve(index, &copies);
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::SliceLoadByte {
                        dst,
                        slice: s,
                        index: idx,
                    });
                }
                MirInst::LoadImm { dst, imm } => {
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    consts.insert(dst, imm);
                    out.push(MirInst::LoadImm { dst, imm });
                }
                MirInst::MoveReg { dst, src } => {
                    let s = resolve(src, &copies);
                    if s != src {
                        stats.copies_propagated += 1;
                    }
                    if dst == s {
                        stats.dead_insts_removed += 1;
                        continue;
                    }
                    if let Some(imm) = consts.get(s) {
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        consts.insert(dst, imm);
                        stats.constants_folded += 1;
                        out.push(MirInst::LoadImm { dst, imm });
                    } else {
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        copies.insert(dst, s);
                        out.push(MirInst::MoveReg { dst, src: s });
                    }
                }
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => {
                    let c = resolve(cond_reg, &copies);
                    let t = resolve(true_val, &copies);
                    let f = resolve(false_val, &copies);
                    if c != cond_reg {
                        stats.copies_propagated += 1;
                    }
                    if t != true_val {
                        stats.copies_propagated += 1;
                    }
                    if f != false_val {
                        stats.copies_propagated += 1;
                    }
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::Select {
                        dst,
                        cond_reg: c,
                        true_val: t,
                        false_val: f,
                    });
                }
                MirInst::BinOp { op, dst, lhs, rhs } => {
                    let l = resolve(lhs, &copies);
                    let r = resolve(rhs, &copies);
                    if l != lhs {
                        stats.copies_propagated += 1;
                    }
                    if r != rhs {
                        stats.copies_propagated += 1;
                    }
                    let cl = consts.get(l);
                    let cr = consts.get(r);
                    if let (Some(lv), Some(rv)) = (cl, cr) {
                        let v = MirVm::eval_binop(op, lv, rv);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        consts.insert(dst, v);
                        stats.constants_folded += 1;
                        out.push(MirInst::LoadImm { dst, imm: v });
                        continue;
                    }

                    // Power-of-two multiplication strength reduction: `x * 2^k -> x << k`
                    if op == BinaryOp::Mul && next_synth_reg < 65_000 {
                        if let Some(cval) = cr.filter(|&v| v > 1 && (v as u32).is_power_of_two()) {
                            let shift = (cval as u32).trailing_zeros() as i32;
                            let sreg = next_synth_reg;
                            next_synth_reg += 1;
                            consts.insert(sreg, shift);
                            out.push(MirInst::LoadImm {
                                dst: sreg,
                                imm: shift,
                            });
                            invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                            out.push(MirInst::BinOp {
                                op: BinaryOp::Shl,
                                dst,
                                lhs: l,
                                rhs: sreg,
                            });
                            stats.algebraic_simplified += 1;
                            continue;
                        }
                        if let Some(cval) = cl.filter(|&v| v > 1 && (v as u32).is_power_of_two()) {
                            let shift = (cval as u32).trailing_zeros() as i32;
                            let sreg = next_synth_reg;
                            next_synth_reg += 1;
                            consts.insert(sreg, shift);
                            out.push(MirInst::LoadImm {
                                dst: sreg,
                                imm: shift,
                            });
                            invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                            out.push(MirInst::BinOp {
                                op: BinaryOp::Shl,
                                dst,
                                lhs: r,
                                rhs: sreg,
                            });
                            stats.algebraic_simplified += 1;
                            continue;
                        }
                    }

                    let simp = match (op, cl, cr) {
                        (BinaryOp::Add, _, Some(0))
                        | (BinaryOp::Sub, _, Some(0))
                        | (BinaryOp::BitOr, _, Some(0))
                        | (BinaryOp::BitXor, _, Some(0))
                        | (BinaryOp::BitAnd, _, Some(-1))
                        | (BinaryOp::Shl, _, Some(0))
                        | (BinaryOp::Shr, _, Some(0))
                        | (BinaryOp::UShr, _, Some(0)) => Some(MirInst::MoveReg { dst, src: l }),
                        (BinaryOp::Add, Some(0), _)
                        | (BinaryOp::BitOr, Some(0), _)
                        | (BinaryOp::BitXor, Some(0), _)
                        | (BinaryOp::BitAnd, Some(-1), _) => Some(MirInst::MoveReg { dst, src: r }),
                        (BinaryOp::Mul, _, Some(1))
                        | (BinaryOp::Div, _, Some(1))
                        | (BinaryOp::UDiv, _, Some(1)) => {
                            Some(MirInst::MoveReg { dst, src: l })
                        }
                        (BinaryOp::Mul, Some(1), _) => Some(MirInst::MoveReg { dst, src: r }),
                        (BinaryOp::Mul, _, Some(0))
                        | (BinaryOp::Mul, Some(0), _)
                        | (BinaryOp::BitAnd, _, Some(0))
                        | (BinaryOp::BitAnd, Some(0), _)
                        | (BinaryOp::Rem, _, Some(1))
                        | (BinaryOp::URem, _, Some(1)) => Some(MirInst::LoadImm { dst, imm: 0 }),
                        (BinaryOp::BitOr, _, Some(-1)) | (BinaryOp::BitOr, Some(-1), _) => {
                            Some(MirInst::LoadImm { dst, imm: -1 })
                        }
                        (BinaryOp::Sub, _, _) | (BinaryOp::BitXor, _, _) if l == r => {
                            Some(MirInst::LoadImm { dst, imm: 0 })
                        }
                        (BinaryOp::BitAnd, _, _) | (BinaryOp::BitOr, _, _) if l == r => {
                            Some(MirInst::MoveReg { dst, src: l })
                        }
                        (BinaryOp::Eq, _, _)
                        | (BinaryOp::Le, _, _)
                        | (BinaryOp::Ge, _, _)
                        | (BinaryOp::ULe, _, _)
                        | (BinaryOp::UGe, _, _)
                            if l == r =>
                        {
                            Some(MirInst::LoadImm { dst, imm: 1 })
                        }
                        (BinaryOp::Ne, _, _)
                        | (BinaryOp::Lt, _, _)
                        | (BinaryOp::Gt, _, _)
                        | (BinaryOp::ULt, _, _)
                        | (BinaryOp::UGt, _, _)
                            if l == r =>
                        {
                            Some(MirInst::LoadImm { dst, imm: 0 })
                        }
                        _ => None,
                    };
                    if let Some(ni) = simp {
                        stats.algebraic_simplified += 1;
                        match ni {
                            MirInst::LoadImm { dst: d, imm } => {
                                invalidate(d, &mut consts, &mut copies, &mut slot_regs);
                                consts.insert(d, imm);
                                out.push(ni);
                            }
                            MirInst::MoveReg { dst: d, src: s } => {
                                if d != s {
                                    invalidate(d, &mut consts, &mut copies, &mut slot_regs);
                                    copies.insert(d, s);
                                    out.push(ni);
                                } else {
                                    stats.dead_insts_removed += 1;
                                }
                            }
                            _ => out.push(ni),
                        }
                    } else {
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::BinOp {
                            op,
                            dst,
                            lhs: l,
                            rhs: r,
                        });
                    }
                }
                MirInst::StackLoad {
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                } => {
                    if !has_index {
                        if let Some(imm) = slot_consts.get(base_slot) {
                            invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                            consts.insert(dst, imm);
                            slot_regs.insert(base_slot, dst);
                            stats.constants_folded += 1;
                            out.push(MirInst::LoadImm { dst, imm });
                            continue;
                        }
                        if let Some(cached_r) = slot_regs.get(base_slot) {
                            let resolved_r = resolve(cached_r, &copies);
                            if dst == resolved_r {
                                stats.dead_insts_removed += 1;
                                continue;
                            }
                            invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                            copies.insert(dst, resolved_r);
                            slot_regs.insert(base_slot, resolved_r);
                            stats.copies_propagated += 1;
                            out.push(MirInst::MoveReg {
                                dst,
                                src: resolved_r,
                            });
                            continue;
                        }
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        slot_regs.insert(base_slot, dst);
                        out.push(MirInst::StackLoad {
                            dst,
                            base_slot,
                            index_reg: 0,
                            has_index: false,
                        });
                    } else {
                        let ir = resolve(index_reg, &copies);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::StackLoad {
                            dst,
                            base_slot,
                            index_reg: ir,
                            has_index: true,
                        });
                    }
                }
                MirInst::StackStore {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => {
                    let sr = resolve(src, &copies);
                    if sr != src {
                        stats.copies_propagated += 1;
                    }
                    if !has_index {
                        slot_regs.insert(base_slot, sr);
                        if let Some(imm) = consts.get(sr) {
                            slot_consts.insert(base_slot, imm);
                        } else {
                            slot_consts.remove(base_slot);
                        }
                        out.push(MirInst::StackStore {
                            base_slot,
                            index_reg: 0,
                            has_index: false,
                            src: sr,
                        });
                    } else {
                        let ir = resolve(index_reg, &copies);
                        slot_regs.clear();
                        slot_consts.clear();
                        out.push(MirInst::StackStore {
                            base_slot,
                            index_reg: ir,
                            has_index: true,
                            src: sr,
                        });
                    }
                }
                MirInst::Call {
                    dst,
                    callee_idx,
                    arg_start,
                    arg_count,
                    ret_flags,
                } => {
                    for entry in call_args_slice_mut(call_args_pool, arg_start, arg_count) {
                        entry.rewrite_vreg(|r| resolve(r, &copies));
                    }
                    slot_regs.clear();
                    slot_consts.clear();
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::Call {
                        dst,
                        callee_idx,
                        arg_start,
                        arg_count,
                        ret_flags,
                    });
                }
                MirInst::PtrOp(mut pop) => {
                    match &mut pop {
                        MirPtrOp::LoadParamPtr { ptr_slot, .. } => {
                            invalidate_slot_range(*ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        MirPtrOp::CopyFromPtr {
                            dst_slot,
                            slot_count,
                            ..
                        } => {
                            invalidate_slot_range(
                                *dst_slot,
                                (*slot_count).max(1),
                                &mut slot_regs,
                                &mut slot_consts,
                            );
                        }
                        MirPtrOp::CopyToPtr { .. } => {
                            slot_regs.clear();
                            slot_consts.clear();
                        }
                        MirPtrOp::AddrOfSlot {
                            ptr_slot,
                            index_reg,
                            has_index,
                            ..
                        } => {
                            if *has_index {
                                *index_reg = resolve(*index_reg, &copies);
                            }
                            invalidate_slot_range(*ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        MirPtrOp::OffsetPtr {
                            dst_ptr_slot,
                            index_reg,
                            has_index,
                            ..
                        } => {
                            if *has_index {
                                *index_reg = resolve(*index_reg, &copies);
                            }
                            invalidate_slot_range(
                                *dst_ptr_slot,
                                2,
                                &mut slot_regs,
                                &mut slot_consts,
                            );
                        }
                        MirPtrOp::AddrOfVecElem {
                            ptr_slot,
                            index_reg,
                            ..
                        } => {
                            *index_reg = resolve(*index_reg, &copies);
                            invalidate_slot_range(*ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        MirPtrOp::OffsetBytes {
                            spec_idx,
                            index_reg,
                            has_index,
                        } => {
                            if *has_index {
                                *index_reg = resolve(*index_reg, &copies);
                            }
                            if let Some(spec) = ptr_offsets.get(*spec_idx as usize) {
                                invalidate_slot_range(
                                    spec.dst_ptr_slot,
                                    2,
                                    &mut slot_regs,
                                    &mut slot_consts,
                                );
                            } else {
                                slot_regs.clear();
                                slot_consts.clear();
                            }
                        }
                        MirPtrOp::PtrFromInt {
                            dst_ptr_slot,
                            addr_reg,
                        } => {
                            *addr_reg = resolve(*addr_reg, &copies);
                            invalidate_slot_range(*dst_ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        MirPtrOp::CopyPtrSlot { dst_ptr_slot, .. } => {
                            invalidate_slot_range(*dst_ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                        | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                        | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                        | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                            invalidate(*dst, &mut consts, &mut copies, &mut slot_regs);
                        }
                        crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                        | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. } => {
                            *src = resolve(*src, &copies);
                            slot_regs.clear();
                            slot_consts.clear();
                        }
                        crate::mir::MirPtrOp::StackStoreBytes {
                            base_slot, byte_offset, src, width_bytes,
                        } => {
                            *src = resolve(*src, &copies);
                            let s0 = base_slot.saturating_add((*byte_offset / 4) as u16);
                            let eb = byte_offset.saturating_add((*width_bytes as u32).max(1));
                            let s1 = base_slot.saturating_add(eb.div_ceil(4) as u16);
                            invalidate_slot_range(s0, s1.saturating_sub(s0).max(1), &mut slot_regs, &mut slot_consts);
                        }
                    }
                    out.push(MirInst::PtrOp(pop));
                }
                MirInst::SysCall { dst, mut op } => {
                    match &mut op {
                        SysIntrinsic::FsReadByte { index_reg, .. } => {
                            *index_reg = resolve(*index_reg, &copies);
                        }
                        SysIntrinsic::OsAllocPage { size_reg } => {
                            *size_reg = resolve(*size_reg, &copies);
                        }
                        SysIntrinsic::CliArgAt { idx_reg, .. } => {
                            *idx_reg = resolve(*idx_reg, &copies);
                        }
                        _ => {}
                    }
                    slot_regs.clear();
                    slot_consts.clear();
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::SysCall { dst, op });
                }
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Init { base_slot }
                    | MirVecOp::InitStaticStr { base_slot, .. }
                    | MirVecOp::PushSlots { base_slot, .. }
                    | MirVecOp::AllocZero { base_slot, .. }
                    | MirVecOp::Free { base_slot, .. } => {
                        invalidate_slot_range(base_slot, 4, &mut slot_regs, &mut slot_consts);
                        out.push(inst);
                    }
                    MirVecOp::PopOption {
                        base_slot,
                        dst_opt_slot,
                    } => {
                        invalidate_slot_range(base_slot, 4, &mut slot_regs, &mut slot_consts);
                        invalidate_slot_range(dst_opt_slot, 2, &mut slot_regs, &mut slot_consts);
                        out.push(inst);
                    }
                    MirVecOp::PrintDynStr { .. } => out.push(inst),
                    MirVecOp::Push { base_slot, val_reg } => {
                        invalidate_slot_range(base_slot, 4, &mut slot_regs, &mut slot_consts);
                        out.push(MirInst::VecOp(MirVecOp::Push {
                            base_slot,
                            val_reg: resolve(val_reg, &copies),
                        }));
                    }
                    MirVecOp::PushByte { base_slot, byte_reg } => {
                        invalidate_slot_range(base_slot, 4, &mut slot_regs, &mut slot_consts);
                        out.push(MirInst::VecOp(MirVecOp::PushByte {
                            base_slot,
                            byte_reg: resolve(byte_reg, &copies),
                        }));
                    }
                    MirVecOp::Get {
                        dst,
                        base_slot,
                        index_reg,
                    } => {
                        let ir = resolve(index_reg, &copies);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::VecOp(MirVecOp::Get {
                            dst,
                            base_slot,
                            index_reg: ir,
                        }));
                    }
                    MirVecOp::GetUnchecked {
                        dst,
                        base_slot,
                        index_reg,
                    } => {
                        let ir = resolve(index_reg, &copies);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::VecOp(MirVecOp::GetUnchecked {
                            dst,
                            base_slot,
                            index_reg: ir,
                        }));
                    }
                    MirVecOp::GetSlotField {
                        dst,
                        base_slot,
                        index_reg,
                        stride_slots,
                        field_offset_slots,
                    } => {
                        let ir = resolve(index_reg, &copies);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::VecOp(MirVecOp::GetSlotField {
                            dst,
                            base_slot,
                            index_reg: ir,
                            stride_slots,
                            field_offset_slots,
                        }));
                    }
                    MirVecOp::GetByte {
                        dst,
                        base_slot,
                        index_reg,
                    } => {
                        let ir = resolve(index_reg, &copies);
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                        out.push(MirInst::VecOp(MirVecOp::GetByte {
                            dst,
                            base_slot,
                            index_reg: ir,
                        }));
                    }
                    MirVecOp::Set {
                        base_slot,
                        index_reg,
                        val_reg,
                    } => {
                        out.push(MirInst::VecOp(MirVecOp::Set {
                            base_slot,
                            index_reg: resolve(index_reg, &copies),
                            val_reg: resolve(val_reg, &copies),
                        }));
                    }
                    MirVecOp::SetUnchecked {
                        base_slot,
                        index_reg,
                        val_reg,
                    } => {
                        out.push(MirInst::VecOp(MirVecOp::SetUnchecked {
                            base_slot,
                            index_reg: resolve(index_reg, &copies),
                            val_reg: resolve(val_reg, &copies),
                        }));
                    }
                    MirVecOp::SetSlotField {
                        base_slot,
                        index_reg,
                        src,
                        stride_slots,
                        field_offset_slots,
                    } => {
                        out.push(MirInst::VecOp(MirVecOp::SetSlotField {
                            base_slot,
                            index_reg: resolve(index_reg, &copies),
                            src: resolve(src, &copies),
                            stride_slots,
                            field_offset_slots,
                        }));
                    }
                    MirVecOp::GetSlots {
                        dst_slot,
                        base_slot,
                        index_reg,
                        stride_slots,
                    } => {
                        let ir = resolve(index_reg, &copies);
                        invalidate_slot_range(
                            dst_slot,
                            stride_slots.max(1),
                            &mut slot_regs,
                            &mut slot_consts,
                        );
                        out.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot,
                            base_slot,
                            index_reg: ir,
                            stride_slots,
                        }));
                    }
                    MirVecOp::SetSlots {
                        base_slot,
                        index_reg,
                        src_slot,
                        stride_slots,
                    } => {
                        out.push(MirInst::VecOp(MirVecOp::SetSlots {
                            base_slot,
                            index_reg: resolve(index_reg, &copies),
                            src_slot,
                            stride_slots,
                        }));
                    }
                },
                MirInst::PrintInt { src, newline } => {
                    out.push(MirInst::PrintInt {
                        src: resolve(src, &copies),
                        newline,
                    });
                }
                MirInst::PrintStr { str_idx, newline } => {
                    out.push(MirInst::PrintStr { str_idx, newline });
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => {
                    let c = resolve(cond_reg, &copies);
                    if let Some(v) = consts.get(c) {
                        stats.branches_folded += 1;
                        if v == 0 {
                            consts.clear();
                            copies.clear();
                            slot_regs.clear();
                            slot_consts.clear();
                            out.push(MirInst::Jump(target_label));
                        } else {
                            stats.dead_insts_removed += 1;
                        }
                    } else {
                        out.push(MirInst::JumpIfZero {
                            cond_reg: c,
                            target_label,
                        });
                    }
                }
                MirInst::Ret { src } => {
                    let s = resolve(src, &copies);
                    out.push(MirInst::Ret { src: s });
                    consts.clear();
                    copies.clear();
                    slot_regs.clear();
                    slot_consts.clear();
                }
                MirInst::FloatOp(fop) => {
                    let rewritten = rewrite_float_op_gp_uses(fop, &mut |r| resolve(r, &copies));
                    if let Some(dst) = float_op_gp_dst(rewritten) {
                        invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    }
                    out.push(MirInst::FloatOp(rewritten));
                }
                MirInst::BinOp64 { .. } | MirInst::IntCvt { .. } | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. } | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_) | MirInst::InlineAsm { .. } => {
                    let rewritten = rewrite_a3_inst_uses(inst, &mut |r| resolve(r, &copies));
                    let (clr_cc, clr_mem) = wave_a3_barrier_flags(rewritten, inline_asms);
                    if clr_cc { consts.clear(); copies.clear(); }
                    if clr_mem { slot_regs.clear(); slot_consts.clear(); }
                    for d in super::a3_opt::wave_a3_defs_uses(rewritten).0.into_iter().flatten() {
                        invalidate(d, &mut consts, &mut copies, &mut slot_regs);
                    }
                    if let MirInst::InlineAsm { spec_idx } = rewritten {
                        for d in inline_asm_out_vregs(spec_idx, inline_asms) { invalidate(d, &mut consts, &mut copies, &mut slot_regs); }
                    }
                    out.push(rewritten);
                }
            }
        }
    }

    fn pass_unreachable_and_labels_into(
        mir: &[MirInst],
        out: &mut Vec<MirInst>,
        stats: &mut MirOptStats,
    ) {
        let mut reach = Vec::with_capacity(mir.len());
        let mut dead = false;
        for &inst in mir {
            if let MirInst::Label(_) = inst {
                dead = false;
                reach.push(inst);
                continue;
            }
            if dead {
                stats.dead_insts_removed += 1;
                continue;
            }
            reach.push(inst);
            if matches!(inst, MirInst::Ret { .. } | MirInst::Jump(_)) {
                dead = true;
            }
        }
        let mut refs = HashSet::new();
        for &inst in &reach {
            match inst {
                MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                    refs.insert(l);
                }
                _ => {}
            }
        }
        out.clear();
        if out.capacity() < reach.len() {
            out.reserve(reach.len() - out.capacity());
        }
        for (i, &inst) in reach.iter().enumerate() {
            match inst {
                MirInst::Label(l) if !refs.contains(&l) => stats.dead_insts_removed += 1,
                MirInst::Jump(l)
                    if matches!(reach.get(i + 1), Some(MirInst::Label(nl)) if *nl == l) =>
                {
                    stats.branches_folded += 1;
                    stats.dead_insts_removed += 1;
                }
                _ => out.push(inst),
            }
        }
    }

    fn pass_liveness_dce_into(
        mir: &[MirInst],
        out: &mut Vec<MirInst>,
        inline_asms: Option<&[MirAsmSpec]>,
        call_args_pool: &[CallArgEntry],
        stats: &mut MirOptStats,
    ) {
        let opaque_asm = inline_asms.is_none() && mir.iter().any(|i| matches!(i, MirInst::InlineAsm { .. }));
        let n = mir.len();
        out.clear();
        if n == 0 {
            return;
        }
        let mut max_lbl = 0u16;
        for &inst in mir {
            match inst {
                MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                    max_lbl = max_lbl.max(l);
                }
                _ => {}
            }
        }
        let mut lbl_idx = vec![usize::MAX; max_lbl as usize + 1];
        for (i, &inst) in mir.iter().enumerate() {
            if let MirInst::Label(l) = inst {
                lbl_idx[l as usize] = i;
            }
        }
        let word_len = (Self::find_max_vreg(mir, call_args_pool) as usize / 64) + 1;
        let mut live_in = vec![RegBitSet::new(word_len); n];
        let mut live_out = vec![RegBitSet::new(word_len); n];
        let mut om = RegBitSet::new(word_len);
        let mut im = RegBitSet::new(word_len);

        loop {
            let mut changed = false;
            for i in (0..n).rev() {
                om.clear();
                match mir[i] {
                    MirInst::Ret { .. } => {}
                    MirInst::Jump(l) => {
                        let t = lbl_idx[l as usize];
                        if t != usize::MAX {
                            om.or_from(&live_in[t]);
                        }
                    }
                    MirInst::JumpIfZero { target_label, .. } => {
                        let t = lbl_idx[target_label as usize];
                        if t != usize::MAX {
                            om.or_from(&live_in[t]);
                        }
                        if i + 1 < n {
                            om.or_from(&live_in[i + 1]);
                        }
                    }
                    _ => {
                        if i + 1 < n {
                            om.or_from(&live_in[i + 1]);
                        }
                    }
                }

                im.words.copy_from_slice(&om.words);
                match mir[i] {
                    MirInst::LoadImm { dst, .. }
                    | MirInst::LoadParam { dst, .. }
                    | MirInst::LoadByteSlice { dst, .. } => im.remove(dst),
                    MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                        im.remove(dst);
                        im.insert(src);
                    }
                    MirInst::Select {
                        dst,
                        cond_reg,
                        true_val,
                        false_val,
                    } => {
                        im.remove(dst);
                        im.insert(cond_reg);
                        im.insert(true_val);
                        im.insert(false_val);
                    }
                    MirInst::SliceLoadByte { dst, slice, index } => {
                        im.remove(dst);
                        im.insert(slice);
                        im.insert(index);
                    }
                    MirInst::BinOp { dst, lhs, rhs, .. } => {
                        im.remove(dst);
                        im.insert(lhs);
                        im.insert(rhs);
                    }
                    MirInst::StackLoad {
                        dst,
                        index_reg,
                        has_index,
                        ..
                    } => {
                        im.remove(dst);
                        if has_index {
                            im.insert(index_reg);
                        }
                    }
                    MirInst::StackStore {
                        index_reg,
                        has_index,
                        src,
                        ..
                    } => {
                        if has_index {
                            im.insert(index_reg);
                        }
                        im.insert(src);
                    }
                    MirInst::Call {
                        dst,
                        arg_start,
                        arg_count,
                        ..
                    } => {
                        im.remove(dst);
                        for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                            if !entry.is_ptr() {
                                im.insert(entry.reg_or_slot);
                            }
                        }
                    }
                    MirInst::PtrOp(pop) => match pop {
                        crate::mir::MirPtrOp::AddrOfSlot {
                            index_reg,
                            has_index: true,
                            ..
                        }
                        | crate::mir::MirPtrOp::OffsetPtr {
                            index_reg,
                            has_index: true,
                            ..
                        }
                        | crate::mir::MirPtrOp::OffsetBytes {
                            index_reg,
                            has_index: true,
                            ..
                        }
                        | crate::mir::MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                            im.insert(index_reg);
                        }
                        crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                        | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                        | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                        | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                            im.remove(dst);
                        }
                        crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                        | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                        | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                        | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                            im.insert(src);
                        }
                        _ => {}
                    },
                    MirInst::SysCall { dst, op } => {
                        im.remove(dst);
                        match op {
                            SysIntrinsic::FsReadByte { index_reg, .. } => im.insert(index_reg),
                            SysIntrinsic::OsAllocPage { size_reg } => im.insert(size_reg),
                            SysIntrinsic::CliArgAt { idx_reg, .. } => im.insert(idx_reg),
                            _ => {}
                        }
                    }
                    MirInst::VecOp(vop) => match vop {
                        MirVecOp::Init { .. }
                        | MirVecOp::InitStaticStr { .. }
                        | MirVecOp::PopOption { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PrintDynStr { .. }
                        | MirVecOp::AllocZero { .. }
                        | MirVecOp::Free { .. } => {}
                        MirVecOp::Push { val_reg, .. }
                        | MirVecOp::PushByte { byte_reg: val_reg, .. } => im.insert(val_reg),
                        MirVecOp::Get { dst, index_reg, .. }
                        | MirVecOp::GetUnchecked { dst, index_reg, .. }
                        | MirVecOp::GetSlotField { dst, index_reg, .. }
                        | MirVecOp::GetByte { dst, index_reg, .. } => {
                            im.remove(dst);
                            im.insert(index_reg);
                        }
                        MirVecOp::Set {
                            index_reg, val_reg, ..
                        }
                        | MirVecOp::SetUnchecked {
                            index_reg, val_reg, ..
                        }
                        | MirVecOp::SetSlotField {
                            index_reg,
                            src: val_reg,
                            ..
                        } => {
                            im.insert(index_reg);
                            im.insert(val_reg);
                        }
                        MirVecOp::GetSlots { index_reg, .. }
                        | MirVecOp::SetSlots { index_reg, .. } => {
                            im.insert(index_reg);
                        }
                    },
                    MirInst::PrintInt { src, .. } => im.insert(src),
                    MirInst::PrintStr { .. }
                    | MirInst::Label(_)
                    | MirInst::Jump(_) => {}
                    MirInst::FloatOp(fop) => {
                        if let Some(dst) = float_op_dst(fop) {
                            im.remove(dst);
                        }
                        let (u1, u2) = float_op_uses(fop);
                        if let Some(r1) = u1 {
                            im.insert(r1);
                        }
                        if let Some(r2) = u2 {
                            im.insert(r2);
                        }
                    }
                    MirInst::JumpIfZero { cond_reg, .. } => im.insert(cond_reg),
                    MirInst::Ret { src } => im.insert(src),
                    MirInst::InlineAsm { spec_idx } => {
                        for d in inline_asm_out_vregs(spec_idx, inline_asms) { im.remove(d); }
                        for u in inline_asm_in_vregs(spec_idx, inline_asms) { im.insert(u); }
                    }
                    other => {
                        let (defs, uses) = super::a3_opt::wave_a3_defs_uses(other);
                        for d in defs.into_iter().flatten() { im.remove(d); }
                        for u in uses.into_iter().flatten() { im.insert(u); }
                    }
                }

                if om != live_out[i] || im != live_in[i] {
                    live_out[i].words.copy_from_slice(&om.words);
                    live_in[i].words.copy_from_slice(&im.words);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        if out.capacity() < n {
            out.reserve(n - out.capacity());
        }
        for (i, &inst) in mir.iter().enumerate() {
            let dead = match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::SliceLen { dst, .. }
                | MirInst::SliceLoadByte { dst, .. }
                | MirInst::MoveReg { dst, .. }
                | MirInst::Select { dst, .. }
                | MirInst::BinOp { dst, .. }
                | MirInst::VecOp(
                    MirVecOp::Get { dst, .. }
                    | MirVecOp::GetUnchecked { dst, .. }
                    | MirVecOp::GetSlotField { dst, .. }
                    | MirVecOp::GetByte { dst, .. },
                )
                | MirInst::StackLoad { dst, .. } => !opaque_asm && !live_out[i].contains(dst),
                MirInst::LoadImm64 { dst, .. }
                | MirInst::LoadParam64 { dst, .. }
                | MirInst::BinOp64 { dst, .. }
                | MirInst::IntCvt { dst, .. }
                | MirInst::StackLoad64 { dst, .. } => !opaque_asm && !live_out[i].contains(dst),
                MirInst::FloatOp(fop) => {
                    !float_op_has_side_effect(fop)
                        && float_op_dst(fop).is_some_and(|dst| !live_out[i].contains(dst))
                }
                _ => false,
            };
            if dead {
                stats.dead_insts_removed += 1;
            } else {
                out.push(inst);
            }
        }
    }
}
