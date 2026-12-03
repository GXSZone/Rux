//! # DP4 `mir::opt` — Fixed-Point MIR Super-Optimizer
//!
//! Performs constant folding & propagation, bitwise/arithmetic algebraic simplification,
//! power-of-two strength reduction (`x * 2^k -> x << k`), jump threading across short-circuit
//! boolean joins, unreachable block pruning, and dynamic `u16` backward-liveness DCE.

use crate::core::BinaryOp;
use super::a3_opt::{inline_asm_in_vregs, inline_asm_out_vregs, rewrite_a3_inst_uses, wave_a3_barrier_flags, wave_a3_max_vreg};
use super::float_fold::{
    float_op_dst, float_op_gp_dst, float_op_has_side_effect, float_op_max_vreg, float_op_uses,
    pass_float_const_fold, rewrite_float_op_gp_uses,
};
use super::passes::{pass_canonical_renumber, pass_canonical_renumber_with_asms, pass_jump_threading, pass_local_cse};
use crate::mir::vm::MirVm;
pub use crate::mir::MirOptStats;
use crate::mir::{MirAsmSpec, MirInst, MirVecOp, SysIntrinsic, MAX_CALL_ARGS};
use std::collections::{HashMap, HashSet};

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
        Self::optimize_impl(mir, None, None)
    }

    /// Runs fixed-point optimization including IEEE-754 constant folding against `float_consts`.
    pub fn optimize_with_floats(mir: &[MirInst], float_consts: &mut Vec<u64>) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, Some(float_consts), None)
    }

    pub fn optimize_with_asms(mir: &[MirInst], float_consts: &mut Vec<u64>, inline_asms: &mut [MirAsmSpec]) -> (Vec<MirInst>, MirOptStats) {
        Self::optimize_impl(mir, Some(float_consts), Some(inline_asms))
    }

    fn optimize_impl(mir: &[MirInst], mut float_consts: Option<&mut Vec<u64>>, inline_asms: Option<&mut [MirAsmSpec]>) -> (Vec<MirInst>, MirOptStats) {
        let mut stats = MirOptStats { raw_inst_count: mir.len(), ..Default::default() };
        let mut cur = mir.to_vec();
        for _ in 0..8 {
            stats.passes_run += 1;
            let prev = cur.clone();
            cur = Self::pass_const_copy_algebraic(&cur, inline_asms.as_deref(), &mut stats);
            if let Some(fc) = float_consts.as_deref_mut() {
                cur = pass_float_const_fold(&cur, fc, &mut stats);
            }
            cur = pass_local_cse(&cur, &mut stats);
            cur = pass_jump_threading(&cur, &mut stats);
            cur = Self::pass_unreachable_and_labels(&cur, &mut stats);
            cur = Self::pass_liveness_dce(&cur, inline_asms.as_deref(), &mut stats);
            if cur == prev {
                break;
            }
        }
        cur = pass_canonical_renumber_with_asms(&cur, inline_asms);
        stats.opt_inst_count = cur.len();
        (cur, stats)
    }

    pub fn pass_canonical_renumber(mir: &[MirInst]) -> Vec<MirInst> {
        pass_canonical_renumber(mir)
    }

    fn find_max_vreg(mir: &[MirInst]) -> u16 {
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
                    args,
                    arg_count,
                    ptr_arg_mask,
                    ..
                } => {
                    max_r = max_r.max(dst);
                    for (idx, &a) in args
                        .iter()
                        .take((arg_count as usize).min(MAX_CALL_ARGS))
                        .enumerate()
                    {
                        if (ptr_arg_mask & (1u16 << idx)) == 0 {
                            max_r = max_r.max(a);
                        }
                    }
                }
                MirInst::PrintInt { src, .. }
                | MirInst::Ret { src }
                | MirInst::JumpIfZero { cond_reg: src, .. } => max_r = max_r.max(src),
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
                        max_r = max_r.max(index_reg);
                    }
                    crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                    | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                        max_r = max_r.max(dst);
                    }
                    crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                    | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                    | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                    | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        max_r = max_r.max(src);
                    }
                    _ => {}
                },
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        max_r = max_r.max(val_reg);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        max_r = max_r.max(dst).max(index_reg);
                    }
                    MirVecOp::Set {
                        index_reg, val_reg, ..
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

    fn pass_const_copy_algebraic(mir: &[MirInst], inline_asms: Option<&[MirAsmSpec]>, stats: &mut MirOptStats) -> Vec<MirInst> {
        let mut out = Vec::with_capacity(mir.len() + 8);
        let mut consts: HashMap<u16, i32> = HashMap::new();
        let mut copies: HashMap<u16, u16> = HashMap::new();
        let mut slot_regs: HashMap<u16, u16> = HashMap::new();
        let mut slot_consts: HashMap<u16, i32> = HashMap::new();
        let mut next_synth_reg = Self::find_max_vreg(mir).saturating_add(1);

        let invalidate = |r: u16,
                          c: &mut HashMap<u16, i32>,
                          cp: &mut HashMap<u16, u16>,
                          sr: &mut HashMap<u16, u16>| {
            c.remove(&r);
            cp.remove(&r);
            cp.retain(|_, &mut s| s != r);
            sr.retain(|_, &mut reg| reg != r);
        };
        let invalidate_slot_range =
            |base: u16, len: u16, sr: &mut HashMap<u16, u16>, sc: &mut HashMap<u16, i32>| {
                let end = base.saturating_add(len);
                sr.retain(|&slot, _| slot < base || slot >= end);
                sc.retain(|&slot, _| slot < base || slot >= end);
            };
        let resolve = |mut r: u16, cp: &HashMap<u16, u16>| -> u16 {
            let mut hops = 0;
            while let Some(&s) = cp.get(&r) {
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
                    if let Some(&imm) = consts.get(&s) {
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
                MirInst::BinOp { op, dst, lhs, rhs } => {
                    let l = resolve(lhs, &copies);
                    let r = resolve(rhs, &copies);
                    if l != lhs {
                        stats.copies_propagated += 1;
                    }
                    if r != rhs {
                        stats.copies_propagated += 1;
                    }
                    let cl = consts.get(&l).copied();
                    let cr = consts.get(&r).copied();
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
                        if let Some(imm) = slot_consts.get(&base_slot).copied() {
                            invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                            consts.insert(dst, imm);
                            slot_regs.insert(base_slot, dst);
                            stats.constants_folded += 1;
                            out.push(MirInst::LoadImm { dst, imm });
                            continue;
                        }
                        if let Some(cached_r) = slot_regs.get(&base_slot).copied() {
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
                        if let Some(&imm) = consts.get(&sr) {
                            slot_consts.insert(base_slot, imm);
                        } else {
                            slot_consts.remove(&base_slot);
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
                    mut args,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
                } => {
                    for (idx, a) in args
                        .iter_mut()
                        .take((arg_count as usize).min(MAX_CALL_ARGS))
                        .enumerate()
                    {
                        if (ptr_arg_mask & (1u16 << idx)) == 0 {
                            *a = resolve(*a, &copies);
                        }
                    }
                    slot_regs.clear();
                    slot_consts.clear();
                    invalidate(dst, &mut consts, &mut copies, &mut slot_regs);
                    out.push(MirInst::Call {
                        dst,
                        callee_idx,
                        args,
                        arg_count,
                        ptr_arg_mask,
                        deref_arg_mask,
                    });
                }
                MirInst::PtrOp(mut pop) => {
                    match &mut pop {
                        crate::mir::MirPtrOp::LoadParamPtr { ptr_slot, .. } => {
                            invalidate_slot_range(*ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        crate::mir::MirPtrOp::CopyFromPtr {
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
                        crate::mir::MirPtrOp::CopyToPtr { .. } => {
                            slot_regs.clear();
                            slot_consts.clear();
                        }
                        crate::mir::MirPtrOp::AddrOfSlot {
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
                        crate::mir::MirPtrOp::OffsetPtr {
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
                        crate::mir::MirPtrOp::AddrOfVecElem {
                            ptr_slot,
                            index_reg,
                            ..
                        } => {
                            *index_reg = resolve(*index_reg, &copies);
                            invalidate_slot_range(*ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        crate::mir::MirPtrOp::OffsetBytes {
                            dst_ptr_slot, index_reg, has_index: true, ..
                        }
                        | crate::mir::MirPtrOp::PtrFromInt {
                            dst_ptr_slot, addr_reg: index_reg,
                        } => {
                            *index_reg = resolve(*index_reg, &copies);
                            invalidate_slot_range(*dst_ptr_slot, 2, &mut slot_regs, &mut slot_consts);
                        }
                        crate::mir::MirPtrOp::OffsetBytes { dst_ptr_slot, has_index: false, .. }
                        | crate::mir::MirPtrOp::CopyPtrSlot { dst_ptr_slot, .. } => {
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
                    if let Some(&v) = consts.get(&c) {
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
        out
    }

    fn pass_unreachable_and_labels(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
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
        let mut out = Vec::with_capacity(reach.len());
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
        out
    }

    fn pass_liveness_dce(mir: &[MirInst], inline_asms: Option<&[MirAsmSpec]>, stats: &mut MirOptStats) -> Vec<MirInst> {
        let opaque_asm = inline_asms.is_none() && mir.iter().any(|i| matches!(i, MirInst::InlineAsm { .. }));
        let n = mir.len();
        if n == 0 {
            return Vec::new();
        }
        let mut lbl_idx = HashMap::new();
        for (i, &inst) in mir.iter().enumerate() {
            if let MirInst::Label(l) = inst {
                lbl_idx.insert(l, i);
            }
        }
        let word_len = (Self::find_max_vreg(mir) as usize / 64) + 1;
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
                        if let Some(&t) = lbl_idx.get(&l) {
                            om.or_from(&live_in[t]);
                        }
                    }
                    MirInst::JumpIfZero { target_label, .. } => {
                        if let Some(&t) = lbl_idx.get(&target_label) {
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
                        args,
                        arg_count,
                        ptr_arg_mask,
                        ..
                    } => {
                        im.remove(dst);
                        for (idx, a) in args
                            .iter()
                            .take((arg_count as usize).min(MAX_CALL_ARGS))
                            .enumerate()
                        {
                            if (ptr_arg_mask & (1u16 << idx)) == 0 {
                                im.insert(*a);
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
                        | MirVecOp::GetByte { dst, index_reg, .. } => {
                            im.remove(dst);
                            im.insert(index_reg);
                        }
                        MirVecOp::Set {
                            index_reg, val_reg, ..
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

        let mut out = Vec::with_capacity(n);
        for (i, &inst) in mir.iter().enumerate() {
            let dead = match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::SliceLen { dst, .. }
                | MirInst::SliceLoadByte { dst, .. }
                | MirInst::MoveReg { dst, .. }
                | MirInst::BinOp { dst, .. }
                | MirInst::VecOp(MirVecOp::Get { dst, .. } | MirVecOp::GetByte { dst, .. })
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
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirModule};

    fn run_single_fn(insts: Vec<MirInst>, strings: Vec<String>, args: &[i32]) -> (i32, String) {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 16,
            strings,
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        let module = MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        };
        MirVm::execute(&module, args)
    }

    #[test]
    fn test_opt_eliminates_redundant_stack_loads_and_preserves_invalidation() {
        let raw = vec![
            MirInst::LoadParam { dst: 1, param_idx: 0 },
            // Store-to-load forwarding (non-constant)
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::StackLoad {
                dst: 2,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            // Redundant second load from slot 0
            MirInst::StackLoad {
                dst: 3,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            // Load-load forwarding on slot 1 (no preceding store)
            MirInst::StackLoad {
                dst: 4,
                base_slot: 1,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackLoad {
                dst: 5,
                base_slot: 1,
                index_reg: 0,
                has_index: false,
            },
            // Dynamic indexed store must invalidate slot 0 & slot 1
            MirInst::LoadImm { dst: 6, imm: 0 },
            MirInst::LoadImm { dst: 7, imm: 99 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 6,
                has_index: true,
                src: 7,
            },
            // Must reload slot 0 after dynamic indexed store
            MirInst::StackLoad {
                dst: 8,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 9,
                lhs: 2,
                rhs: 3,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 4,
                rhs: 5,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 9,
                rhs: 10,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 11,
                rhs: 8,
            },
            MirInst::Ret { src: 12 },
        ];

        let (opt, _stats) = MirOptimizer::optimize(&raw);
        let raw_loads = raw
            .iter()
            .filter(|i| matches!(i, MirInst::StackLoad { .. }))
            .count();
        let opt_loads = opt
            .iter()
            .filter(|i| matches!(i, MirInst::StackLoad { .. }))
            .count();
        assert_eq!(raw_loads, 5);
        // Only slot 1 initial load and slot 0 post-indexed-store reload remain.
        assert_eq!(opt_loads, 2, "optimized MIR: {:?}", opt);

        let r0 = run_single_fn(raw, vec![], &[15]);
        let r2 = run_single_fn(opt, vec![], &[15]);
        assert_eq!(r0, r2);
        // 15 + 15 + 0 + 0 + 99 = 129
        assert_eq!(r0.0, 129);
    }

    #[test]
    fn test_opt_stack_load_invalidated_across_call_and_label_join() {
        let raw = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::Call {
                dst: 1,
                callee_idx: 0,
                args: [0; MAX_CALL_ARGS],
                arg_count: 1,
                ptr_arg_mask: 0,
                deref_arg_mask: 0,
            },
            // Must NOT forward slot 0 across a Call boundary
            MirInst::StackLoad {
                dst: 2,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::JumpIfZero {
                cond_reg: 1,
                target_label: 5,
            },
            MirInst::Label(5),
            // Must NOT forward slot 0 across a Label join
            MirInst::StackLoad {
                dst: 3,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ];
        let (opt, _) = MirOptimizer::optimize(&raw);
        let load_cnt = opt
            .iter()
            .filter(|i| matches!(i, MirInst::StackLoad { .. }))
            .count();
        assert_eq!(load_cnt, 2, "Both StackLoads after Call and Label must remain: {:?}", opt);
    }

    #[test]
    fn test_opt_lowered_isomorphic_generic_instances_converge_to_identical_mir() {
        use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
        use crate::core::{OptLevel, Span, TypeId};
        use crate::mir::MirLowerer;

        let sp = Span::new(0, 1);
        let mut t = AstTable::default();
        // Two isomorphic structs with different type params/fields (`BoxI32 { v: i32 }` and `BoxU32 { v: u32 }`)
        let s1 = t.symbols.intern("BoxI32");
        let s2 = t.symbols.intern("BoxU32");
        let fv = t.symbols.intern("v");
        t.structs.push(StructDef {
            name: s1,
            name_span: sp,
            fields: vec![StructFieldDef {
                name: fv,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: sp,
        });
        t.structs.push(StructDef {
            name: s2,
            name_span: sp,
            fields: vec![StructFieldDef {
                name: fv,
                ty: TypeId::U32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: sp,
        });

        // Build two functions doing identical stack struct init + field load + arithmetic,
        // offset by different unused dummy locals so pre-opt vreg/label IDs differ.
        let build_fn = |t: &mut AstTable, fn_name: &str, sname: SymbolId, sty: TypeId, dummy: usize| {
            let p_sym = t.symbols.intern("x");
            let b_sym = t.symbols.intern("b");
            let mut stmts = Vec::new();
            for d in 0..dummy {
                let d_sym = t.symbols.intern(&format!("d_{}_{}", fn_name, d));
                let dv = t.pod.push_expr(ExprView::IntLit(100 + d as i32), sp);
                stmts.push((StmtView::Let { name: d_sym, mutable: false, ty: TypeId::I32, init: dv }, sp));
            }
            let pv = t.pod.push_expr(ExprView::Var(p_sym), sp);
            let (ls, ll) = t.pod.push_expr_list(&[pv]);
            let sinit = t.pod.push_expr(ExprView::StructInit { struct_name: sname, list_start: ls, list_len: ll }, sp);
            stmts.push((StmtView::Let { name: b_sym, mutable: false, ty: sty, init: sinit }, sp));
            let bv = t.pod.push_expr(ExprView::Var(b_sym), sp);
            let fa = t.pod.push_expr(ExprView::FieldAccess { base: bv, field: fv }, sp);
            let c3 = t.pod.push_expr(ExprView::IntLit(3), sp);
            let sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: fa, rhs: c3 }, sp);
            stmts.push((StmtView::Return(sum), sp));
            let (ss, sl) = t.pod.push_stmts(&stmts);
            let f_sym = t.symbols.intern(fn_name);
            t.functions.push(FunctionDef {
                name: f_sym, name_span: sp, params: vec![(p_sym, TypeId::I32)],
                return_ty: TypeId::I32, is_generic: false, receiver_struct: None, receiver_borrow: None,
                self_read_mask: 0, self_write_mask: 0, stmt_start: ss, stmt_len: sl, span: sp,
            });
        };

        build_fn(&mut t, "read_i32", s1, TypeId::struct_type(0), 0);
        build_fn(&mut t, "read_u32", s2, TypeId::struct_type(1), 5);

        let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
        assert_eq!(m2.functions[0].insts, m2.functions[1].insts);
    }

    #[test]
    fn test_a1_opt_folds_float_consts_preserves_neg_zero_nan_and_side_effects() {
        use crate::mir::{FloatBinOp, FloatCmpOp, MirFloatOp};
        let neg_zero_bits = (-0.0f64).to_bits();
        let nan_bits = f64::NAN.to_bits();
        let two_bits = 2.0f64.to_bits();
        let mut pool = vec![neg_zero_bits, nan_bits, two_bits];

        // 1) Pure constant expressions: -0.0 + (-0.0) == -0.0, NaN != NaN == 1, Print/StackStore kept, dead bin removed
        let mir = vec![
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 10, pool_idx: 0, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 11, pool_idx: 0, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64: true, dst: 12, lhs: 10, rhs: 11 }),
            // Dead op (should be DCE'd)
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 13, pool_idx: 2, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: 14, lhs: 13, rhs: 13 }),
            // NaN comparison
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 15, pool_idx: 1, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::Cmp { op: FloatCmpOp::Ne, is_f64: true, dst: 16, lhs: 15, rhs: 15 }),
            // Side effects preserved
            MirInst::FloatOp(MirFloatOp::Print { src: 12, is_f64: true, newline: false }),
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 12, is_f64: true }),
            MirInst::Ret { src: 16 },
        ];

        let (opt, stats) = MirOptimizer::optimize_with_floats(&mir, &mut pool);
        assert!(stats.constants_folded >= 2);
        assert!(stats.dead_insts_removed >= 2);
        // Must contain Print, StackStore, Ret with LoadImm 1 (NaN != NaN) and LoadConst for -0.0
        assert!(opt.iter().any(|i| matches!(i, MirInst::FloatOp(MirFloatOp::Print { .. }))));
        assert!(opt.iter().any(|i| matches!(i, MirInst::FloatOp(MirFloatOp::StackStore { .. }))));
        assert!(opt.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 1, .. })));
        let loaded_neg_zero = opt.iter().find_map(|i| match *i {
            MirInst::FloatOp(MirFloatOp::LoadConst { pool_idx, is_f64: true, .. }) => Some(pool[pool_idx as usize]),
            _ => None,
        });
        assert_eq!(loaded_neg_zero, Some(neg_zero_bits));
        // Canonical renumbering starts at vreg 0.
        assert!(opt.iter().all(|i| match *i {
            MirInst::FloatOp(MirFloatOp::LoadConst { dst, .. }) => dst < 5,
            _ => true,
        }));
    }
}
