//! # DP4 `mir::opt` — Fixed-Point MIR Super-Optimizer
//!
//! Performs constant folding & propagation, bitwise/arithmetic algebraic simplification,
//! power-of-two strength reduction (`x * 2^k -> x << k`), jump threading across short-circuit
//! boolean joins, unreachable block pruning, and dynamic `u16` backward-liveness DCE.

use crate::core::BinaryOp;
use crate::mir::vm::MirVm;
use crate::mir::{MirInst, MirVecOp, SysIntrinsic};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MirOptStats {
    pub raw_inst_count: usize,
    pub opt_inst_count: usize,
    pub constants_folded: usize,
    pub algebraic_simplified: usize,
    pub copies_propagated: usize,
    pub branches_folded: usize,
    pub dead_insts_removed: usize,
    pub inlined_calls: usize,
    pub const_eval_calls: usize,
    pub passes_run: usize,
}

impl MirOptStats {
    pub fn reduction_percent(&self) -> f64 {
        if self.raw_inst_count == 0 {
            0.0
        } else {
            let saved = self.raw_inst_count.saturating_sub(self.opt_inst_count);
            (saved as f64 / self.raw_inst_count as f64) * 100.0
        }
    }
}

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
        let mut stats = MirOptStats {
            raw_inst_count: mir.len(),
            ..Default::default()
        };
        let mut cur = mir.to_vec();
        for _ in 0..8 {
            stats.passes_run += 1;
            let prev = cur.clone();
            cur = Self::pass_const_copy_algebraic(&cur, &mut stats);
            cur = Self::pass_jump_threading(&cur, &mut stats);
            cur = Self::pass_unreachable_and_labels(&cur, &mut stats);
            cur = Self::pass_liveness_dce(&cur, &mut stats);
            if cur == prev {
                break;
            }
        }
        stats.opt_inst_count = cur.len();
        (cur, stats)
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
                    ..
                } => {
                    max_r = max_r.max(dst);
                    for &a in args.iter().take(arg_count.min(8) as usize) {
                        max_r = max_r.max(a);
                    }
                }
                MirInst::PrintInt { src, .. }
                | MirInst::Ret { src }
                | MirInst::JumpIfZero { cond_reg: src, .. } => max_r = max_r.max(src),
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
                    | MirVecOp::PopOption { .. }
                    | MirVecOp::PushSlots { .. }
                    | MirVecOp::PrintDynStr { .. } => {}
                },
                _ => {}
            }
        }
        max_r
    }

    fn pass_const_copy_algebraic(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
        let mut out = Vec::with_capacity(mir.len() + 8);
        let mut consts: HashMap<u16, i32> = HashMap::new();
        let mut copies: HashMap<u16, u16> = HashMap::new();
        let mut next_synth_reg = Self::find_max_vreg(mir).saturating_add(1);

        let invalidate = |r: u16, c: &mut HashMap<u16, i32>, cp: &mut HashMap<u16, u16>| {
            c.remove(&r);
            cp.remove(&r);
            cp.retain(|_, &mut s| s != r);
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
                    out.push(MirInst::Label(l));
                }
                MirInst::Jump(l) => {
                    consts.clear();
                    copies.clear();
                    out.push(MirInst::Jump(l));
                }
                MirInst::LoadParam { dst, param_idx } => {
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::LoadParam { dst, param_idx });
                }
                MirInst::LoadByteSlice { dst, str_idx } => {
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::LoadByteSlice { dst, str_idx });
                }
                MirInst::SliceLen { dst, src } => {
                    let s = resolve(src, &copies);
                    if s != src {
                        stats.copies_propagated += 1;
                    }
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::SliceLen { dst, src: s });
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    let s = resolve(slice, &copies);
                    let idx = resolve(index, &copies);
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::SliceLoadByte {
                        dst,
                        slice: s,
                        index: idx,
                    });
                }
                MirInst::LoadImm { dst, imm } => {
                    invalidate(dst, &mut consts, &mut copies);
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
                        invalidate(dst, &mut consts, &mut copies);
                        consts.insert(dst, imm);
                        stats.constants_folded += 1;
                        out.push(MirInst::LoadImm { dst, imm });
                    } else {
                        invalidate(dst, &mut consts, &mut copies);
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
                        invalidate(dst, &mut consts, &mut copies);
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
                            invalidate(dst, &mut consts, &mut copies);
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
                            invalidate(dst, &mut consts, &mut copies);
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
                        | (BinaryOp::Shr, _, Some(0)) => Some(MirInst::MoveReg { dst, src: l }),
                        (BinaryOp::Add, Some(0), _)
                        | (BinaryOp::BitOr, Some(0), _)
                        | (BinaryOp::BitXor, Some(0), _)
                        | (BinaryOp::BitAnd, Some(-1), _) => Some(MirInst::MoveReg { dst, src: r }),
                        (BinaryOp::Mul, _, Some(1)) | (BinaryOp::Div, _, Some(1)) => {
                            Some(MirInst::MoveReg { dst, src: l })
                        }
                        (BinaryOp::Mul, Some(1), _) => Some(MirInst::MoveReg { dst, src: r }),
                        (BinaryOp::Mul, _, Some(0))
                        | (BinaryOp::Mul, Some(0), _)
                        | (BinaryOp::BitAnd, _, Some(0))
                        | (BinaryOp::BitAnd, Some(0), _)
                        | (BinaryOp::Rem, _, Some(1)) => Some(MirInst::LoadImm { dst, imm: 0 }),
                        (BinaryOp::BitOr, _, Some(-1)) | (BinaryOp::BitOr, Some(-1), _) => {
                            Some(MirInst::LoadImm { dst, imm: -1 })
                        }
                        (BinaryOp::Sub, _, _) | (BinaryOp::BitXor, _, _) if l == r => {
                            Some(MirInst::LoadImm { dst, imm: 0 })
                        }
                        (BinaryOp::BitAnd, _, _) | (BinaryOp::BitOr, _, _) if l == r => {
                            Some(MirInst::MoveReg { dst, src: l })
                        }
                        (BinaryOp::Eq, _, _) | (BinaryOp::Le, _, _) | (BinaryOp::Ge, _, _)
                            if l == r =>
                        {
                            Some(MirInst::LoadImm { dst, imm: 1 })
                        }
                        (BinaryOp::Ne, _, _) | (BinaryOp::Lt, _, _) | (BinaryOp::Gt, _, _)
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
                                invalidate(d, &mut consts, &mut copies);
                                consts.insert(d, imm);
                                out.push(ni);
                            }
                            MirInst::MoveReg { dst: d, src: s } => {
                                if d != s {
                                    invalidate(d, &mut consts, &mut copies);
                                    copies.insert(d, s);
                                    out.push(ni);
                                } else {
                                    stats.dead_insts_removed += 1;
                                }
                            }
                            _ => out.push(ni),
                        }
                    } else {
                        invalidate(dst, &mut consts, &mut copies);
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
                    let ir = if has_index {
                        resolve(index_reg, &copies)
                    } else {
                        index_reg
                    };
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::StackLoad {
                        dst,
                        base_slot,
                        index_reg: ir,
                        has_index,
                    });
                }
                MirInst::StackStore {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => {
                    let ir = if has_index {
                        resolve(index_reg, &copies)
                    } else {
                        index_reg
                    };
                    let sr = resolve(src, &copies);
                    out.push(MirInst::StackStore {
                        base_slot,
                        index_reg: ir,
                        has_index,
                        src: sr,
                    });
                }
                MirInst::Call {
                    dst,
                    callee_idx,
                    mut args,
                    arg_count,
                } => {
                    for a in args.iter_mut().take(arg_count.min(8) as usize) {
                        *a = resolve(*a, &copies);
                    }
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::Call {
                        dst,
                        callee_idx,
                        args,
                        arg_count,
                    });
                }
                MirInst::SysCall { dst, mut op } => {
                    match &mut op {
                        SysIntrinsic::FsReadByte { index_reg, .. } => {
                            *index_reg = resolve(*index_reg, &copies);
                        }
                        SysIntrinsic::OsAllocPage { size_reg } => {
                            *size_reg = resolve(*size_reg, &copies);
                        }
                        _ => {}
                    }
                    invalidate(dst, &mut consts, &mut copies);
                    out.push(MirInst::SysCall { dst, op });
                }
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Init { .. }
                    | MirVecOp::PopOption { .. }
                    | MirVecOp::PushSlots { .. }
                    | MirVecOp::PrintDynStr { .. } => out.push(inst),
                    MirVecOp::Push { base_slot, val_reg } => {
                        out.push(MirInst::VecOp(MirVecOp::Push {
                            base_slot,
                            val_reg: resolve(val_reg, &copies),
                        }));
                    }
                    MirVecOp::PushByte { base_slot, byte_reg } => {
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
                        invalidate(dst, &mut consts, &mut copies);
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
                        invalidate(dst, &mut consts, &mut copies);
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
                        out.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot,
                            base_slot,
                            index_reg: resolve(index_reg, &copies),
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
                }
            }
        }
        out
    }

    /// Threads jumps directly through trivial boolean join labels (`Label(L); JumpIfZero(r, L_false)`
    /// or `Label(L); Jump(L_next)`), collapsing short-circuit `&&`/`||` and inlined predicate diamonds.
    fn pass_jump_threading(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
        let mut label_pos: HashMap<u16, usize> = HashMap::new();
        let mut max_lbl = 0u16;
        for (idx, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::Label(l) => {
                    label_pos.insert(l, idx);
                    max_lbl = max_lbl.max(l);
                }
                MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                    max_lbl = max_lbl.max(l);
                }
                _ => {}
            }
        }

        // 1. Thread trivial empty forwarding blocks: `Label(A); Jump(B)` -> redirect jumps to `A` straight to `B`.
        let mut forward_lbl: HashMap<u16, u16> = HashMap::new();
        for (&lbl, &pos) in &label_pos {
            if let Some(&MirInst::Jump(next_lbl)) = mir.get(pos + 1) {
                if next_lbl != lbl {
                    forward_lbl.insert(lbl, next_lbl);
                }
            }
        }

        // 2. Identify join blocks starting with `Label(L_join); JumpIfZero { cond_reg, target_label: L_false }`.
        let mut cond_joins: HashMap<u16, (u16, u16, usize)> = HashMap::new();
        for (&lbl, &pos) in &label_pos {
            if let Some(&MirInst::JumpIfZero {
                cond_reg,
                target_label,
            }) = mir.get(pos + 1)
            {
                if target_label != lbl {
                    cond_joins.insert(lbl, (cond_reg, target_label, pos + 2));
                }
            }
        }

        let mut fallthrough_labels: HashMap<usize, u16> = HashMap::new();
        let mut out = mir.to_vec();

        for i in 0..out.len() {
            match out[i] {
                MirInst::Jump(target) => {
                    if let Some(&fwd) = forward_lbl.get(&target) {
                        out[i] = MirInst::Jump(fwd);
                        stats.branches_folded += 1;
                        continue;
                    }
                    if i > 0 {
                        if let Some(&(cond_reg, false_lbl, fallthrough_idx)) =
                            cond_joins.get(&target)
                        {
                            if let MirInst::LoadImm { dst, imm } = out[i - 1] {
                                if dst == cond_reg {
                                    if imm == 0 {
                                        out[i] = MirInst::Jump(false_lbl);
                                        stats.branches_folded += 1;
                                    } else if fallthrough_idx <= mir.len() {
                                        let ft_lbl = *fallthrough_labels
                                            .entry(fallthrough_idx)
                                            .or_insert_with(|| {
                                                if let Some(&MirInst::Label(existing)) =
                                                    mir.get(fallthrough_idx)
                                                {
                                                    existing
                                                } else {
                                                    max_lbl = max_lbl.saturating_add(1);
                                                    max_lbl
                                                }
                                            });
                                        if ft_lbl != target {
                                            out[i] = MirInst::Jump(ft_lbl);
                                            stats.branches_folded += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => {
                    if let Some(&fwd) = forward_lbl.get(&target_label) {
                        out[i] = MirInst::JumpIfZero {
                            cond_reg,
                            target_label: fwd,
                        };
                        stats.branches_folded += 1;
                    }
                }
                _ => {}
            }
        }

        if fallthrough_labels.is_empty() {
            return out;
        }

        let mut spliced = Vec::with_capacity(out.len() + fallthrough_labels.len());
        for (idx, inst) in out.into_iter().enumerate() {
            if let Some(&new_lbl) = fallthrough_labels.get(&idx) {
                if !matches!(mir.get(idx), Some(MirInst::Label(l)) if *l == new_lbl) {
                    spliced.push(MirInst::Label(new_lbl));
                }
            }
            spliced.push(inst);
        }
        if let Some(&end_lbl) = fallthrough_labels.get(&mir.len()) {
            spliced.push(MirInst::Label(end_lbl));
        }
        spliced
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

    fn pass_liveness_dce(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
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
                        ..
                    } => {
                        im.remove(dst);
                        for a in args.iter().take(arg_count.min(8) as usize) {
                            im.insert(*a);
                        }
                    }
                    MirInst::SysCall { dst, op } => {
                        im.remove(dst);
                        match op {
                            SysIntrinsic::FsReadByte { index_reg, .. } => im.insert(index_reg),
                            SysIntrinsic::OsAllocPage { size_reg } => im.insert(size_reg),
                            _ => {}
                        }
                    }
                    MirInst::VecOp(vop) => match vop {
                        MirVecOp::Init { .. }
                        | MirVecOp::PopOption { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PrintDynStr { .. } => {}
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
                    MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => {}
                    MirInst::JumpIfZero { cond_reg, .. } => im.insert(cond_reg),
                    MirInst::Ret { src } => im.insert(src),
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
                | MirInst::StackLoad { dst, .. } => !live_out[i].contains(dst),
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
