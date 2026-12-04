//! Cytron SSA construction: Iterated Dominance Frontier (IDF) Phi placement and
//! dominator-tree preorder renaming inside a dedicated SSA IR (`SsaProgram`).

use super::cfg::{
    rewrite_inst_vregs, visit_inst_vregs, BlockId, CfgGraph, MirBasicBlock, MirTerminator,
};
use super::dom::DomTree;
use crate::core::BinaryOp;
use crate::mir::{MirFloatOp, MirInst, MirPtrOp};
use std::collections::{HashSet, VecDeque};

/// SSA block terminator separated from body instructions for clean preheader/edge edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SsaTerminator {
    Fallthrough { next: BlockId },
    Jump { target: BlockId },
    BranchIfZero { cond: u16, zero_target: BlockId, fallthrough: BlockId },
    Return { src: u16 },
    Unreachable,
}

/// SSA Phi node at the top of a join block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SsaPhi {
    pub(super) dst: u16,
    pub(super) orig_reg: u16,
    pub(super) args: Vec<(BlockId, u16)>,
}

/// Single basic block inside [`SsaProgram`].
#[derive(Debug, Clone)]
pub(super) struct SsaBlock {
    pub(super) id: BlockId,
    pub(super) label: Option<u16>,
    pub(super) phis: Vec<SsaPhi>,
    pub(super) insts: Vec<MirInst>,
    pub(super) term: SsaTerminator,
    pub(super) preds: Vec<BlockId>,
    pub(super) succs: Vec<BlockId>,
}

/// Self-contained SSA representation preserving `MirInst` zero-pollution.
#[derive(Debug, Clone)]
pub(super) struct SsaProgram {
    pub(super) blocks: Vec<SsaBlock>,
    pub(super) reachable: Vec<bool>,
    pub(super) next_vreg: u16,
    pub(super) next_label: u16,
    pub(super) orig_of: Vec<u16>,
    pub(super) is_fp_or_wide: Vec<bool>,
    pub(super) phi_inserted: usize,
}

impl SsaProgram {
    pub(super) fn alloc_vreg(&mut self, orig: u16, fp_or_wide: bool) -> Option<u16> {
        if self.next_vreg >= 64_000 {
            return None;
        }
        let v = self.next_vreg;
        self.next_vreg += 1;
        let idx = v as usize;
        if idx >= self.orig_of.len() {
            self.orig_of.resize(idx + 1, orig);
            self.is_fp_or_wide.resize(idx + 1, fp_or_wide);
        } else {
            self.orig_of[idx] = orig;
            self.is_fp_or_wide[idx] = fp_or_wide;
        }
        Some(v)
    }

    pub(super) fn alloc_label(&mut self) -> Option<u16> {
        if self.next_label >= 64_000 {
            return None;
        }
        let l = self.next_label;
        self.next_label += 1;
        Some(l)
    }

    pub(super) fn is_i32_scalar(&self, v: u16) -> bool {
        !self.is_fp_or_wide.get(v as usize).copied().unwrap_or(true)
    }

    /// Recomputes `preds`, `succs`, `reachable`, and a fresh [`DomTree`] from `self.blocks`.
    pub(super) fn rebuild_cfg_and_dom(&mut self) -> DomTree {
        let n = self.blocks.len();
        for b in &mut self.blocks {
            b.preds.clear();
            b.succs.clear();
            match b.term {
                SsaTerminator::Fallthrough { next } | SsaTerminator::Jump { target: next } => {
                    if next < n {
                        b.succs.push(next);
                    }
                }
                SsaTerminator::BranchIfZero { zero_target, fallthrough, .. } => {
                    if zero_target < n {
                        b.succs.push(zero_target);
                    }
                    if fallthrough < n && fallthrough != zero_target {
                        b.succs.push(fallthrough);
                    }
                }
                SsaTerminator::Return { .. } | SsaTerminator::Unreachable => {}
            }
        }
        for bb in 0..n {
            for s in self.blocks[bb].succs.clone() {
                self.blocks[s].preds.push(bb);
            }
        }
        let mir_blocks: Vec<MirBasicBlock> = self
            .blocks
            .iter()
            .map(|b| MirBasicBlock {
                id: b.id,
                entry_label: b.label,
                inst_start: 0,
                inst_end: b.insts.len(),
                preds: b.preds.clone(),
                succs: b.succs.clone(),
                terminator: match b.term {
                    SsaTerminator::Fallthrough { next } => MirTerminator::Fallthrough { next },
                    SsaTerminator::Jump { target } => MirTerminator::Jump { target },
                    SsaTerminator::BranchIfZero {
                        cond,
                        zero_target,
                        fallthrough,
                    } => MirTerminator::BranchIfZero {
                        cond_reg: cond,
                        zero_target,
                        fallthrough,
                    },
                    SsaTerminator::Return { .. } | SsaTerminator::Unreachable => {
                        MirTerminator::Return
                    }
                },
            })
            .collect();
        let dom = DomTree::build(&mir_blocks);
        self.reachable = (0..n).map(|b| dom.is_reachable(b)).collect();
        dom
    }

    /// Replaces all uses of `old_v` with `new_v` across reachable blocks, Phis, and terminators.
    pub(super) fn replace_all_uses(&mut self, old_v: u16, new_v: u16) {
        if old_v == new_v {
            return;
        }
        for bb in 0..self.blocks.len() {
            if !self.reachable.get(bb).copied().unwrap_or(false) {
                continue;
            }
            for phi in &mut self.blocks[bb].phis {
                for (_, arg) in &mut phi.args {
                    if *arg == old_v {
                        *arg = new_v;
                    }
                }
            }
            for inst in &mut self.blocks[bb].insts {
                *inst = rewrite_inst_vregs(*inst, |u| if u == old_v { new_v } else { u }, |d| d);
            }
            match &mut self.blocks[bb].term {
                SsaTerminator::BranchIfZero { cond, .. } if *cond == old_v => *cond = new_v,
                SsaTerminator::Return { src } if *src == old_v => *src = new_v,
                _ => {}
            }
        }
    }
}

/// Returns `true` when `inst` defines an FP or 64-bit register (not a 32-bit GP scalar).
pub(super) fn inst_defines_fp_or_wide(inst: MirInst) -> bool {
    match inst {
        MirInst::LoadImm64 { .. }
        | MirInst::LoadParam64 { .. }
        | MirInst::StackLoad64 { .. } => true,
        MirInst::BinOp64 { op, .. } => !matches!(
            op,
            BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::ULt
                | BinaryOp::ULe
                | BinaryOp::UGt
                | BinaryOp::UGe
        ),
        MirInst::IntCvt { dst_bits, .. } => dst_bits == 64,
        MirInst::FloatOp(fop) => !matches!(
            fop,
            MirFloatOp::Cmp { .. }
                | MirFloatOp::Cvt {
                    kind: crate::mir::FloatCvtKind::F32ToI32
                        | crate::mir::FloatCvtKind::F64ToI32
                        | crate::mir::FloatCvtKind::F32ToU32
                        | crate::mir::FloatCvtKind::F64ToU32
                        | crate::mir::FloatCvtKind::F32ToBits,
                    ..
                }
        ),
        MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr { .. } | MirPtrOp::PtrToInt { .. }) => true,
        MirInst::Call { ret_flags, .. }
        | MirInst::CallIndirect { ret_flags, .. }
        | MirInst::CallExtern { ret_flags, .. } => {
            (ret_flags & (crate::mir::CallArgEntry::IS_FP | crate::mir::CallArgEntry::IS_WIDE64))
                != 0
        }
        MirInst::StdRt { .. } | MirInst::SimdOp(crate::mir::MirSimdOp { kind: crate::mir::MirSimdKind::Sum4F32, .. }) => true,
        _ => false,
    }
}

/// Builds a pruned Cytron SSA program from a flat MIR slice, CFG, and dominator tree.
pub(super) fn build_ssa(
    mir: &[MirInst],
    cfg: &CfgGraph,
    dom: &DomTree,
) -> Option<SsaProgram> {
    if cfg.blocks.is_empty() || mir.len() > 24_000 {
        return None;
    }
    let mut max_vreg = 0u16;
    let mut max_lbl = 0u16;
    for &inst in mir {
        visit_inst_vregs(inst, |r, _| max_vreg = max_vreg.max(r));
        if let MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } = inst {
            max_lbl = max_lbl.max(l);
        }
    }
    if max_vreg >= 50_000 || max_lbl >= 50_000 {
        return None;
    }
    let orig_cap = max_vreg as usize + 1;
    let n_blocks = cfg.blocks.len();

    let mut ssa_blocks = Vec::with_capacity(n_blocks);
    for bb in &cfg.blocks {
        let range = bb.inst_range();
        let mut start = range.start;
        let mut end = range.end;
        if start < end && matches!(mir[start], MirInst::Label(_)) {
            start += 1;
        }
        let term = if end > start {
            match mir[end - 1] {
                MirInst::Jump(_) => {
                    end -= 1;
                    match bb.terminator {
                        MirTerminator::Jump { target } => SsaTerminator::Jump { target },
                        _ => SsaTerminator::Unreachable,
                    }
                }
                MirInst::JumpIfZero { cond_reg, .. } => {
                    end -= 1;
                    match bb.terminator {
                        MirTerminator::BranchIfZero { zero_target, fallthrough, .. } => {
                            SsaTerminator::BranchIfZero { cond: cond_reg, zero_target, fallthrough }
                        }
                        MirTerminator::Jump { target } => SsaTerminator::Jump { target },
                        MirTerminator::Fallthrough { next } => SsaTerminator::Fallthrough { next },
                        MirTerminator::Return => SsaTerminator::Unreachable,
                    }
                }
                MirInst::Ret { src } => {
                    end -= 1;
                    SsaTerminator::Return { src }
                }
                _ => match bb.terminator {
                    MirTerminator::Fallthrough { next } => SsaTerminator::Fallthrough { next },
                    _ => SsaTerminator::Unreachable,
                },
            }
        } else {
            match bb.terminator {
                MirTerminator::Fallthrough { next } => SsaTerminator::Fallthrough { next },
                MirTerminator::Jump { target } => SsaTerminator::Jump { target },
                _ => SsaTerminator::Unreachable,
            }
        };

        ssa_blocks.push(SsaBlock {
            id: bb.id,
            label: bb.entry_label,
            phis: Vec::new(),
            insts: mir[start..end].to_vec(),
            term,
            preds: bb.preds.clone(),
            succs: bb.succs.clone(),
        });
    }

    // Compute block-level liveness for pruned SSA Phi placement.
    let live_in = compute_block_live_in(&ssa_blocks, dom, orig_cap);

    // Collect definition blocks and whether each original register ever holds FP/64-bit values.
    let mut def_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); orig_cap];
    let mut orig_fp_wide = vec![false; orig_cap];
    for bb in 0..n_blocks {
        if !dom.is_reachable(bb) {
            continue;
        }
        for &inst in &ssa_blocks[bb].insts {
            let fp_w = inst_defines_fp_or_wide(inst);
            visit_inst_vregs(inst, |r, is_def| {
                if is_def {
                    let bvec = &mut def_blocks[r as usize];
                    if bvec.last().copied() != Some(bb) {
                        bvec.push(bb);
                    }
                    if fp_w {
                        orig_fp_wide[r as usize] = true;
                    }
                }
            });
        }
    }
    // Propagate fp_wide across direct MoveReg copies conservatively.
    loop {
        let mut changed = false;
        for &inst in mir {
            if let MirInst::MoveReg { dst, src } = inst {
                if orig_fp_wide[src as usize] && !orig_fp_wide[dst as usize] {
                    orig_fp_wide[dst as usize] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Cytron IDF Phi placement (pruned by `live_in[y]`).
    let df = dom.compute_dominance_frontiers(&cfg.blocks);
    let mut phi_inserted = 0usize;
    let mut prog = SsaProgram {
        blocks: ssa_blocks,
        reachable: (0..n_blocks).map(|b| dom.is_reachable(b)).collect(),
        next_vreg: 0,
        next_label: max_lbl + 1,
        orig_of: Vec::with_capacity(orig_cap * 2),
        is_fp_or_wide: Vec::with_capacity(orig_cap * 2),
        phi_inserted: 0,
    };

    for (orig_r, dblocks) in def_blocks.iter().enumerate() {
        if dblocks.is_empty() {
            continue;
        }
        let idf = dom.compute_idf(&df, dblocks);
        for y in idf {
            if prog.blocks[y].preds.iter().filter(|&&p| dom.is_reachable(p)).count() >= 2
                && live_in[y].contains(&(orig_r as u16))
            {
                let dst = prog.alloc_vreg(orig_r as u16, orig_fp_wide[orig_r])?;
                prog.blocks[y].phis.push(SsaPhi {
                    dst,
                    orig_reg: orig_r as u16,
                    args: Vec::new(),
                });
                phi_inserted += 1;
            }
        }
    }
    prog.phi_inserted = phi_inserted;

    // Dominator-tree preorder renaming.
    let mut stacks: Vec<Vec<u16>> = vec![Vec::new(); orig_cap];
    let mut zero_fallback: Option<u16> = None;
    rename_block(
        0,
        dom,
        &orig_fp_wide,
        &mut prog,
        &mut stacks,
        &mut zero_fallback,
    )?;
    if let Some(zreg) = zero_fallback {
        prog.blocks[0]
            .insts
            .insert(0, MirInst::LoadImm { dst: zreg, imm: 0 });
    }
    Some(prog)
}

fn compute_block_live_in(
    blocks: &[SsaBlock],
    dom: &DomTree,
    _orig_cap: usize,
) -> Vec<HashSet<u16>> {
    let n = blocks.len();
    let mut blk_use: Vec<HashSet<u16>> = vec![HashSet::new(); n];
    let mut blk_def: Vec<HashSet<u16>> = vec![HashSet::new(); n];
    for (bb, b) in blocks.iter().enumerate() {
        if !dom.is_reachable(bb) {
            continue;
        }
        for &inst in &b.insts {
            visit_inst_vregs(inst, |r, is_def| {
                if !is_def && !blk_def[bb].contains(&r) {
                    blk_use[bb].insert(r);
                }
            });
            visit_inst_vregs(inst, |r, is_def| {
                if is_def {
                    blk_def[bb].insert(r);
                }
            });
        }
        match b.term {
            SsaTerminator::BranchIfZero { cond, .. } => {
                if !blk_def[bb].contains(&cond) {
                    blk_use[bb].insert(cond);
                }
            }
            SsaTerminator::Return { src } => {
                if !blk_def[bb].contains(&src) {
                    blk_use[bb].insert(src);
                }
            }
            _ => {}
        }
    }

    let mut live_in: Vec<HashSet<u16>> = blk_use.clone();
    let mut work: VecDeque<BlockId> = dom.postorder_worklist();
    let mut in_q = vec![true; n];
    while let Some(bb) = work.pop_front() {
        in_q[bb] = false;
        let mut live_out = HashSet::new();
        for &s in &blocks[bb].succs {
            live_out.extend(live_in[s].iter().copied());
        }
        let mut new_in = blk_use[bb].clone();
        for &r in &live_out {
            if !blk_def[bb].contains(&r) {
                new_in.insert(r);
            }
        }
        if new_in != live_in[bb] {
            live_in[bb] = new_in;
            for &p in &blocks[bb].preds {
                if dom.is_reachable(p) && !in_q[p] {
                    in_q[p] = true;
                    work.push_back(p);
                }
            }
        }
    }
    live_in
}

fn read_or_zero(
    orig: u16,
    stacks: &[Vec<u16>],
    prog: &mut SsaProgram,
    zero_fallback: &mut Option<u16>,
) -> Option<u16> {
    if let Some(&top) = stacks.get(orig as usize).and_then(|s| s.last()) {
        return Some(top);
    }
    if let Some(z) = *zero_fallback {
        return Some(z);
    }
    let z = prog.alloc_vreg(orig, false)?;
    *zero_fallback = Some(z);
    Some(z)
}

fn rename_block(
    bb: BlockId,
    dom: &DomTree,
    orig_fp_wide: &[bool],
    prog: &mut SsaProgram,
    stacks: &mut [Vec<u16>],
    zero_fallback: &mut Option<u16>,
) -> Option<()> {
    let mut pushed = Vec::new();

    for phi in &prog.blocks[bb].phis {
        stacks[phi.orig_reg as usize].push(phi.dst);
        pushed.push(phi.orig_reg);
    }

    let inst_len = prog.blocks[bb].insts.len();
    for idx in 0..inst_len {
        let orig_inst = prog.blocks[bb].insts[idx];
        let fp_w = inst_defines_fp_or_wide(orig_inst);
        let mut new_defs: Vec<(u16, u16)> = Vec::with_capacity(2);
        visit_inst_vregs(orig_inst, |d, is_def| {
            if is_def {
                new_defs.push((d, 0));
            }
        });
        for item in &mut new_defs {
            let orig_d = item.0;
            let ssa_d = prog.alloc_vreg(orig_d, fp_w || orig_fp_wide[orig_d as usize])?;
            item.1 = ssa_d;
        }

        let mut def_cursor = 0usize;
        let rewritten = rewrite_inst_vregs(
            orig_inst,
            |u| read_or_zero(u, stacks, prog, zero_fallback).unwrap_or(u),
            |_| {
                let d = new_defs[def_cursor].1;
                def_cursor += 1;
                d
            },
        );
        if prog.next_vreg >= 64_000 {
            return None;
        }
        prog.blocks[bb].insts[idx] = rewritten;
        for (orig_d, ssa_d) in new_defs {
            stacks[orig_d as usize].push(ssa_d);
            pushed.push(orig_d);
        }
    }

    match prog.blocks[bb].term {
        SsaTerminator::BranchIfZero { cond, zero_target, fallthrough } => {
            let nc = read_or_zero(cond, stacks, prog, zero_fallback)?;
            prog.blocks[bb].term = SsaTerminator::BranchIfZero {
                cond: nc,
                zero_target,
                fallthrough,
            };
        }
        SsaTerminator::Return { src } => {
            let ns = read_or_zero(src, stacks, prog, zero_fallback)?;
            prog.blocks[bb].term = SsaTerminator::Return { src: ns };
        }
        _ => {}
    }

    let succs = prog.blocks[bb].succs.clone();
    for s in succs {
        let phi_count = prog.blocks[s].phis.len();
        for p_idx in 0..phi_count {
            let orig_r = prog.blocks[s].phis[p_idx].orig_reg;
            let val = read_or_zero(orig_r, stacks, prog, zero_fallback)?;
            prog.blocks[s].phis[p_idx].args.push((bb, val));
        }
    }

    let children = dom.children(bb).to_vec();
    for child in children {
        rename_block(child, dom, orig_fp_wide, prog, stacks, zero_fallback)?;
    }

    for orig_r in pushed.into_iter().rev() {
        stacks[orig_r as usize].pop();
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::*;

    #[test]
    fn test_cytron_phi_placement_diamond_and_loop() {
        // Diamond followed by a counted loop:
        // x is defined in both arms of diamond (join at L2) and updated in loop (header L3).
        let insts = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::JumpIfZero { cond_reg: 0, target_label: 1 },
            MirInst::LoadImm { dst: 1, imm: 10 },
            MirInst::Jump(2),
            MirInst::Label(1),
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::Label(2),
            MirInst::LoadImm { dst: 2, imm: 0 }, // i = 0
            MirInst::LoadImm { dst: 3, imm: 5 },
            MirInst::Label(3),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 4, lhs: 2, rhs: 3 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 1, rhs: 2 },
            MirInst::LoadImm { dst: 5, imm: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 2, rhs: 5 },
            MirInst::Jump(3),
            MirInst::Label(4),
            MirInst::Ret { src: 1 },
        ];
        let cfg = CfgGraph::build(&insts);
        let dom = DomTree::build(&cfg.blocks);
        let ssa = build_ssa(&insts, &cfg, &dom).expect("SSA build must succeed");

        // Block 3 (L2 join) must have a Phi for orig_reg 1.
        let join_bb = cfg.blocks.iter().find(|b| b.entry_label == Some(2)).unwrap().id;
        assert!(ssa.blocks[join_bb].phis.iter().any(|p| p.orig_reg == 1 && p.args.len() == 2));

        // Block 4 (L3 loop header) must have Phis for orig_reg 1 (acc) and orig_reg 2 (iv).
        let hdr_bb = cfg.blocks.iter().find(|b| b.entry_label == Some(3)).unwrap().id;
        assert!(ssa.blocks[hdr_bb].phis.iter().any(|p| p.orig_reg == 1 && p.args.len() == 2));
        assert!(ssa.blocks[hdr_bb].phis.iter().any(|p| p.orig_reg == 2 && p.args.len() == 2));
    }
}
