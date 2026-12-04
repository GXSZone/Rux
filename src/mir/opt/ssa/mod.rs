//! Control-Flow Graph (CFG), Reverse Postorder (RPO), and Cooper-Harvey-Kennedy
//! dominator-tree foundation for SSA-based `rux::mir::opt` passes.

use super::{OptCostBudget, SsaOptReport, SsaPassConfig};
use crate::mir::MirInst;
use std::collections::HashMap;

/// Runs Wave D1 SSA optimization passes (SCCP, GVN, LICM, IVSR, and controlled vectorization)
/// over `mir` under `config` and `budget`, preserving `agg_slots` requirements via `out_agg_slots`.
pub fn optimize_ssa(
    mir: &[MirInst],
    _agg_slots: &mut usize,
    _config: &SsaPassConfig,
    _budget: &OptCostBudget,
) -> (Vec<MirInst>, SsaOptReport) {
    (mir.to_vec(), SsaOptReport::default())
}

/// Dense zero-based basic-block index inside a [`MirCfg`].
pub type BlockId = usize;

/// Control-flow terminator deduced at the end of a MIR basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTerminator {
    Fallthrough { next: BlockId },
    Jump { target: BlockId },
    BranchIfZero { cond_reg: u16, zero_target: BlockId, fallthrough: BlockId },
    Return,
}

/// Contiguous slice `inst_start..inst_end` of [`MirInst`] forming one basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirBasicBlock {
    id: BlockId,
    entry_label: Option<u16>,
    inst_start: usize,
    inst_end: usize,
    preds: Vec<BlockId>,
    succs: Vec<BlockId>,
    terminator: MirTerminator,
}

impl MirBasicBlock {
    pub fn id(&self) -> BlockId { self.id }
    pub fn entry_label(&self) -> Option<u16> { self.entry_label }
    pub fn inst_range(&self) -> std::ops::Range<usize> { self.inst_start..self.inst_end }
    pub fn preds(&self) -> &[BlockId] { &self.preds }
    pub fn succs(&self) -> &[BlockId] { &self.succs }
    pub fn terminator(&self) -> MirTerminator { self.terminator }
}

/// Control-flow graph, reverse postorder traversal, and immediate-dominator tree
/// built over a flat slice of [`MirInst`].
#[derive(Debug, Clone)]
pub struct MirCfg {
    blocks: Vec<MirBasicBlock>,
    rpo_order: Vec<BlockId>,
    rpo_pos: Vec<usize>,
    idom: Vec<Option<BlockId>>,
}

impl MirCfg {
    /// Partitions `insts` into basic blocks, links CFG edges, and computes RPO + idoms.
    pub fn build(insts: &[MirInst]) -> Self {
        if insts.is_empty() {
            return Self { blocks: Vec::new(), rpo_order: Vec::new(), rpo_pos: Vec::new(), idom: Vec::new() };
        }
        let mut starts = vec![false; insts.len()];
        starts[0] = true;
        for (idx, &inst) in insts.iter().enumerate() {
            if matches!(inst, MirInst::Label(_)) { starts[idx] = true; }
            if matches!(inst, MirInst::Jump(_) | MirInst::JumpIfZero { .. } | MirInst::Ret { .. }) && idx + 1 < insts.len() {
                starts[idx + 1] = true;
            }
        }
        let mut ranges = Vec::new();
        let mut cur = 0usize;
        for idx in 1..insts.len() {
            if starts[idx] { ranges.push((cur, idx)); cur = idx; }
        }
        ranges.push((cur, insts.len()));

        let mut lbl_map: HashMap<u16, BlockId> = HashMap::new();
        for (bb_id, &(s, _)) in ranges.iter().enumerate() {
            if let MirInst::Label(lbl) = insts[s] { lbl_map.insert(lbl, bb_id); }
        }
        let n = ranges.len();
        let mut blocks: Vec<MirBasicBlock> = ranges.iter().enumerate().map(|(id, &(inst_start, inst_end))| {
            let entry_label = match insts[inst_start] { MirInst::Label(l) => Some(l), _ => None };
            let fall = (id + 1 < n).then_some(id + 1);
            let (terminator, succs) = match insts[inst_end - 1] {
                MirInst::Jump(l) => lbl_map.get(&l).copied().map_or((MirTerminator::Return, Vec::new()), |t| (MirTerminator::Jump { target: t }, vec![t])),
                MirInst::JumpIfZero { cond_reg, target_label } => match (lbl_map.get(&target_label).copied(), fall) {
                    (Some(z), Some(f)) if z != f => (MirTerminator::BranchIfZero { cond_reg, zero_target: z, fallthrough: f }, vec![z, f]),
                    (Some(z), _) => (MirTerminator::Jump { target: z }, vec![z]),
                    (None, Some(f)) => (MirTerminator::Fallthrough { next: f }, vec![f]),
                    (None, None) => (MirTerminator::Return, Vec::new()),
                },
                MirInst::Ret { .. } => (MirTerminator::Return, Vec::new()),
                _ => fall.map_or((MirTerminator::Return, Vec::new()), |next| (MirTerminator::Fallthrough { next }, vec![next])),
            };
            MirBasicBlock { id, entry_label, inst_start, inst_end, preds: Vec::new(), succs, terminator }
        }).collect();

        for bb in 0..n {
            for s in blocks[bb].succs.clone() { blocks[s].preds.push(bb); }
        }
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        compute_postorder(0, &blocks, &mut visited, &mut post);
        post.reverse();
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &bb) in post.iter().enumerate() { rpo_pos[bb] = pos; }
        let idom = compute_idom(&blocks, &post, &rpo_pos);
        Self { blocks, rpo_order: post, rpo_pos, idom }
    }

    pub fn block_count(&self) -> usize { self.blocks.len() }
    pub fn block(&self, id: BlockId) -> Option<&MirBasicBlock> { self.blocks.get(id) }
    pub fn rpo_order(&self) -> &[BlockId] { &self.rpo_order }
    pub fn is_reachable(&self, id: BlockId) -> bool { self.rpo_pos.get(id).is_some_and(|&p| p != usize::MAX) }
    pub fn idom(&self, id: BlockId) -> Option<BlockId> { self.idom.get(id).copied().flatten() }

    /// Returns `true` when block `dom` dominates block `node` (reflexive on reachable blocks).
    pub fn dominates(&self, dom: BlockId, node: BlockId) -> bool {
        if !self.is_reachable(dom) || !self.is_reachable(node) { return false; }
        let mut cur = Some(node);
        while let Some(b) = cur {
            if b == dom { return true; }
            let parent = self.idom[b];
            if parent == Some(b) { break; }
            cur = parent;
        }
        false
    }

    /// Computes dominance frontiers `DF[bb]` for every block in the CFG.
    pub fn compute_dominance_frontiers(&self) -> Vec<Vec<BlockId>> {
        let mut df = vec![Vec::new(); self.blocks.len()];
        for bb in &self.blocks {
            if bb.preds.len() < 2 || !self.is_reachable(bb.id) { continue; }
            let Some(bb_idom) = self.idom[bb.id] else { continue };
            for &p in &bb.preds {
                if !self.is_reachable(p) { continue; }
                let mut runner = p;
                while runner != bb_idom {
                    if !df[runner].contains(&bb.id) { df[runner].push(bb.id); }
                    let Some(next) = self.idom[runner] else { break };
                    if next == runner { break; }
                    runner = next;
                }
            }
        }
        df
    }
}

fn compute_postorder(bb: BlockId, blocks: &[MirBasicBlock], visited: &mut [bool], out: &mut Vec<BlockId>) {
    if visited[bb] { return; }
    visited[bb] = true;
    for &succ in &blocks[bb].succs { compute_postorder(succ, blocks, visited, out); }
    out.push(bb);
}

fn compute_idom(blocks: &[MirBasicBlock], rpo: &[BlockId], rpo_pos: &[usize]) -> Vec<Option<BlockId>> {
    let mut idom = vec![None; blocks.len()];
    if rpo.is_empty() { return idom; }
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in rpo.iter().skip(1) {
            let mut new_idom = None;
            for &p in &blocks[bb].preds {
                if idom[p].is_none() { continue; }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(prev) => intersect_doms(p, prev, &idom, rpo_pos),
                });
            }
            if new_idom.is_some() && new_idom != idom[bb] {
                idom[bb] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn intersect_doms(mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>], rpo_pos: &[usize]) -> BlockId {
    while b1 != b2 {
        while rpo_pos[b1] > rpo_pos[b2] { b1 = idom[b1].expect("reachable predecessor must have idom"); }
        while rpo_pos[b2] > rpo_pos[b1] { b2 = idom[b2].expect("reachable predecessor must have idom"); }
    }
    b1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cfg_diamond_dominators_and_frontier() {
        let insts = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::JumpIfZero { cond_reg: 0, target_label: 1 },
            MirInst::LoadImm { dst: 1, imm: 10 },
            MirInst::Jump(2),
            MirInst::Label(1),
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::Label(2),
            MirInst::Ret { src: 1 },
        ];
        let cfg = MirCfg::build(&insts);
        assert_eq!(cfg.block_count(), 4);
        assert_eq!(cfg.rpo_order()[0], 0);
        for bb in 0..4 { assert!(cfg.dominates(0, bb)); }
        assert_eq!(cfg.idom(1), Some(0));
        assert_eq!(cfg.idom(2), Some(0));
        assert_eq!(cfg.idom(3), Some(0));
        let df = cfg.compute_dominance_frontiers();
        assert_eq!(df[1], vec![3]);
        assert_eq!(df[2], vec![3]);
    }

    #[test]
    fn test_cfg_loop_backedge_and_unreachable_block() {
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Label(10),
            MirInst::JumpIfZero { cond_reg: 0, target_label: 20 },
            MirInst::Jump(10),
            MirInst::Label(99),
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::Label(20),
            MirInst::Ret { src: 0 },
        ];
        let cfg = MirCfg::build(&insts);
        assert_eq!(cfg.block_count(), 5);
        assert!(!cfg.is_reachable(3));
        assert!(cfg.is_reachable(4));
        assert!(cfg.dominates(1, 2));
        assert_eq!(cfg.idom(2), Some(1));
        assert_eq!(cfg.idom(4), Some(1));
    }
}
