//! Reverse Postorder (RPO), Cooper-Harvey-Kennedy immediate dominators, iterated dominance
//! frontiers (IDF), and natural-loop discovery over [`super::cfg::MirBasicBlock`].

use super::cfg::{BlockId, MirBasicBlock};
use std::collections::{HashSet, VecDeque};

/// Natural loop identified by backedge(s) `b -> header` where `header` dominates `b`.
#[derive(Debug, Clone)]
pub(super) struct NaturalLoop {
    pub(super) header: BlockId,
    pub(super) backedges: Vec<BlockId>,
    pub(super) body: HashSet<BlockId>,
    pub(super) body_sorted: Vec<BlockId>,
    pub(super) exits: Vec<BlockId>,
    pub(super) depth: usize,
}

/// Dominator tree, RPO ordering, dominance frontiers, and loop nest structure.
#[derive(Debug, Clone)]
pub(super) struct DomTree {
    rpo_order: Vec<BlockId>,
    rpo_pos: Vec<usize>,
    idom: Vec<Option<BlockId>>,
    dom_children: Vec<Vec<BlockId>>,
}

impl DomTree {
    /// Computes RPO and Cooper-Harvey-Kennedy immediate dominators from entry block `0`.
    pub(super) fn build(blocks: &[MirBasicBlock]) -> Self {
        let n = blocks.len();
        if n == 0 {
            return Self {
                rpo_order: Vec::new(),
                rpo_pos: Vec::new(),
                idom: Vec::new(),
                dom_children: Vec::new(),
            };
        }
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        compute_postorder(0, blocks, &mut visited, &mut post);
        post.reverse();

        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &bb) in post.iter().enumerate() {
            rpo_pos[bb] = pos;
        }
        let idom = compute_idom(blocks, &post, &rpo_pos);
        let mut dom_children = vec![Vec::new(); n];
        for (bb, parent) in idom.iter().enumerate() {
            if let Some(p) = *parent {
                if p != bb {
                    dom_children[p].push(bb);
                }
            }
        }
        Self {
            rpo_order: post,
            rpo_pos,
            idom,
            dom_children,
        }
    }

    pub(super) fn rpo_slice(&self) -> &[BlockId] {
        &self.rpo_order
    }

    pub(super) fn postorder_worklist(&self) -> VecDeque<BlockId> {
        self.rpo_order.iter().rev().copied().collect()
    }

    pub(super) fn children(&self, id: BlockId) -> &[BlockId] {
        self.dom_children.get(id).map_or(&[], Vec::as_slice)
    }

    pub(super) fn is_reachable(&self, id: BlockId) -> bool {
        self.rpo_pos.get(id).is_some_and(|&p| p != usize::MAX)
    }

    pub(super) fn idom(&self, id: BlockId) -> Option<BlockId> {
        self.idom.get(id).copied().flatten()
    }

    /// Returns `true` when block `dom` dominates block `node` (reflexive on reachable blocks).
    pub(super) fn dominates(&self, dom: BlockId, node: BlockId) -> bool {
        if !self.is_reachable(dom) || !self.is_reachable(node) {
            return false;
        }
        let mut cur = Some(node);
        while let Some(b) = cur {
            if b == dom {
                return true;
            }
            let parent = self.idom[b];
            if parent == Some(b) {
                break;
            }
            cur = parent;
        }
        false
    }

    /// Computes dominance frontiers `DF[bb]` for every reachable block.
    pub(super) fn compute_dominance_frontiers(&self, blocks: &[MirBasicBlock]) -> Vec<Vec<BlockId>> {
        let mut df = vec![Vec::new(); blocks.len()];
        for bb in blocks {
            if bb.preds.len() < 2 || !self.is_reachable(bb.id) {
                continue;
            }
            let Some(bb_idom) = self.idom[bb.id] else {
                continue;
            };
            for &p in &bb.preds {
                if !self.is_reachable(p) {
                    continue;
                }
                let mut runner = p;
                while runner != bb_idom {
                    if !df[runner].contains(&bb.id) {
                        df[runner].push(bb.id);
                    }
                    let Some(next) = self.idom[runner] else {
                        break;
                    };
                    if next == runner {
                        break;
                    }
                    runner = next;
                }
            }
        }
        df
    }

    /// Computes the iterated dominance frontier (IDF) for a set of definition blocks.
    pub(super) fn compute_idf(&self, df: &[Vec<BlockId>], def_blocks: &[BlockId]) -> Vec<BlockId> {
        let n = df.len();
        let mut has_already = vec![false; n];
        let mut ever_on_worklist = vec![false; n];
        let mut worklist = VecDeque::new();
        for &b in def_blocks {
            if self.is_reachable(b) && !ever_on_worklist[b] {
                ever_on_worklist[b] = true;
                worklist.push_back(b);
            }
        }
        let mut result = Vec::new();
        while let Some(x) = worklist.pop_front() {
            for &y in &df[x] {
                if !has_already[y] {
                    has_already[y] = true;
                    result.push(y);
                    if !ever_on_worklist[y] {
                        ever_on_worklist[y] = true;
                        worklist.push_back(y);
                    }
                }
            }
        }
        result.sort_unstable();
        result
    }

    /// Discovers natural loops, sorted innermost-first (deepest nesting, smallest body).
    pub(super) fn find_natural_loops(&self, blocks: &[MirBasicBlock]) -> Vec<NaturalLoop> {
        let mut by_header: Vec<(BlockId, Vec<BlockId>)> = Vec::new();
        for &b in &self.rpo_order {
            for &succ in &blocks[b].succs {
                if self.dominates(succ, b) {
                    if let Some(entry) = by_header.iter_mut().find(|(h, _)| *h == succ) {
                        entry.1.push(b);
                    } else {
                        by_header.push((succ, vec![b]));
                    }
                }
            }
        }

        let mut loops: Vec<NaturalLoop> = by_header
            .into_iter()
            .map(|(header, backedges)| {
                let mut body = HashSet::new();
                body.insert(header);
                let mut work = Vec::new();
                for &be in &backedges {
                    if body.insert(be) {
                        work.push(be);
                    }
                }
                while let Some(cur) = work.pop() {
                    for &pred in &blocks[cur].preds {
                        if self.is_reachable(pred) && body.insert(pred) {
                            work.push(pred);
                        }
                    }
                }
                let mut body_sorted: Vec<BlockId> = body.iter().copied().collect();
                body_sorted.sort_by_key(|&bb| self.rpo_pos[bb]);
                let mut exits = Vec::new();
                for &bb in &body_sorted {
                    for &s in &blocks[bb].succs {
                        if !body.contains(&s) && !exits.contains(&s) {
                            exits.push(s);
                        }
                    }
                }
                NaturalLoop {
                    header,
                    backedges,
                    body,
                    body_sorted,
                    exits,
                    depth: 1,
                }
            })
            .collect();

        for i in 0..loops.len() {
            let mut d = 1usize;
            for j in 0..loops.len() {
                if i != j
                    && loops[j].body.contains(&loops[i].header)
                    && loops[i].body.len() < loops[j].body.len()
                {
                    d += 1;
                }
            }
            loops[i].depth = d;
        }
        loops.sort_by(|a, b| {
            b.depth
                .cmp(&a.depth)
                .then_with(|| a.body.len().cmp(&b.body.len()))
        });
        loops
    }
}

fn compute_postorder(
    bb: BlockId,
    blocks: &[MirBasicBlock],
    visited: &mut [bool],
    out: &mut Vec<BlockId>,
) {
    if visited[bb] {
        return;
    }
    visited[bb] = true;
    for &succ in &blocks[bb].succs {
        compute_postorder(succ, blocks, visited, out);
    }
    out.push(bb);
}

fn compute_idom(
    blocks: &[MirBasicBlock],
    rpo: &[BlockId],
    rpo_pos: &[usize],
) -> Vec<Option<BlockId>> {
    let mut idom = vec![None; blocks.len()];
    if rpo.is_empty() {
        return idom;
    }
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in rpo.iter().skip(1) {
            let mut new_idom = None;
            for &p in &blocks[bb].preds {
                if idom[p].is_none() {
                    continue;
                }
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

fn intersect_doms(
    mut b1: BlockId,
    mut b2: BlockId,
    idom: &[Option<BlockId>],
    rpo_pos: &[usize],
) -> BlockId {
    while b1 != b2 {
        while rpo_pos[b1] > rpo_pos[b2] {
            b1 = idom[b1].expect("reachable predecessor must have idom");
        }
        while rpo_pos[b2] > rpo_pos[b1] {
            b2 = idom[b2].expect("reachable predecessor must have idom");
        }
    }
    b1
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::*;
    use crate::mir::MirInst;

    #[test]
    fn test_dom_nested_loops_and_idf() {
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 }, // bb0: outer init
            MirInst::Label(1),                    // bb1: outer header
            MirInst::JumpIfZero { cond_reg: 0, target_label: 4 },
            MirInst::Label(2),                    // bb2: inner header
            MirInst::JumpIfZero { cond_reg: 0, target_label: 3 },
            MirInst::Jump(2),                     // bb4: inner latch
            MirInst::Label(3),                    // bb5: outer latch
            MirInst::Jump(1),
            MirInst::Label(4),                    // bb6: exit
            MirInst::Ret { src: 0 },
        ];
        let cfg = CfgGraph::build(&insts);
        let dom = DomTree::build(&cfg.blocks);
        let loops = dom.find_natural_loops(&cfg.blocks);
        assert_eq!(loops.len(), 2);
        // Innermost loop must appear first with depth 2.
        assert_eq!(loops[0].depth, 2);
        assert_eq!(loops[1].depth, 1);
        assert!(dom.dominates(loops[1].header, loops[0].header));
    }
}
