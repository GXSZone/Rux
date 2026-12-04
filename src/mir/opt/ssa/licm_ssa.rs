//! Global SSA Loop-Invariant Code Motion (LICM) with automatic preheader synthesis
//! and memory-effect alias checking.

use super::super::{OptCostBudget, SsaOptReport};
use super::cfg::{classify_mem_effect, is_pure_speculative_inst, visit_inst_vregs, BlockId, MemEffect};
use super::dom::{DomTree, NaturalLoop};
use super::ssa_build::{SsaBlock, SsaPhi, SsaProgram, SsaTerminator};
use crate::mir::{MirFloatOp, MirInst};
use std::collections::HashSet;

const MAX_HOISTED_CONSTS_PER_LOOP: usize = 8;

/// Ensures `lp` has a dedicated single-successor preheader block dominating `lp.header`.
/// Returns `(preheader_id, created_new_block)`.
pub(super) fn ensure_loop_preheader(
    ssa: &mut SsaProgram,
    lp: &NaturalLoop,
) -> Option<(BlockId, bool)> {
    let outside_preds: Vec<BlockId> = ssa.blocks[lp.header]
        .preds
        .iter()
        .copied()
        .filter(|p| ssa.reachable.get(*p).copied().unwrap_or(false) && !lp.body.contains(p))
        .collect();
    if outside_preds.is_empty() {
        return None;
    }
    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        if ssa.blocks[p].succs.len() == 1 && ssa.blocks[p].succs[0] == lp.header {
            return Some((p, false));
        }
    }

    let pre_id = ssa.blocks.len();
    let pre_lbl = ssa.alloc_label()?;
    let mut pre_phis = Vec::new();

    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        for phi in &mut ssa.blocks[lp.header].phis {
            for (pred, _) in &mut phi.args {
                if *pred == p {
                    *pred = pre_id;
                }
            }
        }
    } else {
        let mut phis = std::mem::take(&mut ssa.blocks[lp.header].phis);
        for phi in &mut phis {
            let mut out_args = Vec::new();
            let mut back_args = Vec::new();
            for &(pred, val) in &phi.args {
                if outside_preds.contains(&pred) {
                    out_args.push((pred, val));
                } else {
                    back_args.push((pred, val));
                }
            }
            if out_args.len() > 1 {
                let is_fp_w = !ssa.is_i32_scalar(phi.dst);
                let Some(merged) = ssa.alloc_vreg(phi.orig_reg, is_fp_w) else {
                    ssa.blocks[lp.header].phis = phis;
                    return None;
                };
                pre_phis.push(SsaPhi {
                    dst: merged,
                    orig_reg: phi.orig_reg,
                    args: out_args,
                });
                back_args.push((pre_id, merged));
                phi.args = back_args;
            } else if let Some((_, v)) = out_args.first() {
                back_args.push((pre_id, *v));
                phi.args = back_args;
            }
        }
        ssa.blocks[lp.header].phis = phis;
    }

    for &p in &outside_preds {
        match &mut ssa.blocks[p].term {
            SsaTerminator::Fallthrough { next } if *next == lp.header => *next = pre_id,
            SsaTerminator::Jump { target } if *target == lp.header => *target = pre_id,
            SsaTerminator::BranchIfZero {
                zero_target,
                fallthrough,
                ..
            } => {
                if *zero_target == lp.header {
                    *zero_target = pre_id;
                }
                if *fallthrough == lp.header {
                    *fallthrough = pre_id;
                }
            }
            _ => {}
        }
        for s in &mut ssa.blocks[p].succs {
            if *s == lp.header {
                *s = pre_id;
            }
        }
    }
    ssa.blocks[lp.header]
        .preds
        .retain(|p| !outside_preds.contains(p));
    ssa.blocks[lp.header].preds.push(pre_id);

    ssa.blocks.push(SsaBlock {
        id: pre_id,
        label: Some(pre_lbl),
        phis: pre_phis,
        insts: Vec::new(),
        term: SsaTerminator::Jump { target: lp.header },
        preds: outside_preds,
        succs: vec![lp.header],
    });
    ssa.reachable.push(true);
    Some((pre_id, true))
}

pub(super) struct LoopMemSummary {
    pub(super) mem_clean: bool,
    pub(super) written_slots: HashSet<u16>,
    pub(super) loop_defs: HashSet<u16>,
}

pub(super) fn summarize_loop(ssa: &SsaProgram, lp: &NaturalLoop) -> LoopMemSummary {
    let mut mem_clean = true;
    let mut written_slots = HashSet::new();
    let mut loop_defs = HashSet::new();

    for &bb in &lp.body_sorted {
        for phi in &ssa.blocks[bb].phis {
            loop_defs.insert(phi.dst);
        }
        for &inst in &ssa.blocks[bb].insts {
            visit_inst_vregs(inst, |r, is_def| {
                if is_def {
                    loop_defs.insert(r);
                }
            });
            match classify_mem_effect(inst) {
                MemEffect::None | MemEffect::ReadSlot(_) | MemEffect::ReadVec(_) => {}
                MemEffect::WriteSlot(s) => {
                    written_slots.insert(s);
                }
                MemEffect::WriteSlotRange(s, cnt) => {
                    for off in 0..cnt {
                        written_slots.insert(s.saturating_add(off));
                    }
                }
                MemEffect::WriteVec(base) => {
                    for off in 0..4u16 {
                        written_slots.insert(base.saturating_add(off));
                    }
                }
                MemEffect::OpaqueMem | MemEffect::CallOrBarrier => {
                    mem_clean = false;
                }
            }
        }
    }

    LoopMemSummary {
        mem_clean,
        written_slots,
        loop_defs,
    }
}

fn can_hoist_inst(
    inst: MirInst,
    summary: &LoopMemSummary,
    const_budget: &mut usize,
) -> bool {
    let mut uses_invariant = true;
    visit_inst_vregs(inst, |r, is_def| {
        if !is_def && summary.loop_defs.contains(&r) {
            uses_invariant = false;
        }
    });
    if !uses_invariant {
        return false;
    }

    match inst {
        MirInst::LoadImm { .. } | MirInst::LoadImm64 { .. } => {
            if *const_budget > 0 {
                *const_budget -= 1;
                true
            } else {
                false
            }
        }
        MirInst::StackLoad { base_slot, has_index: false, .. } => {
            summary.mem_clean && !summary.written_slots.contains(&base_slot)
        }
        MirInst::StackLoad64 { base_slot, has_index: false, .. } => {
            summary.mem_clean
                && !summary.written_slots.contains(&base_slot)
                && !summary.written_slots.contains(&(base_slot + 1))
        }
        MirInst::FloatOp(MirFloatOp::StackLoad { base_slot, has_index: false, is_f64, .. }) => {
            summary.mem_clean
                && !summary.written_slots.contains(&base_slot)
                && (!is_f64 || !summary.written_slots.contains(&(base_slot + 1)))
        }
        other => is_pure_speculative_inst(other),
    }
}

/// Runs global SSA LICM across all natural loops (innermost-first).
pub(super) fn run_licm(
    ssa: &mut SsaProgram,
    dom: &mut DomTree,
    _budget: &OptCostBudget,
    report: &mut SsaOptReport,
) {
    let mut processed_headers = HashSet::new();
    loop {
        let loops = dom.find_natural_loops(&ssa_blocks_as_mir(ssa));
        let Some(lp) = loops.into_iter().find(|l| !processed_headers.contains(&l.header)) else {
            break;
        };
        processed_headers.insert(lp.header);

        // Require single entry via header (no external jumps into interior body blocks).
        let has_interior_entry = lp.body_sorted.iter().any(|&bb| {
            bb != lp.header
                && ssa.blocks[bb]
                    .preds
                    .iter()
                    .any(|p| ssa.reachable[*p] && !lp.body.contains(p))
        });
        if has_interior_entry {
            continue;
        }

        let Some((pre_id, created)) = ensure_loop_preheader(ssa, &lp) else {
            continue;
        };

        let mut summary = summarize_loop(ssa, &lp);
        let mut const_budget = MAX_HOISTED_CONSTS_PER_LOOP;

        // Iteratively hoist invariant chains in RPO order across loop blocks.
        loop {
            let mut iter_hoisted = false;
            for &bb in &lp.body_sorted {
                let block_insts = std::mem::take(&mut ssa.blocks[bb].insts);
                let mut kept = Vec::with_capacity(block_insts.len());
                for inst in block_insts {
                    if can_hoist_inst(inst, &summary, &mut const_budget) {
                        ssa.blocks[pre_id].insts.push(inst);
                        visit_inst_vregs(inst, |r, is_def| {
                            if is_def {
                                summary.loop_defs.remove(&r);
                            }
                        });
                        report.licm_hoisted += 1;
                        iter_hoisted = true;
                    } else {
                        kept.push(inst);
                    }
                }
                ssa.blocks[bb].insts = kept;
            }
            if !iter_hoisted {
                break;
            }
        }

        if created {
            *dom = ssa.rebuild_cfg_and_dom();
        }
    }
}

pub(super) fn ssa_blocks_as_mir(ssa: &SsaProgram) -> Vec<super::cfg::MirBasicBlock> {
    ssa.blocks
        .iter()
        .map(|b| super::cfg::MirBasicBlock {
            id: b.id,
            entry_label: b.label,
            inst_start: 0,
            inst_end: b.insts.len(),
            preds: b.preds.clone(),
            succs: b.succs.clone(),
            terminator: match b.term {
                SsaTerminator::Fallthrough { next } => super::cfg::MirTerminator::Fallthrough { next },
                SsaTerminator::Jump { target } => super::cfg::MirTerminator::Jump { target },
                SsaTerminator::BranchIfZero { cond, zero_target, fallthrough } => {
                    super::cfg::MirTerminator::BranchIfZero {
                        cond_reg: cond,
                        zero_target,
                        fallthrough,
                    }
                }
                SsaTerminator::Return { .. } | SsaTerminator::Unreachable => {
                    super::cfg::MirTerminator::Return
                }
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::phi_elim::eliminate_phis;
    use super::super::ssa_build::build_ssa;
    use super::*;
    use crate::core::BinaryOp;
    use crate::mir::MirVecOp;

    #[test]
    fn test_licm_hoists_invariant_vec_len_and_stride_into_preheader() {
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 }, // sum = 0
            MirInst::LoadImm { dst: 1, imm: 0 }, // i = 0
            MirInst::LoadImm { dst: 2, imm: 10 },
            MirInst::Label(0),
            MirInst::StackLoad { dst: 3, base_slot: 2, index_reg: 0, has_index: false }, // vec.len invariant
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 3, rhs: 2 },               // invariant chain
            MirInst::BinOp { op: BinaryOp::Lt, dst: 5, lhs: 1, rhs: 4 },
            MirInst::JumpIfZero { cond_reg: 5, target_label: 1 },
            MirInst::VecOp(MirVecOp::Get { dst: 6, base_slot: 0, index_reg: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 6 },
            MirInst::LoadImm { dst: 7, imm: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 1, rhs: 7 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ];
        let cfg = CfgGraph::build(&insts);
        let mut dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&insts, &cfg, &dom).unwrap();
        let mut report = SsaOptReport::default();
        run_licm(&mut ssa, &mut dom, &OptCostBudget::release_default(), &mut report);
        assert!(report.licm_hoisted >= 2);
        let out = eliminate_phis(ssa, true).unwrap();
        // Loop header Label(0) must appear AFTER the hoisted StackLoad(base_slot: 2).
        let lbl0 = out.iter().position(|i| matches!(i, MirInst::Label(0))).unwrap();
        let sl_pos = out.iter().position(|i| matches!(i, MirInst::StackLoad { base_slot: 2, .. })).unwrap();
        assert!(sl_pos < lbl0, "StackLoad must be hoisted before loop header: {:?}", out);
    }
}
