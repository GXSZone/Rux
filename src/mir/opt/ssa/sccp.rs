//! Inter-block Sparse Conditional Constant Propagation (Wegman-Zadeck SCCP)
//! with dead-edge pruning and single-predecessor Phi simplification.

use super::super::SsaOptReport;
use super::cfg::{visit_inst_vregs, BlockId};
use super::ssa_build::{SsaProgram, SsaTerminator};
use crate::core::BinaryOp;
use crate::mir::MirInst;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LatVal {
    Top,
    Const(i32),
    Bottom,
}

impl LatVal {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Bottom,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum UseSite {
    Phi(BlockId, usize),
    Inst(BlockId, usize),
    Term(BlockId),
}

pub(super) fn eval_i32_binop_safe(op: BinaryOp, l: i32, r: i32) -> Option<i32> {
    match op {
        BinaryOp::Add => Some(l.wrapping_add(r)),
        BinaryOp::Sub => Some(l.wrapping_sub(r)),
        BinaryOp::Mul => Some(l.wrapping_mul(r)),
        BinaryOp::Div => (r != 0 && !(l == i32::MIN && r == -1)).then(|| l.wrapping_div(r)),
        BinaryOp::Rem => (r != 0 && !(l == i32::MIN && r == -1)).then(|| l.wrapping_rem(r)),
        BinaryOp::BitAnd => Some(l & r),
        BinaryOp::BitOr => Some(l | r),
        BinaryOp::BitXor => Some(l ^ r),
        BinaryOp::Shl => Some(l.wrapping_shl((r as u32) & 31)),
        BinaryOp::Shr => Some(l.wrapping_shr((r as u32) & 31)),
        BinaryOp::UShr => Some((l as u32).wrapping_shr((r as u32) & 31) as i32),
        BinaryOp::Eq => Some(i32::from(l == r)),
        BinaryOp::Ne => Some(i32::from(l != r)),
        BinaryOp::Lt => Some(i32::from(l < r)),
        BinaryOp::Le => Some(i32::from(l <= r)),
        BinaryOp::Gt => Some(i32::from(l > r)),
        BinaryOp::Ge => Some(i32::from(l >= r)),
        BinaryOp::UDiv => (r != 0).then(|| ((l as u32).wrapping_div(r as u32)) as i32),
        BinaryOp::URem => (r != 0).then(|| ((l as u32).wrapping_rem(r as u32)) as i32),
        BinaryOp::ULt => Some(i32::from((l as u32) < (r as u32))),
        BinaryOp::ULe => Some(i32::from((l as u32) <= (r as u32))),
        BinaryOp::UGt => Some(i32::from((l as u32) > (r as u32))),
        BinaryOp::UGe => Some(i32::from((l as u32) >= (r as u32))),
    }
}

/// Runs Wegman-Zadeck SCCP over `ssa`, folding constants and pruning unreachable CFG edges.
/// Returns `true` when CFG topology changed and dominators must be recomputed.
pub(super) fn run_sccp(ssa: &mut SsaProgram, report: &mut SsaOptReport) -> bool {
    let n_blocks = ssa.blocks.len();
    if n_blocks == 0 {
        return false;
    }

    let mut use_sites: HashMap<u16, Vec<UseSite>> = HashMap::new();
    for bb in 0..n_blocks {
        if !ssa.reachable[bb] {
            continue;
        }
        for (p_idx, phi) in ssa.blocks[bb].phis.iter().enumerate() {
            for &(_, arg) in &phi.args {
                use_sites.entry(arg).or_default().push(UseSite::Phi(bb, p_idx));
            }
        }
        for (i_idx, &inst) in ssa.blocks[bb].insts.iter().enumerate() {
            visit_inst_vregs(inst, |r, is_def| {
                if !is_def {
                    use_sites.entry(r).or_default().push(UseSite::Inst(bb, i_idx));
                }
            });
        }
        if let SsaTerminator::BranchIfZero { cond, .. } = ssa.blocks[bb].term {
            use_sites.entry(cond).or_default().push(UseSite::Term(bb));
        }
    }

    let mut lat = vec![LatVal::Top; ssa.next_vreg as usize + 1];
    let mut exec_block = vec![false; n_blocks];
    let mut exec_edges: HashSet<(BlockId, BlockId)> = HashSet::new();
    let mut cfg_wl: VecDeque<(Option<BlockId>, BlockId)> = VecDeque::new();
    let mut ssa_wl: VecDeque<u16> = VecDeque::new();

    cfg_wl.push_back((None, 0));

    let update_val = |v: u16,
                      new_lat: LatVal,
                      lat: &mut [LatVal],
                      ssa_wl: &mut VecDeque<u16>| {
        let idx = v as usize;
        if idx >= lat.len() {
            return;
        }
        let merged = lat[idx].meet(new_lat);
        if merged != lat[idx] {
            lat[idx] = merged;
            ssa_wl.push_back(v);
        }
    };

    let eval_phi = |bb: BlockId,
                    p_idx: usize,
                    ssa: &SsaProgram,
                    lat: &mut [LatVal],
                    exec_edges: &HashSet<(BlockId, BlockId)>,
                    ssa_wl: &mut VecDeque<u16>| {
        let phi = &ssa.blocks[bb].phis[p_idx];
        if !ssa.is_i32_scalar(phi.dst) {
            update_val(phi.dst, LatVal::Bottom, lat, ssa_wl);
            return;
        }
        let mut acc = LatVal::Top;
        for &(pred, arg) in &phi.args {
            if exec_edges.contains(&(pred, bb)) {
                let v = lat.get(arg as usize).copied().unwrap_or(LatVal::Bottom);
                acc = acc.meet(v);
            }
        }
        update_val(phi.dst, acc, lat, ssa_wl);
    };

    let eval_inst = |bb: BlockId,
                     i_idx: usize,
                     ssa: &SsaProgram,
                     lat: &mut [LatVal],
                     ssa_wl: &mut VecDeque<u16>| {
        let inst = ssa.blocks[bb].insts[i_idx];
        match inst {
            MirInst::LoadImm { dst, imm } => {
                update_val(dst, LatVal::Const(imm), lat, ssa_wl);
            }
            MirInst::MoveReg { dst, src } => {
                let v = if ssa.is_i32_scalar(dst) && ssa.is_i32_scalar(src) {
                    lat.get(src as usize).copied().unwrap_or(LatVal::Bottom)
                } else {
                    LatVal::Bottom
                };
                update_val(dst, v, lat, ssa_wl);
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let lv = lat.get(lhs as usize).copied().unwrap_or(LatVal::Bottom);
                let rv = lat.get(rhs as usize).copied().unwrap_or(LatVal::Bottom);
                let res = match (op, lv, rv) {
                    (_, LatVal::Const(l), LatVal::Const(r)) => {
                        eval_i32_binop_safe(op, l, r).map_or(LatVal::Bottom, LatVal::Const)
                    }
                    (BinaryOp::Mul | BinaryOp::BitAnd, LatVal::Const(0), x)
                    | (BinaryOp::Mul | BinaryOp::BitAnd, x, LatVal::Const(0))
                        if x != LatVal::Top =>
                    {
                        LatVal::Const(0)
                    }
                    (_, LatVal::Top, _) | (_, _, LatVal::Top) => LatVal::Top,
                    _ => LatVal::Bottom,
                };
                update_val(dst, res, lat, ssa_wl);
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                if !ssa.is_i32_scalar(dst) {
                    update_val(dst, LatVal::Bottom, lat, ssa_wl);
                    return;
                }
                let cv = lat.get(cond_reg as usize).copied().unwrap_or(LatVal::Bottom);
                let tv = lat.get(true_val as usize).copied().unwrap_or(LatVal::Bottom);
                let fv = lat.get(false_val as usize).copied().unwrap_or(LatVal::Bottom);
                let res = match cv {
                    LatVal::Top => LatVal::Top,
                    LatVal::Const(c) => if c != 0 { tv } else { fv },
                    LatVal::Bottom => tv.meet(fv),
                };
                update_val(dst, res, lat, ssa_wl);
            }
            other => {
                visit_inst_vregs(other, |d, is_def| {
                    if is_def {
                        update_val(d, LatVal::Bottom, lat, ssa_wl);
                    }
                });
            }
        }
    };

    let eval_term = |bb: BlockId,
                     ssa: &SsaProgram,
                     lat: &[LatVal],
                     cfg_wl: &mut VecDeque<(Option<BlockId>, BlockId)>| {
        match ssa.blocks[bb].term {
            SsaTerminator::Fallthrough { next } | SsaTerminator::Jump { target: next } => {
                cfg_wl.push_back((Some(bb), next));
            }
            SsaTerminator::BranchIfZero {
                cond,
                zero_target,
                fallthrough,
            } => {
                match lat.get(cond as usize).copied().unwrap_or(LatVal::Bottom) {
                    LatVal::Top => {}
                    LatVal::Const(0) => cfg_wl.push_back((Some(bb), zero_target)),
                    LatVal::Const(_) => cfg_wl.push_back((Some(bb), fallthrough)),
                    LatVal::Bottom => {
                        cfg_wl.push_back((Some(bb), zero_target));
                        cfg_wl.push_back((Some(bb), fallthrough));
                    }
                }
            }
            SsaTerminator::Return { .. } | SsaTerminator::Unreachable => {}
        }
    };

    while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
        while let Some((pred_opt, bb)) = cfg_wl.pop_front() {
            if let Some(p) = pred_opt {
                if !exec_edges.insert((p, bb)) {
                    continue;
                }
            }
            let first_visit = !exec_block[bb];
            exec_block[bb] = true;
            for p_idx in 0..ssa.blocks[bb].phis.len() {
                eval_phi(bb, p_idx, ssa, &mut lat, &exec_edges, &mut ssa_wl);
            }
            if first_visit {
                for i_idx in 0..ssa.blocks[bb].insts.len() {
                    eval_inst(bb, i_idx, ssa, &mut lat, &mut ssa_wl);
                }
                eval_term(bb, ssa, &lat, &mut cfg_wl);
            }
        }

        while let Some(v) = ssa_wl.pop_front() {
            if let Some(sites) = use_sites.get(&v) {
                for &site in sites {
                    match site {
                        UseSite::Phi(bb, p_idx) if exec_block[bb] => {
                            eval_phi(bb, p_idx, ssa, &mut lat, &exec_edges, &mut ssa_wl);
                        }
                        UseSite::Inst(bb, i_idx) if exec_block[bb] => {
                            eval_inst(bb, i_idx, ssa, &mut lat, &mut ssa_wl);
                        }
                        UseSite::Term(bb) if exec_block[bb] => {
                            eval_term(bb, ssa, &lat, &mut cfg_wl);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Materialize folded constants and prune dead edges/blocks.
    let mut cfg_changed = false;
    let mut folded = 0usize;
    let mut single_arg_replacements = Vec::new();

    for bb in 0..n_blocks {
        if !exec_block[bb] {
            if ssa.reachable[bb] {
                cfg_changed = true;
            }
            ssa.blocks[bb].phis.clear();
            ssa.blocks[bb].insts.clear();
            ssa.blocks[bb].term = SsaTerminator::Unreachable;
            continue;
        }

        // Prune dead incoming edges from Phis and fold constant/single-arm Phis.
        let old_phis = std::mem::take(&mut ssa.blocks[bb].phis);
        let mut const_inits = Vec::new();
        for mut phi in old_phis {
            phi.args.retain(|&(pred, _)| exec_edges.contains(&(pred, bb)));
            if let Some(LatVal::Const(c)) = lat.get(phi.dst as usize).copied() {
                const_inits.push(MirInst::LoadImm { dst: phi.dst, imm: c });
                folded += 1;
            } else if phi.args.len() == 1 {
                single_arg_replacements.push((phi.dst, phi.args[0].1));
                folded += 1;
            } else if !phi.args.is_empty() {
                ssa.blocks[bb].phis.push(phi);
            }
        }
        if !const_inits.is_empty() {
            const_inits.append(&mut ssa.blocks[bb].insts);
            ssa.blocks[bb].insts = const_inits;
        }

        // Replace foldable pure instructions with LoadImm.
        for inst in &mut ssa.blocks[bb].insts {
            let fold_dst = match *inst {
                MirInst::MoveReg { dst, .. }
                | MirInst::BinOp { dst, .. }
                | MirInst::Select { dst, .. } => {
                    if let Some(LatVal::Const(c)) = lat.get(dst as usize).copied() {
                        Some((dst, c))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((dst, imm)) = fold_dst {
                *inst = MirInst::LoadImm { dst, imm };
                folded += 1;
            }
        }

        // Prune constant conditional branches.
        if let SsaTerminator::BranchIfZero {
            cond,
            zero_target,
            fallthrough,
        } = ssa.blocks[bb].term
        {
            if let Some(LatVal::Const(c)) = lat.get(cond as usize).copied() {
                let target = if c == 0 { zero_target } else { fallthrough };
                ssa.blocks[bb].term = SsaTerminator::Jump { target };
                cfg_changed = true;
                folded += 1;
            }
        }
    }

    for (old_v, new_v) in single_arg_replacements {
        ssa.replace_all_uses(old_v, new_v);
    }

    report.sccp_folded += folded;
    cfg_changed
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::dom::DomTree;
    use super::super::phi_elim::eliminate_phis;
    use super::super::ssa_build::build_ssa;
    use super::*;

    #[test]
    fn test_sccp_prunes_dead_branch_and_folds_phi() {
        // x = 5; y = x + 3; if (y == 8) -> then { res = 42 } else { res = 99 }; return res
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::LoadImm { dst: 1, imm: 3 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 0, rhs: 1 },
            MirInst::LoadImm { dst: 3, imm: 8 },
            MirInst::BinOp { op: BinaryOp::Eq, dst: 4, lhs: 2, rhs: 3 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 1 },
            MirInst::LoadImm { dst: 5, imm: 42 },
            MirInst::Jump(2),
            MirInst::Label(1),
            MirInst::LoadImm { dst: 5, imm: 99 },
            MirInst::Label(2),
            MirInst::Ret { src: 5 },
        ];
        let cfg = CfgGraph::build(&insts);
        let dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&insts, &cfg, &dom).unwrap();
        let mut report = SsaOptReport::default();
        let cfg_changed = run_sccp(&mut ssa, &mut report);
        assert!(cfg_changed);
        assert!(report.sccp_folded >= 3);
        let out = eliminate_phis(ssa, true).unwrap();
        assert!(!out.iter().any(|i| matches!(i, MirInst::JumpIfZero { .. })));
        assert!(!out.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 99, .. })));
        assert!(out.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 42, .. })));
    }
}
