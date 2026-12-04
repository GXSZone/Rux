//! SSA destruction (Phi elimination): interference-safe copy coalescing,
//! critical-edge splitting, parallel-copy sequentialization, and MIR linearization.

use super::cfg::{rewrite_inst_vregs, visit_inst_vregs, BlockId};
use super::ssa_build::{SsaBlock, SsaProgram, SsaTerminator};
use crate::mir::MirInst;
use std::collections::{HashMap, HashSet};

/// Lowers `ssa` back into valid flat 3-address `Vec<MirInst>`.
pub(super) fn eliminate_phis(mut ssa: SsaProgram, enable_coalesce_hints: bool) -> Option<Vec<MirInst>> {
    if enable_coalesce_hints {
        coalesce_single_use_backedge_phis(&mut ssa);
    }

    // Collect per-edge parallel copies `(dst, src)` for every Phi across reachable blocks.
    let mut edge_copies: HashMap<(BlockId, BlockId), Vec<(u16, u16)>> = HashMap::new();
    let n_orig = ssa.blocks.len();
    for bb in 0..n_orig {
        if !ssa.reachable.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let phis = std::mem::take(&mut ssa.blocks[bb].phis);
        for phi in phis {
            for (pred, arg) in phi.args {
                if arg != phi.dst && ssa.reachable.get(pred).copied().unwrap_or(false) {
                    edge_copies.entry((pred, bb)).or_default().push((phi.dst, arg));
                }
            }
        }
    }

    // Sequentialize edge copies, splitting critical edges (`pred.succs.len() > 1`) via trampolines.
    let mut keys: Vec<(BlockId, BlockId)> = edge_copies.keys().copied().collect();
    keys.sort_unstable();
    for (pred, succ) in keys {
        let copies = edge_copies.remove(&(pred, succ)).unwrap_or_default();
        if copies.is_empty() {
            continue;
        }
        let seq_moves = sequentialize_parallel_copies(copies, &mut ssa)?;
        if ssa.blocks[pred].succs.len() <= 1 {
            ssa.blocks[pred].insts.extend(seq_moves);
        } else {
            let tramp_id = ssa.blocks.len();
            let tramp_lbl = ssa.alloc_label()?;
            ssa.blocks.push(SsaBlock {
                id: tramp_id,
                label: Some(tramp_lbl),
                phis: Vec::new(),
                insts: seq_moves,
                term: SsaTerminator::Jump { target: succ },
                preds: vec![pred],
                succs: vec![succ],
            });
            ssa.reachable.push(true);
            match &mut ssa.blocks[pred].term {
                SsaTerminator::BranchIfZero {
                    zero_target,
                    fallthrough,
                    ..
                } => {
                    if *zero_target == succ {
                        *zero_target = tramp_id;
                    }
                    if *fallthrough == succ {
                        *fallthrough = tramp_id;
                    }
                }
                SsaTerminator::Jump { target } if *target == succ => *target = tramp_id,
                SsaTerminator::Fallthrough { next } if *next == succ => *next = tramp_id,
                _ => {}
            }
        }
    }

    Some(linearize_blocks(&mut ssa))
}

/// Coalesces `Phi { dst, args: [.., (pred, arg)] }` when `arg` is defined in `pred`,
/// used solely by this Phi, and `dst` is dead after `arg`'s definition in `pred`.
fn coalesce_single_use_backedge_phis(ssa: &mut SsaProgram) {
    let mut use_counts: HashMap<u16, usize> = HashMap::new();
    for bb in 0..ssa.blocks.len() {
        if !ssa.reachable.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for phi in &ssa.blocks[bb].phis {
            for &(_, arg) in &phi.args {
                *use_counts.entry(arg).or_insert(0) += 1;
            }
        }
        for &inst in &ssa.blocks[bb].insts {
            visit_inst_vregs(inst, |r, is_def| {
                if !is_def {
                    *use_counts.entry(r).or_insert(0) += 1;
                }
            });
        }
        match ssa.blocks[bb].term {
            SsaTerminator::BranchIfZero { cond, .. } => {
                *use_counts.entry(cond).or_insert(0) += 1;
            }
            SsaTerminator::Return { src } => {
                *use_counts.entry(src).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    for bb in 0..ssa.blocks.len() {
        if !ssa.reachable.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let phi_len = ssa.blocks[bb].phis.len();
        let all_phi_dsts: HashSet<u16> = ssa.blocks[bb].phis.iter().map(|p| p.dst).collect();
        for p_idx in 0..phi_len {
            let dst = ssa.blocks[bb].phis[p_idx].dst;
            let args = ssa.blocks[bb].phis[p_idx].args.clone();
            for (pred, arg) in args {
                if arg == dst || use_counts.get(&arg).copied().unwrap_or(0) != 1 {
                    continue;
                }
                if ssa.blocks[pred].succs.len() != 1 || all_phi_dsts.contains(&arg) {
                    continue;
                }
                // Verify `arg` is defined by a single-def instruction in `pred` and `dst`
                // has no uses after that definition in `pred` (nor in any Phi of `bb` on `pred`).
                let other_phi_reads_dst = ssa.blocks[bb].phis.iter().enumerate().any(|(oi, op)| {
                    oi != p_idx && op.args.iter().any(|&(ep, ea)| ep == pred && ea == dst)
                });
                if other_phi_reads_dst {
                    continue;
                }
                let mut def_pos = None;
                let mut def_count_in_inst = 0usize;
                for (i_idx, &inst) in ssa.blocks[pred].insts.iter().enumerate() {
                    let mut has_arg = false;
                    let mut defs_n = 0usize;
                    visit_inst_vregs(inst, |r, is_def| {
                        if is_def {
                            defs_n += 1;
                            if r == arg {
                                has_arg = true;
                            }
                        }
                    });
                    if has_arg {
                        def_pos = Some(i_idx);
                        def_count_in_inst = defs_n;
                        break;
                    }
                }
                let Some(d_pos) = def_pos else { continue };
                if def_count_in_inst != 1 {
                    continue;
                }
                let mut dst_used_after = false;
                for &inst in &ssa.blocks[pred].insts[d_pos + 1..] {
                    visit_inst_vregs(inst, |r, is_def| {
                        if !is_def && r == dst {
                            dst_used_after = true;
                        }
                    });
                }
                if match ssa.blocks[pred].term {
                    SsaTerminator::BranchIfZero { cond, .. } => cond == dst,
                    SsaTerminator::Return { src } => src == dst,
                    _ => false,
                } {
                    dst_used_after = true;
                }
                if dst_used_after {
                    continue;
                }

                // Safe to coalesce: define `dst` directly at `d_pos` and update the Phi arg.
                let orig_inst = ssa.blocks[pred].insts[d_pos];
                ssa.blocks[pred].insts[d_pos] =
                    rewrite_inst_vregs(orig_inst, |u| u, |d| if d == arg { dst } else { d });
                for (_, ea) in &mut ssa.blocks[bb].phis[p_idx].args {
                    if *ea == arg {
                        *ea = dst;
                    }
                }
            }
        }
    }
}

/// Converts simultaneous parallel copies `[(dst, src)]` into sequential `MoveReg`s.
fn sequentialize_parallel_copies(
    mut copies: Vec<(u16, u16)>,
    ssa: &mut SsaProgram,
) -> Option<Vec<MirInst>> {
    copies.retain(|&(d, s)| d != s);
    let mut moves = Vec::with_capacity(copies.len() + 2);
    while !copies.is_empty() {
        let ready_idx = copies.iter().position(|&(d, _)| {
            !copies.iter().any(|&(_, s)| s == d)
        });
        if let Some(idx) = ready_idx {
            let (dst, src) = copies.swap_remove(idx);
            moves.push(MirInst::MoveReg { dst, src });
        } else {
            // Break cycle `(d, s)` by saving `d` into a fresh temporary register.
            let (d, _s) = copies[0];
            let fp_w = !ssa.is_i32_scalar(d);
            let tmp = ssa.alloc_vreg(d, fp_w)?;
            moves.push(MirInst::MoveReg { dst: tmp, src: d });
            for (_, src) in &mut copies {
                if *src == d {
                    *src = tmp;
                }
            }
        }
    }
    Some(moves)
}

fn linearize_blocks(ssa: &mut SsaProgram) -> Vec<MirInst> {
    // Order reachable blocks starting with 0, preserving original order and placing
    // appended trampoline/preheader blocks as encountered in a CFG walk.
    let mut order = Vec::with_capacity(ssa.blocks.len());
    let mut visited = vec![false; ssa.blocks.len()];
    for bb in 0..ssa.blocks.len() {
        if ssa.reachable.get(bb).copied().unwrap_or(false) && !visited[bb] {
            visited[bb] = true;
            order.push(bb);
        }
    }
    let mut pos_in_order = vec![usize::MAX; ssa.blocks.len()];
    for (idx, &bb) in order.iter().enumerate() {
        pos_in_order[bb] = idx;
    }

    // Assign unique labels to blocks that are non-fallthrough targets.
    let mut used_lbls = HashSet::new();
    let mut block_lbl = vec![None; ssa.blocks.len()];
    for &bb in &order {
        if let Some(l) = ssa.blocks[bb].label {
            if used_lbls.insert(l) {
                block_lbl[bb] = Some(l);
            }
        }
    }
    let mut need_label = vec![false; ssa.blocks.len()];
    for (ord_idx, &bb) in order.iter().enumerate() {
        let next_bb = order.get(ord_idx + 1).copied();
        match ssa.blocks[bb].term {
            SsaTerminator::Fallthrough { next } | SsaTerminator::Jump { target: next } => {
                if Some(next) != next_bb {
                    need_label[next] = true;
                }
            }
            SsaTerminator::BranchIfZero { zero_target, fallthrough, .. } => {
                need_label[zero_target] = true;
                if Some(fallthrough) != next_bb {
                    need_label[fallthrough] = true;
                }
            }
            SsaTerminator::Return { .. } | SsaTerminator::Unreachable => {}
        }
    }
    for &bb in &order {
        if need_label[bb] && block_lbl[bb].is_none() {
            if let Some(l) = ssa.alloc_label() {
                block_lbl[bb] = Some(l);
            }
        }
    }

    let mut out = Vec::with_capacity(order.len() * 6);
    for (ord_idx, &bb) in order.iter().enumerate() {
        if need_label[bb] {
            if let Some(lbl) = block_lbl[bb] {
                out.push(MirInst::Label(lbl));
            }
        }
        out.extend_from_slice(&ssa.blocks[bb].insts);
        let next_bb = order.get(ord_idx + 1).copied();
        match ssa.blocks[bb].term {
            SsaTerminator::Fallthrough { next } | SsaTerminator::Jump { target: next } => {
                if Some(next) != next_bb {
                    if let Some(lbl) = block_lbl[next] {
                        out.push(MirInst::Jump(lbl));
                    }
                }
            }
            SsaTerminator::BranchIfZero { cond, zero_target, fallthrough } => {
                if let Some(zlbl) = block_lbl[zero_target] {
                    out.push(MirInst::JumpIfZero {
                        cond_reg: cond,
                        target_label: zlbl,
                    });
                }
                if Some(fallthrough) != next_bb {
                    if let Some(flbl) = block_lbl[fallthrough] {
                        out.push(MirInst::Jump(flbl));
                    }
                }
            }
            SsaTerminator::Return { src } => out.push(MirInst::Ret { src }),
            SsaTerminator::Unreachable => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::dom::DomTree;
    use super::super::ssa_build::build_ssa;
    use super::*;
    use crate::core::{BinaryOp, SymbolId};
    use crate::mir::{MirFunction, MirModule, MirOptStats, MirVm};

    fn eval_mir(insts: Vec<MirInst>, args: &[i32]) -> i32 {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(), debug_meta: None,
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        let module = MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(), source_files: None,
        };
        MirVm::execute(&module, args).0
    }

    #[test]
    fn test_phi_elim_preserves_fib_swap_cycle_and_critical_edge() {
        // Cyclic swap inside loop: (a, b) = (b, a + b), plus critical edge from BranchIfZero.
        let raw = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // n
            MirInst::LoadImm { dst: 1, imm: 0 },         // a = 0
            MirInst::LoadImm { dst: 2, imm: 1 },         // b = 1
            MirInst::LoadImm { dst: 3, imm: 0 },         // i = 0
            MirInst::LoadImm { dst: 4, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 5, lhs: 3, rhs: 0 },
            MirInst::JumpIfZero { cond_reg: 5, target_label: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 6, lhs: 1, rhs: 2 },
            MirInst::MoveReg { dst: 1, src: 2 },
            MirInst::MoveReg { dst: 2, src: 6 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 3, lhs: 3, rhs: 4 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 1 },
        ];
        let cfg = CfgGraph::build(&raw);
        let dom = DomTree::build(&cfg.blocks);
        let ssa = build_ssa(&raw, &cfg, &dom).unwrap();
        let roundtrip = eliminate_phis(ssa, true).unwrap();
        for n in [0, 1, 2, 5, 10, 15] {
            assert_eq!(eval_mir(raw.clone(), &[n]), eval_mir(roundtrip.clone(), &[n]));
        }
    }
}
