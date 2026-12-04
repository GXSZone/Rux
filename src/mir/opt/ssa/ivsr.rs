//! Induction Variable Strength Reduction (IVSR) over SSA natural loops:
//! replaces `idx * stride` with preheader initialization and additive step updates.

use super::super::SsaOptReport;
use super::cfg::BlockId;
use super::dom::DomTree;
use super::licm_ssa::{ensure_loop_preheader, ssa_blocks_as_mir, summarize_loop};
use super::ssa_build::{SsaPhi, SsaProgram};
use crate::core::BinaryOp;
use crate::mir::MirInst;
use std::collections::HashMap;

struct BasicIv {
    iv_vreg: u16,
    init_vreg: u16,
    back_bb: BlockId,
    step_vreg: u16,
    is_sub: bool,
    step_bb: BlockId,
    step_pos: usize,
}

fn collect_known_consts(ssa: &SsaProgram, dom: &DomTree, bb: BlockId) -> HashMap<u16, i32> {
    let mut consts = HashMap::new();
    let mut chain = Vec::new();
    let mut cur = Some(bb);
    while let Some(b) = cur {
        chain.push(b);
        let parent = dom.idom(b);
        if parent == Some(b) {
            break;
        }
        cur = parent;
    }
    for &b in chain.iter().rev() {
        for &inst in &ssa.blocks[b].insts {
            if let MirInst::LoadImm { dst, imm } = inst {
                consts.insert(dst, imm);
            }
        }
    }
    consts
}

/// Runs IVSR across natural loops, reducing loop-body `idx * stride` multiplies into increments.
pub(super) fn run_ivsr(ssa: &mut SsaProgram, dom: &mut DomTree, report: &mut SsaOptReport) {
    let mut processed_headers = std::collections::HashSet::new();
    loop {
        let loops = dom.find_natural_loops(&ssa_blocks_as_mir(ssa));
        let Some(lp) = loops.into_iter().find(|l| !processed_headers.contains(&l.header)) else {
            break;
        };
        processed_headers.insert(lp.header);

        if lp.backedges.len() != 1 {
            continue;
        }
        let back_bb = lp.backedges[0];
        let Some((pre_id, created)) = ensure_loop_preheader(ssa, &lp) else {
            continue;
        };

        let summary = summarize_loop(ssa, &lp);
        let mut bivs = Vec::new();

        for phi in &ssa.blocks[lp.header].phis {
            if !ssa.is_i32_scalar(phi.dst) || phi.args.len() != 2 {
                continue;
            }
            let pre_arg = phi.args.iter().find(|&&(p, _)| p == pre_id).map(|&(_, v)| v);
            let back_arg = phi.args.iter().find(|&&(p, _)| p == back_bb).map(|&(_, v)| v);
            let (Some(init_v), Some(next_v)) = (pre_arg, back_arg) else {
                continue;
            };
            // Locate the update instruction defining `next_v` as `iv +/- step`.
            let mut found = None;
            for &bb in &lp.body_sorted {
                for (pos, &inst) in ssa.blocks[bb].insts.iter().enumerate() {
                    if let MirInst::BinOp { op, dst, lhs, rhs } = inst {
                        if dst != next_v {
                            continue;
                        }
                        if op == BinaryOp::Add {
                            if lhs == phi.dst && !summary.loop_defs.contains(&rhs) {
                                found = Some((rhs, false, bb, pos));
                            } else if rhs == phi.dst && !summary.loop_defs.contains(&lhs) {
                                found = Some((lhs, false, bb, pos));
                            }
                        } else if op == BinaryOp::Sub
                            && lhs == phi.dst
                            && !summary.loop_defs.contains(&rhs)
                        {
                            found = Some((rhs, true, bb, pos));
                        }
                    }
                }
            }
            if let Some((step_vreg, is_sub, step_bb, step_pos)) = found {
                bivs.push(BasicIv {
                    iv_vreg: phi.dst,
                    init_vreg: init_v,
                    back_bb,
                    step_vreg,
                    is_sub,
                    step_bb,
                    step_pos,
                });
            }
        }

        if bivs.is_empty() {
            continue;
        }
        let known_consts = collect_known_consts(ssa, dom, pre_id);
        let mut replacements: Vec<(u16, u16)> = Vec::new();

        for biv in &bivs {
            // Find `mul_dst = biv.iv_vreg * stride` inside `lp.body_sorted`.
            let mut candidates: Vec<(BlockId, usize, u16, u16)> = Vec::new();
            for &bb in &lp.body_sorted {
                for (pos, &inst) in ssa.blocks[bb].insts.iter().enumerate() {
                    if let MirInst::BinOp { op: BinaryOp::Mul, dst, lhs, rhs } = inst {
                        if lhs == biv.iv_vreg && !summary.loop_defs.contains(&rhs) {
                            candidates.push((bb, pos, dst, rhs));
                        } else if rhs == biv.iv_vreg && !summary.loop_defs.contains(&lhs) {
                            candidates.push((bb, pos, dst, lhs));
                        }
                    }
                }
            }

            for (mul_bb, mul_pos, mul_dst, stride_vreg) in candidates {
                // Skip trivial `stride == 1` or `stride == 0` (already handled by algebraic/SCCP).
                if matches!(known_consts.get(&stride_vreg).copied(), Some(0 | 1)) {
                    continue;
                }
                let Some(acc_init) = ssa.alloc_vreg(mul_dst, false) else {
                    continue;
                };
                let Some(step_stride) = ssa.alloc_vreg(mul_dst, false) else {
                    continue;
                };
                let Some(acc_iv) = ssa.alloc_vreg(mul_dst, false) else {
                    continue;
                };
                let Some(acc_next) = ssa.alloc_vreg(mul_dst, false) else {
                    continue;
                };

                // Preheader initialization: `acc_init = init * stride`, `step_stride = step * stride`.
                match (
                    known_consts.get(&biv.init_vreg).copied(),
                    known_consts.get(&stride_vreg).copied(),
                ) {
                    (Some(ci), Some(cs)) => ssa.blocks[pre_id].insts.push(MirInst::LoadImm {
                        dst: acc_init,
                        imm: ci.wrapping_mul(cs),
                    }),
                    _ => ssa.blocks[pre_id].insts.push(MirInst::BinOp {
                        op: BinaryOp::Mul,
                        dst: acc_init,
                        lhs: biv.init_vreg,
                        rhs: stride_vreg,
                    }),
                }
                match (
                    known_consts.get(&biv.step_vreg).copied(),
                    known_consts.get(&stride_vreg).copied(),
                ) {
                    (Some(st), Some(cs)) => ssa.blocks[pre_id].insts.push(MirInst::LoadImm {
                        dst: step_stride,
                        imm: st.wrapping_mul(cs),
                    }),
                    _ => ssa.blocks[pre_id].insts.push(MirInst::BinOp {
                        op: BinaryOp::Mul,
                        dst: step_stride,
                        lhs: biv.step_vreg,
                        rhs: stride_vreg,
                    }),
                }

                // Header Phi + step increment.
                ssa.blocks[lp.header].phis.push(SsaPhi {
                    dst: acc_iv,
                    orig_reg: acc_iv,
                    args: vec![(pre_id, acc_init), (biv.back_bb, acc_next)],
                });
                let upd_op = if biv.is_sub { BinaryOp::Sub } else { BinaryOp::Add };
                let insert_at = (biv.step_pos + 1).min(ssa.blocks[biv.step_bb].insts.len());
                ssa.blocks[biv.step_bb].insts.insert(
                    insert_at,
                    MirInst::BinOp {
                        op: upd_op,
                        dst: acc_next,
                        lhs: acc_iv,
                        rhs: step_stride,
                    },
                );

                // Replace the `Mul` at `(mul_bb, mul_pos)` (account for insertion shift if same block).
                let adj_pos = if mul_bb == biv.step_bb && mul_pos >= insert_at {
                    mul_pos + 1
                } else {
                    mul_pos
                };
                ssa.blocks[mul_bb].insts[adj_pos] = MirInst::MoveReg {
                    dst: mul_dst,
                    src: acc_iv,
                };
                replacements.push((mul_dst, acc_iv));
                report.ivsr_reduced += 1;
            }
        }

        for (old_v, new_v) in replacements {
            ssa.replace_all_uses(old_v, new_v);
        }
        if created {
            *dom = ssa.rebuild_cfg_and_dom();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::phi_elim::eliminate_phis;
    use super::super::ssa_build::build_ssa;
    use super::*;
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirModule, MirOptStats, MirVm};

    fn run_vm(insts: Vec<MirInst>, args: &[i32]) -> i32 {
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
    fn test_ivsr_reduces_loop_stride_mul_preserving_vm_semantics() {
        // sum = 0; for i in 0..n { sum += i * stride; }
        let raw = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // n
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // stride (e.g., 7)
            MirInst::LoadImm { dst: 2, imm: 0 },         // sum = 0
            MirInst::LoadImm { dst: 3, imm: 0 },         // i = 0
            MirInst::LoadImm { dst: 4, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 5, lhs: 3, rhs: 0 },
            MirInst::JumpIfZero { cond_reg: 5, target_label: 1 },
            MirInst::BinOp { op: BinaryOp::Mul, dst: 6, lhs: 3, rhs: 1 }, // idx * stride
            MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 2, rhs: 6 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 3, lhs: 3, rhs: 4 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 2 },
        ];
        let cfg = CfgGraph::build(&raw);
        let mut dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&raw, &cfg, &dom).unwrap();
        let mut report = SsaOptReport::default();
        run_ivsr(&mut ssa, &mut dom, &mut report);
        assert_eq!(report.ivsr_reduced, 1);

        let opt = eliminate_phis(ssa, true).unwrap();
        let hdr = opt.iter().position(|i| matches!(i, MirInst::Label(0))).unwrap();
        // No Mul inside the loop after Label(0); Mul moved to preheader before Label(0).
        assert!(
            !opt[hdr..].iter().any(|i| matches!(i, MirInst::BinOp { op: BinaryOp::Mul, .. })),
            "Loop Mul should be strength-reduced out of loop: {:?}",
            opt
        );
        for (n, stride) in [(0, 7), (1, 7), (10, 3), (25, 13)] {
            assert_eq!(run_vm(raw.clone(), &[n, stride]), run_vm(opt.clone(), &[n, stride]));
        }
    }
}
