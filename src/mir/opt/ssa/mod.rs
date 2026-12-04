//! Wave D1 SSA middle-end optimization pipeline and public CFG/dominator interface.
//!
//! Wires `cfg`, `dom`, `ssa_build`, `sccp`, `gvn`, `licm_ssa`, `ivsr`, `loop_vec`,
//! and `phi_elim` into [`optimize_ssa`].

mod cfg;
mod dom;
mod gvn;
mod ivsr;
mod licm_ssa;
mod loop_vec;
mod phi_elim;
mod sccp;
mod ssa_build;

use super::{OptCostBudget, SsaOptReport, SsaPassConfig};
use crate::mir::MirInst;

pub use cfg::{BlockId, MirBasicBlock, MirTerminator};

/// Control-flow graph, reverse postorder traversal, and immediate-dominator tree
/// built over a flat slice of [`MirInst`].
#[derive(Debug, Clone)]
pub struct MirCfg {
    cfg: cfg::CfgGraph,
    dom: dom::DomTree,
}

impl MirCfg {
    /// Partitions `insts` into basic blocks, links CFG edges, and computes RPO + idoms.
    pub fn build(insts: &[MirInst]) -> Self {
        let cfg = cfg::CfgGraph::build(insts);
        let dom = dom::DomTree::build(&cfg.blocks);
        Self { cfg, dom }
    }

    pub fn block_count(&self) -> usize { self.cfg.blocks.len() }
    pub fn block(&self, id: BlockId) -> Option<&MirBasicBlock> { self.cfg.blocks.get(id) }
    pub fn rpo_order(&self) -> &[BlockId] { self.dom.rpo_slice() }
    pub fn is_reachable(&self, id: BlockId) -> bool { self.dom.is_reachable(id) }
    pub fn idom(&self, id: BlockId) -> Option<BlockId> { self.dom.idom(id) }

    /// Returns `true` when block `dom` dominates block `node` (reflexive on reachable blocks).
    pub fn dominates(&self, dom: BlockId, node: BlockId) -> bool {
        self.dom.dominates(dom, node)
    }

    /// Computes dominance frontiers `DF[bb]` for every block in the CFG.
    pub fn compute_dominance_frontiers(&self) -> Vec<Vec<BlockId>> {
        self.dom.compute_dominance_frontiers(&self.cfg.blocks)
    }
}

/// Runs Wave D1 SSA optimization passes (SCCP, GVN, LICM, IVSR, and controlled vectorization)
/// over `mir` under `config` and `budget`, allocating vector scratch via `agg_slots`.
pub fn optimize_ssa(
    mir: &[MirInst],
    agg_slots: &mut usize,
    config: &SsaPassConfig,
    budget: &OptCostBudget,
) -> (Vec<MirInst>, SsaOptReport) {
    if mir.len() <= 1 || cfg::has_opaque_vreg_pools(mir) {
        return (mir.to_vec(), SsaOptReport::default());
    }

    let cfg = cfg::CfgGraph::build(mir);
    let mut dom = dom::DomTree::build(&cfg.blocks);
    let Some(mut ssa) = ssa_build::build_ssa(mir, &cfg, &dom) else {
        return (mir.to_vec(), SsaOptReport::default());
    };

    let mut report = SsaOptReport {
        phi_inserted: ssa.phi_inserted,
        ..Default::default()
    };

    if config.enable_sccp {
        let cfg_changed = sccp::run_sccp(&mut ssa, &mut report);
        if cfg_changed {
            dom = ssa.rebuild_cfg_and_dom();
        }
    }

    if config.enable_gvn {
        gvn::run_gvn(&mut ssa, &dom, &mut report);
    }

    if config.enable_licm {
        licm_ssa::run_licm(&mut ssa, &mut dom, budget, &mut report);
    }

    if config.enable_ivsr {
        ivsr::run_ivsr(&mut ssa, &mut dom, &mut report);
    }

    let prev_agg_slots = *agg_slots;
    if config.enable_vectorize {
        loop_vec::run_loop_vec(&mut ssa, &mut dom, agg_slots, budget, &mut report);
    }

    let Some(out) = phi_elim::eliminate_phis(ssa, config.enable_coalesce_hints) else {
        *agg_slots = prev_agg_slots;
        return (mir.to_vec(), SsaOptReport::default());
    };

    // Enforce strict size-growth budget when no vectorization occurred and `max_fn_growth_insts == 0`.
    if report.vectorized_loops == 0
        && budget.max_fn_growth_insts == 0
        && out.len() > mir.len()
    {
        *agg_slots = prev_agg_slots;
        return (mir.to_vec(), SsaOptReport::default());
    }

    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BinaryOp, SymbolId};
    use crate::mir::{MirFunction, MirModule, MirOptStats, MirSimdKind, MirVecOp, MirVm};
    use std::collections::HashMap;

    fn eval_mir(insts: Vec<MirInst>, args: &[i32]) -> i32 {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 16,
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
        for bb in 0..4 {
            assert!(cfg.dominates(0, bb));
        }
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

    #[test]
    fn test_optimize_ssa_full_pipeline_equivalence_and_telemetry() {
        // Combines constant branch pruning (SCCP), redundant op (GVN), invariant load (LICM),
        // and loop stride multiply (IVSR).
        let raw = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // n
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // stride
            MirInst::LoadImm { dst: 2, imm: 4 },
            MirInst::LoadImm { dst: 3, imm: 4 },
            MirInst::BinOp { op: BinaryOp::Eq, dst: 4, lhs: 2, rhs: 3 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 99 }, // dead branch
            MirInst::LoadImm { dst: 5, imm: 0 },                    // sum = 0
            MirInst::LoadImm { dst: 6, imm: 0 },                    // i = 0
            MirInst::LoadImm { dst: 7, imm: 1 },
            MirInst::Label(0),
            MirInst::StackLoad { dst: 8, base_slot: 0, index_reg: 0, has_index: false }, // invariant
            MirInst::BinOp { op: BinaryOp::Lt, dst: 9, lhs: 6, rhs: 0 },
            MirInst::JumpIfZero { cond_reg: 9, target_label: 1 },
            MirInst::BinOp { op: BinaryOp::Mul, dst: 10, lhs: 6, rhs: 1 }, // i * stride
            MirInst::BinOp { op: BinaryOp::Add, dst: 11, lhs: 10, rhs: 8 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 12, lhs: 1, rhs: 6 }, // redundant? used once
            MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 6, rhs: 1 }, // commutative duplicate
            MirInst::BinOp { op: BinaryOp::Add, dst: 14, lhs: 11, rhs: 12 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 15, lhs: 14, rhs: 13 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 5, lhs: 5, rhs: 15 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 6, lhs: 6, rhs: 7 },
            MirInst::Jump(0),
            MirInst::Label(99),
            MirInst::LoadImm { dst: 5, imm: -777 },
            MirInst::Label(1),
            MirInst::Ret { src: 5 },
        ];

        let mut agg_slots = 4usize;
        let (opt, report) = optimize_ssa(
            &raw,
            &mut agg_slots,
            &SsaPassConfig::o2_default(),
            &OptCostBudget::release_default(),
        );
        assert!(report.phi_inserted >= 2);
        assert!(report.sccp_folded >= 1);
        assert!(report.gvn_eliminated >= 1);
        assert!(report.licm_hoisted >= 1);
        assert!(report.ivsr_reduced >= 1);
        assert!(!opt.iter().any(|i| matches!(i, MirInst::LoadImm { imm: -777, .. })));

        for (n, stride) in [(0, 5), (1, 5), (6, 3), (12, 7)] {
            assert_eq!(eval_mir(raw.clone(), &[n, stride]), eval_mir(opt.clone(), &[n, stride]));
        }
    }

    #[test]
    fn test_optimize_ssa_controlled_simd_budget_and_call_safety() {
        // 1) Controlled SimdOp emission when trip_count >= vectorize_min_trip.
        let vec_loop = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::LoadImm { dst: 1, imm: 0 },
            MirInst::LoadImm { dst: 2, imm: 12 },
            MirInst::LoadImm { dst: 3, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 4, lhs: 1, rhs: 2 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 1 },
            MirInst::VecOp(MirVecOp::Get { dst: 5, base_slot: 0, index_reg: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 5 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 1, rhs: 3 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ];
        let mut agg = 4usize;
        let (opt_vec, rep_vec) = optimize_ssa(
            &vec_loop,
            &mut agg,
            &SsaPassConfig::o2_default(),
            &OptCostBudget::release_default(),
        );
        assert_eq!(rep_vec.vectorized_loops, 1);
        assert!(agg > 4);
        assert!(opt_vec.iter().any(|i| matches!(i, MirInst::SimdOp(s) if s.kind == MirSimdKind::Add4I32)));

        // 2) Functions with pooled Call args are returned unchanged to protect `call_args_pool`.
        let call_fn = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::Call { dst: 1, callee_idx: 0, arg_start: 0, arg_count: 1, ret_flags: 0 },
            MirInst::Ret { src: 1 },
        ];
        let mut agg_c = 0usize;
        let (out_c, rep_c) = optimize_ssa(
            &call_fn,
            &mut agg_c,
            &SsaPassConfig::o2_default(),
            &OptCostBudget::release_default(),
        );
        assert_eq!(out_c, call_fn);
        assert_eq!(rep_c, SsaOptReport::default());
    }
}
