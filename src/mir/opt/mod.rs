//! # DP4 mir::opt — Fixed-Point MIR Optimizer & Module CTFE/Inlining

mod a3_opt;
mod bce;
mod ctfe_eval;
mod ctfe_inline;
mod flat;
mod float_fold;
mod jump_thread;
mod local;
mod loop_opt;
mod magic_div;
mod passes;
mod slot_promo;
pub mod ssa;
#[cfg(test)]
#[path = "../tests/opt/mod.rs"]
mod tests;

pub use crate::mir::MirOptStats;
pub(super) use ctfe_inline::optimize_mir_module;
pub use local::MirOptimizer;

/// Code-size and instruction-growth guardrails enforced by Wave D1 SSA & loop passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptCostBudget {
    pub max_unroll_factor: usize,
    pub max_fn_growth_insts: usize,
    pub max_inline_callee_insts: usize,
    pub vectorize_min_trip: usize,
}

impl OptCostBudget {
    pub const fn release_default() -> Self {
        Self {
            max_unroll_factor: 4,
            max_fn_growth_insts: 64,
            max_inline_callee_insts: 28,
            vectorize_min_trip: 8,
        }
    }

    pub const fn size_strict() -> Self {
        Self {
            max_unroll_factor: 1,
            max_fn_growth_insts: 0,
            max_inline_callee_insts: 16,
            vectorize_min_trip: 16,
        }
    }
}

impl Default for OptCostBudget {
    fn default() -> Self {
        Self::release_default()
    }
}

/// Pass switches controlling `ssa::optimize_ssa` pipeline stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaPassConfig {
    pub enable_sccp: bool,
    pub enable_gvn: bool,
    pub enable_licm: bool,
    pub enable_ivsr: bool,
    pub enable_vectorize: bool,
    pub enable_coalesce_hints: bool,
}

impl SsaPassConfig {
    pub const fn o2_default() -> Self {
        Self {
            enable_sccp: true,
            enable_gvn: true,
            enable_licm: true,
            enable_ivsr: true,
            enable_vectorize: true,
            enable_coalesce_hints: true,
        }
    }
}

impl Default for SsaPassConfig {
    fn default() -> Self {
        Self::o2_default()
    }
}

/// Telemetry counters reported by `ssa::optimize_ssa`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SsaOptReport {
    pub phi_inserted: usize,
    pub sccp_folded: usize,
    pub gvn_eliminated: usize,
    pub licm_hoisted: usize,
    pub ivsr_reduced: usize,
    pub vectorized_loops: usize,
}

/// Runs the Wave D1 SSA middle-end under [`OptCostBudget::release_default`].
/// Returns `Some(optimized)` only when at least one SSA transform improved `mir`.
pub(super) fn run_ssa_stage(
    mir: &[crate::mir::MirInst],
    agg_slots: Option<&mut usize>,
) -> Option<Vec<crate::mir::MirInst>> {
    let budget = OptCostBudget::release_default();
    let mut cfg = SsaPassConfig::o2_default();
    let mut dummy_slots = 0usize;
    let slots = match agg_slots {
        Some(s) => s,
        None => {
            cfg.enable_vectorize = false;
            &mut dummy_slots
        }
    };
    let prev_slots = *slots;
    let (opt, report) = ssa::optimize_ssa(mir, slots, &cfg, &budget);
    let improved = report.sccp_folded > 0
        || report.gvn_eliminated > 0
        || report.licm_hoisted > 0
        || report.ivsr_reduced > 0
        || report.vectorized_loops > 0;
    if improved && opt != mir {
        Some(opt)
    } else {
        *slots = prev_slots;
        None
    }
}
