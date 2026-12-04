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
