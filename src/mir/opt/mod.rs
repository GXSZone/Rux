//! # DP4 mir::opt — Fixed-Point MIR Optimizer & Module CTFE/Inlining

mod a3_opt;
mod ctfe_inline;
mod flat;
mod float_fold;
mod local;
mod loop_opt;
mod magic_div;
mod passes;
#[cfg(test)]
mod a6_tests;
#[cfg(test)]
mod tests;

pub use crate::mir::MirOptStats;
pub(super) use ctfe_inline::optimize_mir_module;
pub use local::MirOptimizer;
