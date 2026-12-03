//! # DP4 mir::opt — Fixed-Point MIR Optimizer & Module CTFE/Inlining

mod a3_opt;
mod ctfe_inline;
mod float_fold;
mod local;
mod passes;

pub use crate::mir::MirOptStats;
pub(super) use ctfe_inline::optimize_mir_module;
pub use local::MirOptimizer;
