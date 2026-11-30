//! # DP4 `mir` — Platform-Independent Three-Address MIR, AST Lowering, and Reference VM
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax`, `sema`, `isa`, and `emit`).

mod agg_help;
mod ctfe_inline;
mod ir;
mod lower;
pub mod opt;
pub mod regalloc;
mod vec_str;
pub mod vm;

pub use ir::*;
pub use lower::MirLowerer;
pub use vm::MirVm;
