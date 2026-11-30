//! # DP7b `service` -- Incremental Query Database, Memory Watermark Governance, and Real-Time LSP Server
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::syntax`, `crate::sema`,
//! `crate::mir`, `crate::isa`, and `crate::link`, remaining orthogonal to physical binary container emission.

pub mod db;
pub mod json;
pub mod lsp;

pub use db::{parse_memory_budget, DbMetrics, GovernanceReport, IncrementalDatabase};
pub use json::JsonVal;
pub use lsp::LspServer;
