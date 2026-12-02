//! # DP7b `service` -- Incremental Query Database, Memory Watermark Governance, and Real-Time LSP Server
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::syntax`, `crate::sema`,
//! `crate::mir`, `crate::isa`, and `crate::link`, remaining orthogonal to physical binary container emission.

pub mod cache;
pub mod db;
pub mod json;
pub mod lsp;

pub use cache::{
    clean_target_dir, compute_module_key_hash, dir_byte_size, inspect_cache, write_repacked_cache,
    CacheEntryPayload, CacheStatusReport, CacheTocEntry, RuxCacheFile, RuxCacheHeader,
    DEFAULT_MAX_CACHE_BYTES, FLAG_HAS_AST, FLAG_HAS_AUX, FLAG_HAS_OBJ,
};
pub use db::{parse_memory_budget, DbMetrics, GovernanceReport, IncrementalDatabase};
pub use json::JsonVal;
pub use lsp::LspServer;
