//! # DP7b `service` -- Incremental Query Database, Memory Watermark Governance, and Real-Time LSP Server
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::syntax`, `crate::sema`,
//! `crate::mir`, `crate::isa`, and `crate::link`, remaining orthogonal to physical binary container emission.

pub mod cache;
pub mod db;
pub mod dep_info;
pub mod json;
pub mod lsp;
pub mod rlib;
pub mod rmeta;

pub use cache::{
    clean_target_dir, compute_module_key_hash, dir_byte_size, inspect_cache, write_repacked_cache,
    CacheEntryPayload, CacheStatusReport, CacheTocEntry, RuxCacheFile, RuxCacheHeader,
    DEFAULT_MAX_CACHE_BYTES, FLAG_HAS_AST, FLAG_HAS_AUX, FLAG_HAS_OBJ,
};
pub use db::{parse_memory_budget, DbMetrics, GovernanceReport, IncrementalDatabase};
pub use dep_info::{emit_dep_info, escape_dep_path, write_dep_info_file, ArtifactNameSpec};
pub use json::JsonVal;
pub use lsp::LspServer;
pub use rlib::{
    default_rlib_object_name, pack_rlib_archive, unpack_rlib_archive, RlibContents,
    RlibObjectMember,
};
pub use rmeta::{
    collect_exported_fn_symbols, compute_input_svh, decode_rmeta_artifact, edition_label,
    encode_rmeta_artifact, parse_edition_code, target_id_to_triple, triple_to_target_id,
    verify_extern_svh, RmetaBuildInput, EDITION_2015, EDITION_2018, EDITION_2021, EDITION_2024,
};
