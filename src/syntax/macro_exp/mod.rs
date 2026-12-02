//! Built-in macro expansion and legacy format/assert lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, and `parser` (never referencing `expr` or `stmt` upward).

mod builtin_stmts;
pub(in crate::syntax) mod legacy_builtin;
