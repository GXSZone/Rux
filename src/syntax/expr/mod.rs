//! Expression parsing, postfix dispatch, and fused iterator pipelines for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `generics`, `macro_exp`, `sugar`, `state`, `parser`, and `types`
//! (never referencing `stmt` or `items`).

mod asm_parse;
mod composite;
mod d5_int_sugar;
mod d5_std_sugar;
mod iter_chain;
mod iter_ext;
pub(in crate::syntax) mod pattern_ext;
mod postfix;
mod primary;
mod subscript;
mod unsafe_ops;
