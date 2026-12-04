//! # DP2 `syntax` — 64-bit SWAR Zero-Copy Rust Lexing and 16B POD SoA Parsing Domain
//!
//! Boundary invariant: depends solely on `crate::core`, mapping standard `.rs` source text
//! into `core::pod_ast::AstTable` with zero-overhead compile-time `println!` macro expansion.

mod crate_cfg;
mod expr;
pub mod extern_crate;
mod extern_item;
mod items;
mod items_trait;
pub mod lexer;
pub mod macro_exp;
pub mod parser;
mod std_inject;
mod stmt;
#[cfg(test)]
mod tests;
pub(in crate::syntax) mod ty;

pub(in crate::syntax) use parser::state;
pub(in crate::syntax) use parser::sugar;
pub(in crate::syntax) use ty as types;
pub(in crate::syntax) use ty::generics;

pub use lexer::{SwarLexer, Token, TokenKind};
pub use parser::state::{ParseError, PodParser};
