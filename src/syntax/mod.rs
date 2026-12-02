//! # DP2 `syntax` — 64-bit SWAR Zero-Copy Rust Lexing and 16B POD SoA Parsing Domain
//!
//! Boundary invariant: depends solely on `crate::core`, mapping standard `.rs` source text
//! into `core::pod_ast::AstTable` with zero-overhead compile-time `println!` macro expansion.

mod expr;
mod expr_iter;
mod generics;
mod items;
mod iter;
pub mod lexer;
mod macros;
pub mod parser;
mod state;
mod stmt;
mod sugar;
mod types;
#[cfg(test)]
mod tests_r3;
#[cfg(test)]
mod tests_r10;

pub use lexer::{SwarLexer, Token, TokenKind};
pub use state::{ParseError, PodParser};
