//! # DP2 `syntax` — 64-bit SWAR Zero-Copy Rust Lexing and 16B POD SoA Parsing Domain
//!
//! Boundary invariant: depends solely on `crate::core`, mapping standard `.rs` source text
//! into `core::pod_ast::AstTable` with zero-overhead compile-time `println!` macro expansion.

mod items;
pub mod lexer;
mod macros;
pub mod parser;
mod sugar;

pub use lexer::{SwarLexer, Token, TokenKind};
pub use parser::{ParseError, PodParser};
