//! # DP2 `syntax` — 64-bit SWAR Zero-Copy Rust Lexing and 16B POD SoA Parsing Domain
//!
//! Boundary invariant: depends solely on `crate::core`, mapping standard `.rs` source text
//! into `core::pod_ast::AstTable` with zero-overhead compile-time `println!` macro expansion.

mod crate_cfg;
mod expr;
pub mod extern_crate;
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

pub use crate_cfg::{collect_external_mod_decls, ExternalModDecl};
pub use lexer::{SwarLexer, Token, TokenKind};
pub use parser::state::{ParseError, PodParser};

impl<'a> PodParser<'a> {
    pub fn parse_module(source: &'a str) -> Result<crate::core::pod_ast::AstTable, Vec<ParseError>> {
        Self::parse_module_with_extern_setup(source, None, |p| p.install_extern_parse_hooks())
    }

    /// Parses `source` while evaluating `#[cfg(...)]` and `cfg!(...)` against `cfg_env`.
    pub fn parse_module_with_cfg(
        source: &'a str,
        cfg_env: &crate::core::ext_meta::CfgEnv,
    ) -> Result<crate::core::pod_ast::AstTable, Vec<ParseError>> {
        Self::parse_module_with_extern_setup(source, Some(cfg_env), |p| {
            p.install_extern_parse_hooks()
        })
    }

    /// Parses `source` with optional pre-expanded `(tokens, lexemes)` and `cfg_env`.
    pub fn parse_module_with_cfg_tokens(
        source: &'a str,
        expanded: Option<(Vec<Token>, Vec<String>)>,
        cfg_env: &crate::core::ext_meta::CfgEnv,
    ) -> Result<crate::core::pod_ast::AstTable, Vec<ParseError>> {
        Self::parse_module_from_expanded_with_extern_setup(
            source,
            expanded,
            Some(cfg_env),
            |p| p.install_extern_parse_hooks(),
        )
    }
}
