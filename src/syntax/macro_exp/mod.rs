//! Built-in macro expansion, legacy format/assert lowering, and hygienic `macro_rules!`
//! TokenTree expansion engine for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, and `parser` (never referencing `expr` or `stmt` upward).

#![cfg_attr(not(test), allow(dead_code))]

mod builtin_stmts;
pub mod fragments;
pub mod hygiene;
pub(in crate::syntax) mod legacy_builtin;
pub mod matcher;
pub mod transcriber;
pub mod tt;

#[cfg(test)]
mod tests;

use hygiene::HygieneTable;
use matcher::{parse_macro_rules_in_source, MacroDef, MacroRegistry};
use transcriber::{
    expand_invocation_recursive, expand_stream_recursive, render_hygienic_source,
    DEFAULT_MAX_RECURSION_DEPTH,
};
use tt::{MacroError, TokenStream};

/// Unified deep interface for compiling, registering, and hygienically expanding
/// `macro_rules!` macros over `TokenStream`s and source text.
#[derive(Debug, Clone)]
pub struct MacroExpander {
    registry: MacroRegistry,
    hygiene: HygieneTable,
    max_depth: usize,
}

impl Default for MacroExpander {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroExpander {
    /// Creates a new `MacroExpander` with the standard `128` recursion limit.
    pub fn new() -> Self {
        Self {
            registry: MacroRegistry::new(),
            hygiene: HygieneTable::new(),
            max_depth: DEFAULT_MAX_RECURSION_DEPTH,
        }
    }

    /// Creates a new `MacroExpander` with a custom maximum recursion depth.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            registry: MacroRegistry::new(),
            hygiene: HygieneTable::new(),
            max_depth,
        }
    }

    /// Parses and registers all `macro_rules!` definitions found in `source`.
    ///
    /// Returns the registered macro names in source order.
    pub fn register_macro_rules(&mut self, source: &str) -> Result<Vec<String>, MacroError> {
        let (defs, _) = parse_macro_rules_in_source(source)?;
        let mut names = Vec::with_capacity(defs.len());
        for def in defs {
            names.push(def.name().to_string());
            self.registry.register(def);
        }
        Ok(names)
    }

    /// Registers a pre-compiled `MacroDef`.
    pub fn register_def(&mut self, def: MacroDef) {
        self.registry.register(def);
    }

    /// Returns `true` if a macro named `name` is currently registered.
    pub fn is_registered(&self, name: &str) -> bool {
        self.registry.contains(name)
    }

    /// Returns `true` if `name` is registered and marked with `#[macro_export]`.
    pub fn is_exported(&self, name: &str) -> bool {
        self.registry
            .get(name)
            .is_some_and(MacroDef::is_exported)
    }

    /// Returns the number of registered macros.
    pub fn registered_count(&self) -> usize {
        self.registry.len()
    }

    /// Returns a read-only reference to the internal Sets-of-Scopes hygiene table.
    pub fn hygiene(&self) -> &HygieneTable {
        &self.hygiene
    }

    /// Expands a single macro invocation `name!(args)` into a hygienic `TokenStream`.
    pub fn expand_invocation(
        &mut self,
        name: &str,
        args: &TokenStream,
    ) -> Result<TokenStream, MacroError> {
        expand_invocation_recursive(&self.registry, &mut self.hygiene, name, args, self.max_depth)
    }

    /// Parses `args_source` and expands `name!(args_source)` into a hygienic `TokenStream`.
    pub fn expand_invocation_str(
        &mut self,
        name: &str,
        args_source: &str,
    ) -> Result<TokenStream, MacroError> {
        let args = TokenStream::from_source(args_source)?;
        self.expand_invocation(name, &args)
    }

    /// Recursively expands all registered macro invocations inside `stream`.
    pub fn expand_stream(&mut self, stream: &TokenStream) -> Result<TokenStream, MacroError> {
        expand_stream_recursive(&self.registry, &mut self.hygiene, stream, self.max_depth)
    }

    /// Parses any `macro_rules!` definitions inside `source`, strips those definitions,
    /// recursively expands all invocations, and renders hygienically isolated source text.
    pub fn expand_source_macros(&mut self, source: &str) -> Result<String, MacroError> {
        let (defs, remaining) = parse_macro_rules_in_source(source)?;
        for def in defs {
            self.registry.register(def);
        }
        let expanded =
            expand_stream_recursive(&self.registry, &mut self.hygiene, &remaining, self.max_depth)?;
        Ok(render_hygienic_source(&expanded, &self.hygiene))
    }

    /// Renders an expanded `TokenStream` into source text with hygienic local variable names.
    pub fn render_hygienic_source(&self, stream: &TokenStream) -> String {
        render_hygienic_source(stream, &self.hygiene)
    }
}
