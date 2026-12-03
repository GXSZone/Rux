//! Built-in macro expansion, legacy format/assert lowering, and hygienic `macro_rules!`
//! TokenTree expansion engine for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, and `parser` (never referencing `expr` or `stmt` upward).

#![cfg_attr(not(test), allow(dead_code))]

mod builtin_stmts;
pub(in crate::syntax) mod format_args;
pub mod fragments;
pub mod hygiene;
pub(in crate::syntax) mod legacy_builtin;
pub mod matcher;
pub mod proc_bridge;
mod proc_derive;
pub mod transcriber;
pub mod tt;

#[cfg(test)]
mod tests;

use crate::core::cold_meta::ProcMacroKind;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use hygiene::HygieneTable;
use matcher::{parse_macro_rules_in_source, try_parse_macro_rules_at, MacroDef, MacroRegistry};
use proc_bridge::{
    expand_proc_macros_in_stream, has_env_proc_macro_hint, ProcMacroCallback, ProcMacroEntry,
    ProcMacroRegistry,
};
use transcriber::{
    expand_invocation_recursive, expand_stream_recursive, render_hygienic_source,
    render_hygienic_tokens, DEFAULT_MAX_RECURSION_DEPTH,
};
use tt::{DelimKind, MacroError, TokenStream, TokenTree};

/// Unified deep interface for compiling, registering, and hygienically expanding
/// `macro_rules!` and `proc_macro` macros over `TokenStream`s and source text.
#[derive(Debug, Clone)]
pub struct MacroExpander {
    registry: MacroRegistry,
    proc_macros: ProcMacroRegistry,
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
            proc_macros: ProcMacroRegistry::new(),
            hygiene: HygieneTable::new(),
            max_depth: DEFAULT_MAX_RECURSION_DEPTH,
        }
    }

    /// Creates a new `MacroExpander` with a custom maximum recursion depth.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            registry: MacroRegistry::new(),
            proc_macros: ProcMacroRegistry::new(),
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

    /// Registers a procedural macro descriptor (external binary, callback, or inline entry).
    pub fn register_proc_macro(&mut self, entry: ProcMacroEntry) {
        self.proc_macros.register(entry);
    }

    /// Registers an in-tree procedural macro callback bridged through `RUXTS01`.
    pub fn register_proc_macro_handler(
        &mut self,
        kind: ProcMacroKind,
        name: impl Into<String>,
        helper_attrs: Vec<String>,
        handler: ProcMacroCallback,
    ) {
        self.proc_macros
            .register_handler(kind, name, helper_attrs, handler);
    }

    /// Returns `true` if a macro named `name` is currently registered.
    pub fn is_registered(&self, name: &str) -> bool {
        self.registry.contains(name)
            || self.proc_macros.get(ProcMacroKind::Function, name).is_some()
            || self.proc_macros.get(ProcMacroKind::Derive, name).is_some()
            || self.proc_macros.get(ProcMacroKind::Attribute, name).is_some()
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

    /// Recursively expands all registered `macro_rules!` and procedural macros inside `stream`.
    pub fn expand_stream(&mut self, stream: &TokenStream) -> Result<TokenStream, MacroError> {
        let (after_proc, _) = expand_proc_macros_in_stream(
            stream,
            &self.proc_macros,
            &mut self.hygiene,
            self.max_depth,
        )?;
        let expanded = expand_stream_recursive(
            &self.registry,
            &mut self.hygiene,
            &after_proc,
            self.max_depth,
        )?;
        let (final_stream, _) = expand_proc_macros_in_stream(
            &expanded,
            &self.proc_macros,
            &mut self.hygiene,
            self.max_depth,
        )?;
        Ok(final_stream)
    }

    /// Parses any `macro_rules!` definitions inside `source`, strips those definitions,
    /// recursively expands all invocations and procedural macros, and renders hygienically
    /// isolated source text.
    pub fn expand_source_macros(&mut self, source: &str) -> Result<String, MacroError> {
        let (defs, remaining) = parse_macro_rules_in_source(source)?;
        for def in defs {
            self.registry.register(def);
        }
        let expanded = self.expand_stream(&remaining)?;
        Ok(render_hygienic_source(&expanded, &self.hygiene))
    }

    /// Renders an expanded `TokenStream` into source text with hygienic local variable names.
    pub fn render_hygienic_source(&self, stream: &TokenStream) -> String {
        render_hygienic_source(stream, &self.hygiene)
    }
}

fn collect_exported_macros(
    stream: &TokenStream,
    exported: &mut MacroRegistry,
    has_any_def: &mut bool,
) -> Result<(), MacroError> {
    let mut i = 0usize;
    while i < stream.len() {
        if let Some((def, next_idx)) = try_parse_macro_rules_at(stream, i)? {
            *has_any_def = true;
            if def.is_exported() {
                exported.register(def);
            }
            i = next_idx;
            continue;
        }
        if let Some(TokenTree::Delimited {
            delim: DelimKind::Brace,
            stream: inner,
            ..
        }) = stream.get(i)
        {
            collect_exported_macros(inner, exported, has_any_def)?;
        }
        i += 1;
    }
    Ok(())
}

/// Fast-path-preserving, scope-aware macro and procedural macro preprocessor for `PodParser::parse_module`.
///
/// Returns `Ok(None)` with zero extra allocations when `source` contains no `macro_rules!`
/// definitions, active `#[derive(...)]` expansions, `#[proc_macro*]` markers, or active
/// `RUX_PROC_MACRO_*` environment plugins.
pub(in crate::syntax) fn expand_source_tokens_scoped(
    source: &str,
) -> Result<Option<(Vec<Token>, Vec<String>)>, MacroError> {
    if !source.contains("macro_rules")
        && !source.contains("derive")
        && !source.contains("proc_macro")
        && !has_env_proc_macro_hint(source)
    {
        return Ok(None);
    }
    let raw_tokens = SwarLexer::tokenize(source);
    let stream = TokenStream::from_tokens(&raw_tokens, source)?;

    let mut hygiene = HygieneTable::new();
    let proc_registry = ProcMacroRegistry::new();
    let (after_proc, proc_expanded) = expand_proc_macros_in_stream(
        &stream,
        &proc_registry,
        &mut hygiene,
        DEFAULT_MAX_RECURSION_DEPTH,
    )?;

    let mut exported = MacroRegistry::new();
    let mut has_any_def = false;
    collect_exported_macros(&after_proc, &mut exported, &mut has_any_def)?;
    if !has_any_def && !proc_expanded {
        return Ok(None);
    }

    let final_stream = if has_any_def {
        let after_macros = expand_stream_recursive(
            &exported,
            &mut hygiene,
            &after_proc,
            DEFAULT_MAX_RECURSION_DEPTH,
        )?;
        let (re_proc, _) = expand_proc_macros_in_stream(
            &after_macros,
            &proc_registry,
            &mut hygiene,
            DEFAULT_MAX_RECURSION_DEPTH,
        )?;
        re_proc
    } else {
        after_proc
    };

    let flat = render_hygienic_tokens(&final_stream, &hygiene);
    let mut tokens = Vec::with_capacity(flat.len() + 1);
    let mut lexemes = Vec::with_capacity(flat.len() + 1);
    for (tok, _, lex) in flat {
        tokens.push(tok);
        lexemes.push(lex);
    }
    let eof_span = raw_tokens.last().map(|t| t.span).unwrap_or_default();
    tokens.push(Token::new(TokenKind::Eof, eof_span));
    lexemes.push(String::new());
    Ok(Some((tokens, lexemes)))
}
