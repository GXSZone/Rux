//! Built-in macro expansion, legacy format/assert lowering, and hygienic `macro_rules!`
//! TokenTree expansion engine for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, and `parser` (never referencing `expr` or `stmt` upward).

#![cfg_attr(not(test), allow(dead_code))]

pub mod builtin;
pub(in crate::syntax) mod format_args;
pub(in crate::syntax) mod format_specs;
pub mod fragments;
pub mod hygiene;
pub mod matcher;
pub mod proc_bridge;
mod proc_derive;
pub mod proc_dylib;
mod std_derive;
pub mod transcriber;
pub mod tt;

#[cfg(test)]
mod tests;

use crate::core::cold_meta::ProcMacroKind;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
pub use builtin::env as builtin_env;
pub use builtin::env::{expand_builtin_env_in_stream, MacroEnvContext, MacroEnvLog};
use builtin::env::has_builtin_env_macro_hint;
pub(in crate::syntax) use builtin::legacy as legacy_builtin;
use hygiene::HygieneTable;
use matcher::{parse_macro_rules_in_source, try_parse_macro_rules_at, MacroDef, MacroRegistry};
use proc_bridge::{
    expand_proc_macros_in_stream, has_env_proc_macro_hint, ProcMacroCallback, ProcMacroEntry,
    ProcMacroRegistry,
};
pub use proc_dylib::{invoke_proc_macro_plugin, is_dylib_path, OsDylib};
use std::cell::RefCell;
use std::path::Path;
use transcriber::{
    expand_invocation_recursive, expand_stream_recursive, render_hygienic_source,
    render_hygienic_tokens, DEFAULT_MAX_RECURSION_DEPTH,
};
use tt::{DelimKind, MacroError, TokenStream, TokenTree};

thread_local! {
    static LAST_SCOPED_ENV_LOG: RefCell<MacroEnvLog> = RefCell::new(MacroEnvLog::default());
}

/// Takes the dependency log recorded during the most recent `expand_source_tokens_scoped` call
/// on the current thread (useful for Cargo `.d` dep-info emission).
pub fn take_last_macro_env_log() -> MacroEnvLog {
    LAST_SCOPED_ENV_LOG.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

/// Unified deep interface for compiling, registering, and hygienically expanding
/// `macro_rules!` and `proc_macro` macros over `TokenStream`s and source text.
#[derive(Debug, Clone)]
pub struct MacroExpander {
    registry: MacroRegistry,
    proc_macros: ProcMacroRegistry,
    hygiene: HygieneTable,
    env_ctx: MacroEnvContext,
    env_log: MacroEnvLog,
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
            env_ctx: MacroEnvContext::new(),
            env_log: MacroEnvLog::default(),
            max_depth: DEFAULT_MAX_RECURSION_DEPTH,
        }
    }

    /// Creates a new `MacroExpander` with a custom maximum recursion depth.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            registry: MacroRegistry::new(),
            proc_macros: ProcMacroRegistry::new(),
            hygiene: HygieneTable::new(),
            env_ctx: MacroEnvContext::new(),
            env_log: MacroEnvLog::default(),
            max_depth,
        }
    }

    /// Configures the active source file path for relative `include*!` resolution and dep logging.
    pub fn with_source_path(mut self, path: impl AsRef<Path>) -> Self {
        self.env_ctx.set_source_path(path, &mut self.env_log);
        self
    }

    /// Updates the active source file path for relative `include*!` resolution.
    pub fn set_source_path(&mut self, path: impl AsRef<Path>) {
        self.env_ctx.set_source_path(path, &mut self.env_log);
    }

    /// Configures the base directory for relative `include*!` path resolution.
    pub fn with_base_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.env_ctx.set_base_dir(dir);
        self
    }

    /// Updates the base directory for relative `include*!` path resolution.
    pub fn set_base_dir(&mut self, dir: impl AsRef<Path>) {
        self.env_ctx.set_base_dir(dir);
    }

    /// Sets a compile-time environment variable override for `env!` / `option_env!`.
    pub fn set_env_var(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.env_ctx.set_env_var(key, value);
    }

    /// Marks an environment variable key as undefined in this expander's context.
    pub fn unset_env_var(&mut self, key: impl Into<String>) {
        self.env_ctx.unset_env_var(key);
    }

    /// Returns the accumulated `MacroEnvLog` of accessed files and queried environment keys.
    pub fn env_log(&self) -> &MacroEnvLog {
        &self.env_log
    }

    /// Takes ownership of the accumulated `MacroEnvLog`, resetting it to empty.
    pub fn take_env_log(&mut self) -> MacroEnvLog {
        std::mem::take(&mut self.env_log)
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

    /// Recursively expands all registered `macro_rules!`, built-in env/include macros,
    /// and procedural macros inside `stream`.
    pub fn expand_stream(&mut self, stream: &TokenStream) -> Result<TokenStream, MacroError> {
        let mut current = stream.clone();
        let rounds = self.max_depth.max(1);
        for _ in 0..rounds {
            let (after_proc, proc_changed) = expand_proc_macros_in_stream(
                &current,
                &self.proc_macros,
                &mut self.hygiene,
                self.max_depth,
            )?;
            let (after_env, env_changed) = expand_builtin_env_in_stream(
                &after_proc,
                &mut self.env_ctx,
                &mut self.env_log,
                self.max_depth,
            )?;
            let after_macros = expand_stream_recursive(
                &self.registry,
                &mut self.hygiene,
                &after_env,
                self.max_depth,
            )?;
            let macro_changed = after_macros != after_env;
            current = after_macros;
            if !proc_changed && !env_changed && !macro_changed {
                return Ok(current);
            }
        }
        Err(MacroError::new(
            format!("Macro expansion did not converge within {} rounds", self.max_depth),
            current.span(),
        ))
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
        LAST_SCOPED_ENV_LOG.with(|cell| cell.borrow_mut().merge_from(&self.env_log));
        Ok(render_hygienic_source(&expanded, &self.hygiene))
    }

    /// Renders an expanded `TokenStream` into source text with hygienic local variable names.
    pub fn render_hygienic_source(&self, stream: &TokenStream) -> String {
        render_hygienic_source(stream, &self.hygiene)
    }

    fn expand_scoped_source_inner(
        &mut self,
        source: &str,
    ) -> Result<Option<(Vec<Token>, Vec<String>)>, MacroError> {
        let raw_tokens = SwarLexer::tokenize(source);
        let stream = TokenStream::from_tokens(&raw_tokens, source)?;

        let (after_proc, proc_expanded) = expand_proc_macros_in_stream(
            &stream,
            &self.proc_macros,
            &mut self.hygiene,
            DEFAULT_MAX_RECURSION_DEPTH,
        )?;
        let (after_env, env_expanded) = expand_builtin_env_in_stream(
            &after_proc,
            &mut self.env_ctx,
            &mut self.env_log,
            DEFAULT_MAX_RECURSION_DEPTH,
        )?;

        let mut exported = MacroRegistry::new();
        let mut has_any_def = false;
        collect_exported_macros(&after_env, &mut exported, &mut has_any_def)?;
        if !has_any_def && !proc_expanded && !env_expanded {
            return Ok(None);
        }

        let final_stream = if has_any_def || env_expanded {
            let mut cur = after_env;
            for _ in 0..DEFAULT_MAX_RECURSION_DEPTH {
                let after_macros = if has_any_def {
                    expand_stream_recursive(
                        &exported,
                        &mut self.hygiene,
                        &cur,
                        DEFAULT_MAX_RECURSION_DEPTH,
                    )?
                } else {
                    cur.clone()
                };
                let (re_env, env_ch) = expand_builtin_env_in_stream(
                    &after_macros,
                    &mut self.env_ctx,
                    &mut self.env_log,
                    DEFAULT_MAX_RECURSION_DEPTH,
                )?;
                let (re_proc, proc_ch) = expand_proc_macros_in_stream(
                    &re_env,
                    &self.proc_macros,
                    &mut self.hygiene,
                    DEFAULT_MAX_RECURSION_DEPTH,
                )?;
                let changed = after_macros != cur || env_ch || proc_ch;
                cur = re_proc;
                if !changed {
                    break;
                }
            }
            cur
        } else {
            after_env
        };

        let flat = render_hygienic_tokens(&final_stream, &self.hygiene);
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
    fn expand_scoped_source_with_env_impl(
        source: &str,
        base_dir: Option<&Path>,
        extra_proc_macros: &[ProcMacroEntry],
    ) -> Result<Option<(Vec<Token>, Vec<String>, MacroEnvLog)>, MacroError> {
        if extra_proc_macros.is_empty()
            && !source.contains("macro_rules")
            && !source.contains("derive")
            && !source.contains("proc_macro")
            && !has_env_proc_macro_hint(source)
            && !has_builtin_env_macro_hint(source)
        {
            return Ok(None);
        }
        let mut expander = MacroExpander::new();
        if let Some(dir) = base_dir {
            expander.set_base_dir(dir);
        }
        for pm in extra_proc_macros {
            expander.register_proc_macro(pm.clone());
        }
        Ok(expander
            .expand_scoped_source_inner(source)?
            .map(|(tokens, lexemes)| (tokens, lexemes, expander.env_log)))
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
/// definitions, active `#[derive(...)]` expansions, `#[proc_macro*]` markers, built-in
/// env/include macros, or active `RUX_PROC_MACRO_*` environment plugins.
pub(in crate::syntax) fn expand_source_tokens_scoped(
    source: &str,
) -> Result<Option<(Vec<Token>, Vec<String>)>, MacroError> {
    match expand_source_tokens_scoped_with_env(source, None)? {
        Some((tokens, lexemes, log)) => {
            LAST_SCOPED_ENV_LOG.with(|cell| *cell.borrow_mut() = log);
            Ok(Some((tokens, lexemes)))
        }
        None => {
            LAST_SCOPED_ENV_LOG.with(|cell| cell.borrow_mut().clear());
            Ok(None)
        }
    }
}

/// Scope-aware macro preprocessor returning tokens, lexemes, and the [`MacroEnvLog`] of
/// accessed files and queried environment variables for `.d` dependency tracking.
pub fn expand_source_tokens_scoped_with_env(
    source: &str,
    base_dir: Option<&Path>,
) -> Result<Option<(Vec<Token>, Vec<String>, MacroEnvLog)>, MacroError> {
    MacroExpander::expand_scoped_source_with_env_impl(source, base_dir, &[])
}

/// Scope-aware macro preprocessor with externally discovered `proc-macro` dylib entries.
pub fn expand_source_tokens_scoped_with_proc_macros(
    source: &str,
    base_dir: Option<&Path>,
    proc_macros: &[ProcMacroEntry],
) -> Result<Option<(Vec<Token>, Vec<String>, MacroEnvLog)>, MacroError> {
    MacroExpander::expand_scoped_source_with_env_impl(source, base_dir, proc_macros)
}

#[cfg(test)]
mod dylib_bridge_tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn test_macro_expander_native_dylib_bridge_roundtrip() {
        let temp_dir =
            std::env::temp_dir().join(format!("rux_expander_dylib_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");
        let ext = if cfg!(windows) { "dll" } else if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let rs_path = temp_dir.join("echo_dylib.rs");
        let dll_path = temp_dir.join(format!("echo_dylib.{}", ext));
        let src = r#"
#[no_mangle]
pub unsafe extern "C" fn __rux_proc_macro_dispatch(
    req_ptr: *const u8, req_len: usize, out_ptr: *mut u8, out_cap: usize, out_len: *mut usize,
) -> i32 {
    let req = std::slice::from_raw_parts(req_ptr, req_len);
    *out_len = req.len();
    if out_cap < req.len() { return 1; }
    std::ptr::copy_nonoverlapping(req.as_ptr(), out_ptr, req.len());
    0
}
"#;
        std::fs::write(&rs_path, src).expect("write echo_dylib.rs");
        let rustc = option_env!("RUSTC").unwrap_or("rustc");
        let st = Command::new(rustc)
            .args(["--edition", "2021", "--crate-type", "cdylib"])
            .arg(&rs_path)
            .arg("-o")
            .arg(&dll_path)
            .status()
            .expect("invoke rustc");
        assert!(st.success());

        let mut expander = MacroExpander::new();
        expander.register_proc_macro(ProcMacroEntry {
            kind: ProcMacroKind::Function,
            macro_name: "echo_dll".to_string(),
            fn_name: "echo_dll".to_string(),
            helper_attrs: Vec::new(),
            plugin_exe: Some(dll_path.clone()),
            handler: None,
            fn_body: None,
        });
        let expanded = expander
            .expand_source_macros("fn f() -> i32 { echo_dll!(10 + 20) }")
            .expect("MacroExpander dylib roundtrip");
        assert!(expanded.contains("10 + 20"));
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
