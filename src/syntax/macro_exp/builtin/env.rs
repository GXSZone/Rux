//! Compile-time built-in macro expansion for `env!`, `option_env!`, `concat!`,
//! `include!`, `include_str!`, and `include_bytes!` with dependency logging.
//!
//! Relative paths resolve against the active source file's directory (nesting across
//! recursive `include!` chains). Accessed file paths and queried environment keys are
//! recorded in [`MacroEnvLog`] for Cargo `.d` dep-info generation.

use crate::syntax::macro_exp::hygiene::SyntaxContextId;
use crate::syntax::macro_exp::tt::{is_ident_leaf, DelimKind, MacroError, TokenStream, TokenTree};
use crate::core::{Span, TypeId};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Dependency log capturing accessed files and queried env keys during macro expansion.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MacroEnvLog {
    pub accessed_files: Vec<PathBuf>,
    pub queried_env_vars: Vec<String>,
}

impl MacroEnvLog {
    /// Records an accessed file path, preserving insertion order without duplicates.
    pub fn record_file(&mut self, path: &Path) {
        if !self.accessed_files.iter().any(|p| p == path) {
            self.accessed_files.push(path.to_path_buf());
        }
    }

    /// Records a queried compile-time environment variable key without duplicates.
    pub fn record_env(&mut self, key: &str) {
        if !self.queried_env_vars.iter().any(|k| k == key) {
            self.queried_env_vars.push(key.to_string());
        }
    }

    /// Appends all unique entries from `other` into `self`.
    pub fn merge_from(&mut self, other: &MacroEnvLog) {
        for path in &other.accessed_files {
            self.record_file(path);
        }
        for key in &other.queried_env_vars {
            self.record_env(key);
        }
    }

    /// Clears all recorded files and environment keys.
    pub fn clear(&mut self) {
        self.accessed_files.clear();
        self.queried_env_vars.clear();
    }

    /// Returns `true` when no files or environment variables were recorded.
    pub fn is_empty(&self) -> bool {
        self.accessed_files.is_empty() && self.queried_env_vars.is_empty()
    }
}

/// Active directory stack and environment overrides for built-in compile-time macros.
#[derive(Debug, Default, Clone)]
pub struct MacroEnvContext {
    base_dir: Option<PathBuf>,
    env_overrides: HashMap<String, Option<String>>,
    include_stack: Vec<PathBuf>,
}

impl MacroEnvContext {
    /// Creates an empty context backed by process environment and current working directory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures the base directory used to resolve relative `include*!` paths.
    pub fn set_base_dir(&mut self, dir: impl AsRef<Path>) {
        self.base_dir = Some(dir.as_ref().to_path_buf());
    }

    /// Configures the active source file path, deriving `base_dir` from its parent directory.
    pub fn set_source_path(&mut self, file: impl AsRef<Path>, log: &mut MacroEnvLog) {
        let p = file.as_ref();
        log.record_file(p);
        let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        self.base_dir = Some(dir.to_path_buf());
    }

    /// Sets an in-memory environment variable override (isolated from process env).
    pub fn set_env_var(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.env_overrides.insert(key.into(), Some(value.into()));
    }

    /// Marks an environment variable key as explicitly undefined in this context.
    pub fn unset_env_var(&mut self, key: impl Into<String>) {
        self.env_overrides.insert(key.into(), None);
    }

    fn active_dir(&self) -> PathBuf {
        if let Some(top) = self.include_stack.last() {
            if let Some(parent) = top.parent().filter(|d| !d.as_os_str().is_empty()) {
                return parent.to_path_buf();
            }
        }
        self.base_dir.clone().unwrap_or_else(|| PathBuf::from("."))
    }

    fn lookup_env(&self, key: &str, log: &mut MacroEnvLog) -> Option<String> {
        log.record_env(key);
        if let Some(entry) = self.env_overrides.get(key) {
            return entry.clone();
        }
        std::env::var(key).ok()
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let candidate = Path::new(raw);
        if candidate.is_absolute() {
            return candidate.to_path_buf();
        }
        let direct = self.active_dir().join(candidate);
        if direct.exists() {
            return direct;
        }
        let tail = raw.trim_start_matches(|c| c == '.' || c == '/' || c == '\\');
        if tail != raw && !tail.is_empty() {
            let mut cur = self.active_dir();
            for _ in 0..4 {
                let probe = cur.join(tail);
                if probe.exists() {
                    return probe;
                }
                if let Some(p) = cur.parent() {
                    cur = p.to_path_buf();
                } else {
                    break;
                }
            }
            if Path::new(tail).exists() {
                return PathBuf::from(tail);
            }
        }
        direct
    }

    fn read_bytes(&self, raw_path: &str, span: Span, log: &mut MacroEnvLog) -> Result<(PathBuf, Vec<u8>), MacroError> {
        let resolved = self.resolve_path(raw_path);
        log.record_file(&resolved);
        let bytes = fs::read(&resolved).map_err(|e| {
            MacroError::new(format!("couldn't read `{}`: {}", resolved.display(), e), span)
        })?;
        Ok((resolved, bytes))
    }

    fn read_utf8(&self, raw_path: &str, span: Span, log: &mut MacroEnvLog) -> Result<(PathBuf, String), MacroError> {
        let (resolved, bytes) = self.read_bytes(raw_path, span, log)?;
        let text = String::from_utf8(bytes).map_err(|e| {
            MacroError::new(format!("`{}` was not valid UTF-8: {}", resolved.display(), e), span)
        })?;
        Ok((resolved, text))
    }

    fn push_include_guard(&mut self, resolved: &Path, span: Span) -> Result<(), MacroError> {
        let canonical = fs::canonicalize(resolved).unwrap_or_else(|_| resolved.to_path_buf());
        if self.include_stack.iter().any(|p| p == &canonical) {
            return Err(MacroError::new(format!("cyclic `include!` of `{}`", resolved.display()), span));
        }
        self.include_stack.push(canonical);
        Ok(())
    }

    fn pop_include_guard(&mut self) {
        self.include_stack.pop();
    }
}

/// Fast-path probe checking whether `source` may invoke `env!`, `option_env!`, `concat!`,
/// `include!`, `include_str!`, or `include_bytes!`.
pub(in crate::syntax) fn has_builtin_env_macro_hint(source: &str) -> bool {
    source.contains('!')
        && (source.contains("env")
            || source.contains("concat")
            || source.contains("include")
            || source.contains("stringify"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinEnvKind {
    Env,
    OptionEnv,
    Concat,
    Stringify,
    Include,
    IncludeStr,
    IncludeBytes,
}

impl BuiltinEnvKind {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "env" => Some(Self::Env),
            "option_env" => Some(Self::OptionEnv),
            "concat" => Some(Self::Concat),
            "stringify" => Some(Self::Stringify),
            "include" => Some(Self::Include),
            "include_str" => Some(Self::IncludeStr),
            "include_bytes" => Some(Self::IncludeBytes),
            _ => None,
        }
    }
}

struct BuiltinCall<'a> {
    kind: BuiltinEnvKind,
    call_span: Span,
    args: &'a TokenStream,
    next_idx: usize,
}

fn detect_builtin_call<'a>(stream: &'a TokenStream, idx: usize) -> Option<BuiltinCall<'a>> {
    let TokenTree::Leaf(first_tok, _) = stream.get(idx)? else { return None; };
    let first_lex = stream.lexeme_at(idx).unwrap_or("");
    if !is_ident_leaf(*first_tok, first_lex) { return None; }
    let (kind, bang_idx) = if let Some(k) = BuiltinEnvKind::from_name(first_lex) {
        (k, idx + 1)
    } else if matches!(first_lex, "std" | "core") {
        let TokenTree::Leaf(Token { kind: TokenKind::ColonColon, .. }, _) = stream.get(idx + 1)? else { return None; };
        let TokenTree::Leaf(seg_tok, _) = stream.get(idx + 2)? else { return None; };
        let seg_lex = stream.lexeme_at(idx + 2).unwrap_or("");
        if !is_ident_leaf(*seg_tok, seg_lex) { return None; }
        (BuiltinEnvKind::from_name(seg_lex)?, idx + 3)
    } else {
        return None;
    };
    let (Some(TokenTree::Leaf(Token { kind: TokenKind::Bang, .. }, _)), Some(TokenTree::Delimited { close_span, stream: args, .. })) =
        (stream.get(bang_idx), stream.get(bang_idx + 1))
    else { return None; };
    Some(BuiltinCall { kind, call_span: Span::new(first_tok.span.start, close_span.end), args, next_idx: bang_idx + 2 })
}

/// Expands all `env!`, `option_env!`, `concat!`, `include!`, `include_str!`, and
/// `include_bytes!` invocations inside `stream`, returning `(expanded, did_expand)`.
pub fn expand_builtin_env_in_stream(
    stream: &TokenStream,
    ctx: &mut MacroEnvContext,
    log: &mut MacroEnvLog,
    max_depth: usize,
) -> Result<(TokenStream, bool), MacroError> {
    expand_stream_rec(stream, ctx, log, 0, max_depth)
}

fn expand_stream_rec(
    stream: &TokenStream,
    ctx: &mut MacroEnvContext,
    log: &mut MacroEnvLog,
    depth: usize,
    max_depth: usize,
) -> Result<(TokenStream, bool), MacroError> {
    if depth > max_depth {
        return Err(MacroError::new(format!("Macro recursion depth limit ({}) exceeded", max_depth), stream.span()));
    }
    let (mut out, mut did_expand, mut i) = (TokenStream::new(), false, 0usize);
    while let Some(tree) = stream.get(i) {
        if let Some(call) = detect_builtin_call(stream, i) {
            if depth >= max_depth {
                return Err(MacroError::new(format!("Macro recursion depth limit ({}) exceeded", max_depth), call.call_span));
            }
            if call.kind == BuiltinEnvKind::Stringify {
                out.extend_from_stream(&make_str_lit_stream(&call.args.to_source_string(), call.call_span));
            } else {
                let (expanded_args, _) = expand_stream_rec(call.args, ctx, log, depth + 1, max_depth)?;
                out.extend_from_stream(&eval_builtin_call(call.kind, &expanded_args, call.call_span, ctx, log, depth, max_depth)?);
            }
            did_expand = true;
            i = call.next_idx;
            continue;
        }
        match tree {
            TokenTree::Leaf(..) => out.push_tree(tree, stream.lexeme_at(i).unwrap_or("")),
            TokenTree::Delimited { delim, open_span, close_span, stream: inner } => {
                let (inner_out, inner_changed) = expand_stream_rec(inner, ctx, log, depth, max_depth)?;
                did_expand |= inner_changed;
                out.push_delimited(*delim, *open_span, *close_span, inner_out);
            }
        }
        i += 1;
    }
    Ok((out, did_expand))
}

fn eval_builtin_call(
    kind: BuiltinEnvKind,
    args: &TokenStream,
    call_span: Span,
    ctx: &mut MacroEnvContext,
    log: &mut MacroEnvLog,
    depth: usize,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    match kind {
        BuiltinEnvKind::Env => {
            let (key, custom_msg) = extract_env_args(args, call_span)?;
            match ctx.lookup_env(&key, log) {
                Some(val) => Ok(make_str_lit_stream(&val, call_span)),
                None => Err(MacroError::new(
                    custom_msg.unwrap_or_else(|| {
                        format!("environment variable `{}` not defined at compile time", key)
                    }),
                    call_span,
                )),
            }
        }
        BuiltinEnvKind::OptionEnv => {
            let key = extract_single_str_arg(args, "option_env!", call_span)?;
            Ok(make_option_env_stream(ctx.lookup_env(&key, log).as_deref(), call_span))
        }
        BuiltinEnvKind::Concat => Ok(make_str_lit_stream(&eval_concat_args(args, call_span)?, call_span)),
        BuiltinEnvKind::Stringify => Ok(make_str_lit_stream(&args.to_source_string(), call_span)),
        BuiltinEnvKind::Include => {
            let raw_path = extract_single_str_arg(args, "include!", call_span)?;
            expand_include_file(&raw_path, call_span, ctx, log, depth, max_depth)
        }
        BuiltinEnvKind::IncludeStr => {
            let raw_path = extract_single_str_arg(args, "include_str!", call_span)?;
            let (_, text) = ctx.read_utf8(&raw_path, call_span, log)?;
            Ok(make_str_lit_stream(&text, call_span))
        }
        BuiltinEnvKind::IncludeBytes => {
            let raw_path = extract_single_str_arg(args, "include_bytes!", call_span)?;
            let (_, bytes) = ctx.read_bytes(&raw_path, call_span, log)?;
            Ok(make_bytes_lit_stream(&bytes, call_span))
        }
    }
}

fn expand_include_file(
    raw_path: &str,
    call_span: Span,
    ctx: &mut MacroEnvContext,
    log: &mut MacroEnvLog,
    depth: usize,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    let (resolved, source) = ctx.read_utf8(raw_path, call_span, log)?;
    ctx.push_include_guard(&resolved, call_span)?;
    let raw_tokens = SwarLexer::tokenize(&source);
    let result = TokenStream::from_tokens(&raw_tokens, &source)
        .and_then(|parsed| expand_stream_rec(&parsed, ctx, log, depth + 1, max_depth));
    ctx.pop_include_guard();
    result.map(|(s, _)| s)
}

fn split_comma_args(args: &TokenStream) -> Vec<TokenStream> {
    let mut parts = Vec::new();
    let mut cur = TokenStream::new();
    for (tree, lex) in args.iter_with_lexemes() {
        if matches!(tree, TokenTree::Leaf(Token { kind: TokenKind::Comma, .. }, _)) {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push_tree(tree, lex);
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn extract_single_str_arg(args: &TokenStream, macro_name: &str, span: Span) -> Result<String, MacroError> {
    let parts = split_comma_args(args);
    if parts.len() != 1 || parts[0].is_empty() {
        return Err(MacroError::new(format!("`{}` takes 1 string literal argument", macro_name), span));
    }
    parse_stream_as_string_lit(&parts[0], span)
}

fn extract_env_args(args: &TokenStream, span: Span) -> Result<(String, Option<String>), MacroError> {
    let parts = split_comma_args(args);
    if parts.is_empty() || parts.len() > 2 || parts.iter().any(TokenStream::is_empty) {
        return Err(MacroError::new("`env!` takes 1 or 2 string literal arguments", span));
    }
    let key = parse_stream_as_string_lit(&parts[0], span)?;
    let custom = if parts.len() == 2 { Some(parse_stream_as_string_lit(&parts[1], span)?) } else { None };
    Ok((key, custom))
}

fn parse_stream_as_string_lit(part: &TokenStream, fallback_span: Span) -> Result<String, MacroError> {
    if part.len() == 1 {
        if let Some(TokenTree::Leaf(tok, _)) = part.get(0) {
            if tok.kind == TokenKind::StrLit {
                return unescape_rust_string(part.lexeme_at(0).unwrap_or(""), tok.span);
            }
        }
    }
    // Support raw string literals split by SwarLexer (`r` + `"..."`).
    if part.len() == 2 {
        if let (Some(TokenTree::Leaf(r_tok, _)), Some(TokenTree::Leaf(s_tok, _))) =
            (part.get(0), part.get(1))
        {
            if part.lexeme_at(0) == Some("r")
                && s_tok.kind == TokenKind::StrLit
                && r_tok.span.end == s_tok.span.start
            {
                let raw = part.lexeme_at(1).unwrap_or("");
                if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
                    return Ok(raw[1..raw.len() - 1].to_string());
                }
            }
        }
    }
    Err(MacroError::new(
        "expected a string literal argument",
        if part.is_empty() { fallback_span } else { part.span() },
    ))
}

fn eval_concat_args(args: &TokenStream, call_span: Span) -> Result<String, MacroError> {
    let mut out = String::new();
    for part in split_comma_args(args) {
        if part.is_empty() {
            return Err(MacroError::new("expected a literal expression in `concat!`", call_span));
        }
        append_concat_arg(&part, &mut out)?;
    }
    Ok(out)
}

fn append_concat_arg(part: &TokenStream, out: &mut String) -> Result<(), MacroError> {
    let sp = part.span();
    if let Ok(s) = parse_stream_as_string_lit(part, sp) {
        out.push_str(&s);
        return Ok(());
    }
    if part.len() == 2 {
        if let (
            Some(TokenTree::Leaf(Token { kind: TokenKind::Minus, .. }, _)),
            Some(TokenTree::Leaf(num_tok, _)),
        ) = (part.get(0), part.get(1))
        {
            if let Some(rendered) = format_numeric_concat_leaf(num_tok.kind, part.lexeme_at(1).unwrap_or("")) {
                out.push('-');
                out.push_str(&rendered);
                return Ok(());
            }
        }
    }
    if part.len() == 1 {
        if let Some(TokenTree::Leaf(tok, _)) = part.get(0) {
            let lex = part.lexeme_at(0).unwrap_or("");
            match tok.kind {
                TokenKind::KwTrue => { out.push_str("true"); return Ok(()); }
                TokenKind::KwFalse => { out.push_str("false"); return Ok(()); }
                TokenKind::IntLit(v) if lex.starts_with('\'') && lex.ends_with('\'') => {
                    if let Some(ch) = char::from_u32(v as u32) {
                        out.push(ch);
                        return Ok(());
                    }
                }
                _ => {
                    if let Some(rendered) = format_numeric_concat_leaf(tok.kind, lex) {
                        out.push_str(&rendered);
                        return Ok(());
                    }
                }
            }
        }
    }
    Err(MacroError::new("expected a literal in `concat!`", sp))
}

fn format_numeric_concat_leaf(kind: TokenKind, lex: &str) -> Option<String> {
    let has_radix = matches!(lex.get(..2), Some("0x" | "0X" | "0b" | "0B" | "0o" | "0O"));
    match kind {
        TokenKind::IntLit(v) | TokenKind::TypedIntLit(v, _) => Some(if has_radix {
            (v as u32).to_string()
        } else {
            lex.split(|c| matches!(c, 'u' | 'i')).next().unwrap_or(lex).replace('_', "")
        }),
        TokenKind::Int64Lit(v, _) => Some(v.to_string()),
        TokenKind::FloatLit(_, _) => Some(
            lex.strip_suffix("f32").or_else(|| lex.strip_suffix("f64")).unwrap_or(lex).replace('_', ""),
        ),
        _ => None,
    }
}

fn parse_unicode_escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, span: Span) -> Result<char, MacroError> {
    if chars.next() != Some('{') {
        return Err(MacroError::new("expected `{` in `\\u{...}` escape", span));
    }
    let (mut code, mut digits) = (0u32, 0usize);
    while let Some(ch) = chars.next() {
        if ch == '}' { break; }
        if ch == '_' { continue; }
        let d = ch.to_digit(16).ok_or_else(|| MacroError::new("invalid hex digit in `\\u{...}`", span))?;
        code = (code << 4) | d;
        digits += 1;
    }
    if digits == 0 {
        return Err(MacroError::new("empty `\\u{...}` escape", span));
    }
    char::from_u32(code).ok_or_else(|| MacroError::new("invalid Unicode scalar in `\\u{...}`", span))
}

fn unescape_rust_string(raw: &str, span: Span) -> Result<String, MacroError> {
    if let Some(after_r) = raw.strip_prefix('r') {
        let hashes = after_r.bytes().take_while(|&b| b == b'#').count();
        let after_hashes = &after_r[hashes..];
        if after_hashes.starts_with('"') && after_hashes.len() >= 2 + hashes {
            let content_end = after_hashes.len() - 1 - hashes;
            if after_hashes[content_end..].starts_with('"')
                && after_hashes[content_end + 1..].bytes().all(|b| b == b'#')
            {
                return Ok(after_hashes[1..content_end].to_string());
            }
        }
    }
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return Err(MacroError::new("invalid string literal", span));
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some('0') => out.push('\0'),
            Some('\n') => while matches!(chars.peek(), Some(&(' ' | '\t' | '\n' | '\r'))) { chars.next(); },
            Some('\r') if chars.peek() == Some(&'\n') => {
                chars.next();
                while matches!(chars.peek(), Some(&(' ' | '\t' | '\n' | '\r'))) { chars.next(); }
            }
            Some('x') => {
                let (Some(a), Some(b)) = (chars.next().and_then(|d| d.to_digit(16)), chars.next().and_then(|d| d.to_digit(16))) else {
                    return Err(MacroError::new("invalid `\\x` escape in string literal", span));
                };
                out.push(((a << 4) | b) as u8 as char);
            }
            Some('u') => out.push(parse_unicode_escape(&mut chars, span)?),
            Some(other) => return Err(MacroError::new(format!("unknown character escape `\\{}`", other), span)),
            None => return Err(MacroError::new("unterminated escape in string literal", span)),
        }
    }
    Ok(out)
}

fn push_escaped_char(ch: char, out: &mut String) {
    match ch {
        '\\' => out.push_str("\\\\"),
        '"' => out.push_str("\\\""),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\0' => out.push_str("\\0"),
        _ => out.push(ch),
    }
}

fn make_str_lit_stream(value: &str, span: Span) -> TokenStream {
    let mut lex = String::with_capacity(value.len() + 2);
    lex.push('"');
    value.chars().for_each(|ch| push_escaped_char(ch, &mut lex));
    lex.push('"');
    let mut out = TokenStream::new();
    out.push_leaf(Token::new(TokenKind::StrLit, span), SyntaxContextId::ROOT, lex);
    out
}

fn make_option_env_stream(val: Option<&str>, span: Span) -> TokenStream {
    let mut out = TokenStream::new();
    match val {
        Some(text) => {
            out.push_leaf(Token::new(TokenKind::Ident, span), SyntaxContextId::ROOT, "Some");
            out.push_delimited(DelimKind::Paren, span, span, make_str_lit_stream(text, span));
        }
        None => out.push_leaf(Token::new(TokenKind::Ident, span), SyntaxContextId::ROOT, "None"),
    }
    out
}

fn make_bytes_lit_stream(bytes: &[u8], span: Span) -> TokenStream {
    let mut out = TokenStream::new();
    let ascii_reversible = bytes.iter().all(|&b| matches!(b, b'\n' | b'\r' | b'\t' | b'\0') || (0x20..=0x7E).contains(&b));
    if ascii_reversible {
        let mut lex = String::with_capacity(bytes.len() + 3);
        lex.push_str("b\"");
        bytes.iter().for_each(|&b| push_escaped_char(b as char, &mut lex));
        lex.push('"');
        out.push_leaf(Token::new(TokenKind::ByteStrLit, span), SyntaxContextId::ROOT, lex);
        return out;
    }
    let mut inner = TokenStream::new();
    for (idx, &b) in bytes.iter().enumerate() {
        if idx > 0 {
            inner.push_leaf(Token::new(TokenKind::Comma, span), SyntaxContextId::ROOT, ",");
        }
        inner.push_leaf(Token::new(TokenKind::TypedIntLit(i32::from(b), TypeId::U8), span), SyntaxContextId::ROOT, format!("{}u8", b));
    }
    out.push_delimited(DelimKind::Bracket, span, span, inner);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::macro_exp::MacroExpander;
    use crate::syntax::PodParser;

    #[test]
    fn test_env_missing_rustc_diagnostic_and_option_env() {
        let mut exp = MacroExpander::new();
        exp.unset_env_var("FOO");
        let err = exp.expand_source_macros("fn main() -> &'static str { env!(\"FOO\") }").expect_err("missing env");
        assert_eq!(err.message(), "environment variable `FOO` not defined at compile time");
        assert_eq!(exp.env_log().queried_env_vars, vec!["FOO".to_string()]);
        let custom = exp.expand_source_macros("fn main() -> &'static str { env!(\"FOO\", \"missing foo\") }").expect_err("custom msg");
        assert_eq!(custom.message(), "missing foo");

        exp.set_env_var("BAR", "hello\n\"world\"");
        let ok_src = exp.expand_source_macros(
            "fn a() -> &'static str { env!(\"BAR\") }\nfn b() -> Option<&'static str> { option_env!(\"BAR\") }\nfn c() -> Option<&'static str> { option_env!(\"MISSING_OPT\") }",
        ).expect("expand env and option_env");
        assert!(ok_src.contains("\"hello\\n\\\"world\\\"\"") && ok_src.contains("Some(\"hello\\n\\\"world\\\"\")") && ok_src.contains("None"));
        assert!(exp.env_log().queried_env_vars.contains(&"BAR".to_string()) && exp.env_log().queried_env_vars.contains(&"MISSING_OPT".to_string()));
        assert_eq!(PodParser::parse_module(&ok_src).expect("parse option_env").functions.len(), 3);
    }

    #[test]
    fn test_concat_literals_and_nested_env() {
        let mut exp = MacroExpander::new();
        exp.set_env_var("PKG_VER", "1.2.3");
        let out = exp.expand_source_macros(
            "fn s() -> &'static str { concat!(\"v\", env!(\"PKG_VER\"), \"-\", 4_2u32, \"-\", -7, \"-\", true, '!') }\nfn empty() -> &'static str { concat!() }",
        ).expect("expand concat");
        assert!(out.contains("\"v1.2.3-42--7-true!\"") && out.contains("\"\""));
    }

    #[test]
    fn test_include_concat_env_out_dir_build_rs_pattern() {
        let root = std::env::temp_dir().join(format!("rux_builtin_env_inc_{}", std::process::id()));
        let sub = root.join("sub");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&sub).expect("create temp dirs");
        fs::write(sub.join("helper.rs"), "pub fn nested_val() -> i32 { 77 }\n").expect("write helper");
        fs::write(root.join("gen.rs"), "include!(\"sub/helper.rs\");\npub fn from_out_dir() -> i32 { nested_val() + 23 }\n").expect("write gen");

        let mut exp = MacroExpander::new();
        exp.set_env_var("OUT_DIR", root.to_string_lossy().as_ref());
        let expanded = exp.expand_source_macros("include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\nfn main() -> i32 { from_out_dir() }").expect("expand include");
        assert!(expanded.contains("fn nested_val") && expanded.contains("fn from_out_dir"));
        let table = PodParser::parse_module(&expanded).expect("parse expanded build.rs");
        assert!(table.functions.iter().any(|f| table.symbols.resolve(f.name) == "from_out_dir"));
        assert!(table.functions.iter().any(|f| table.symbols.resolve(f.name) == "nested_val"));
        assert!(exp.env_log().queried_env_vars.contains(&"OUT_DIR".to_string()));
        assert!(exp.env_log().accessed_files.iter().any(|p| p.ends_with("gen.rs")));
        assert!(exp.env_log().accessed_files.iter().any(|p| p.ends_with("helper.rs")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_include_str_include_bytes_and_cyclic_guard() {
        let root = std::env::temp_dir().join(format!("rux_builtin_env_str_{}", std::process::id()));
        let src_dir = root.join("src");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&src_dir).expect("create src dir");
        fs::write(src_dir.join("msg.txt"), "line1\nline2").expect("write msg");
        fs::write(src_dir.join("ascii.bin"), b"RUX0\n").expect("write ascii");
        fs::write(src_dir.join("raw.bin"), &[0x01u8, 0xFFu8, 0x7Fu8]).expect("write raw");
        fs::write(src_dir.join("cyc_a.rs"), "include!(\"cyc_b.rs\");").expect("write cyc_a");
        fs::write(src_dir.join("cyc_b.rs"), "include!(\"cyc_a.rs\");").expect("write cyc_b");

        let mut exp = MacroExpander::new().with_source_path(src_dir.join("main.rs"));
        let expanded = exp.expand_source_macros(
            "fn a() -> &'static str { include_str!(\"msg.txt\") }\nfn b() -> &'static [u8] { include_bytes!(\"ascii.bin\") }\nfn c() -> [u8; 3] { include_bytes!(\"raw.bin\") }",
        ).expect("expand include_str/bytes");
        assert!(expanded.contains("\"line1\\nline2\"") && expanded.contains("b\"RUX0\\n\"") && expanded.contains("[1u8, 255u8, 127u8]"));
        assert_eq!(PodParser::parse_module(&expanded).expect("parse include_str/bytes").functions.len(), 3);
        let cyc_err = exp.expand_source_macros("include!(\"cyc_a.rs\");").expect_err("cyclic include must fail");
        assert!(cyc_err.message().contains("cyclic `include!`"));
        let _ = fs::remove_dir_all(&root);
    }
}
