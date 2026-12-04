//! Zero-dependency `proc_macro` `TokenStream` `RUXTS01` binary wire protocol,
//! out-of-process RPC bridge, and procedural macro dispatch for `rux::syntax`.

#![cfg_attr(not(test), allow(dead_code))]

use super::hygiene::{HygieneTable, SyntaxContextId};
use super::proc_derive::{
    find_item_end, parse_attr_tree, parse_proc_macro_def_attr, scan_serde_traits,
    strip_consumed_attrs_with, ParsedAttrItem, SerdeTraitContext,
};
use super::proc_dylib::eval_inline_proc_macro_body;
use super::std_derive::synthesize_builtin_derive;
use super::tt::{
    is_ident_leaf, is_keyword_kind, is_lifetime_lexeme, DelimKind, MacroError, TokenStream,
    TokenTree,
};
use crate::core::cold_meta::ProcMacroKind;
use crate::core::Span;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// 8-byte wire header magic identifying the `RUXTS01` `TokenStream` binary format.
pub const RUXTS01_MAGIC: [u8; 8] = *b"RUXTS01\0";
/// Fixed `RUXTS01` wire header byte length (`magic[8] + token_count[4] + string_bytes[4]`).
pub const RUXTS01_HEADER_BYTES: usize = 16;
/// Fixed `RUXTS01` token record byte length (`kind[1] + flags[1] + span[8] + payloads[8]`).
pub const RUXTS01_RECORD_BYTES: usize = 18;

/// Wire node discriminator in `RUXTS01` 18-byte records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WireTokenKind {
    Group = 0,
    Ident = 1,
    Punct = 2,
    Literal = 3,
}

/// Delimiter encoding in `RUXTS01` `Group` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WireDelimiter {
    Paren = 0,
    Brace = 1,
    Bracket = 2,
    None = 3,
}

/// Punctuation spacing encoding in `RUXTS01` `Punct` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WireSpacing {
    Alone = 0,
    Joint = 1,
}

/// Literal kind encoding in `RUXTS01` `Literal` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WireLitKind {
    Int = 0,
    Float = 1,
    Str = 2,
    ByteStr = 3,
    Char = 4,
    Other = 5,
}

#[derive(Debug, Clone, Copy)]
struct WireRecord {
    kind: u8,
    flags: u8,
    span_start: u32,
    span_end: u32,
    payload_a: u32,
    payload_b: u32,
}

impl WireRecord {
    fn write_le(self, out: &mut Vec<u8>) {
        out.push(self.kind);
        out.push(self.flags);
        out.extend_from_slice(&self.span_start.to_le_bytes());
        out.extend_from_slice(&self.span_end.to_le_bytes());
        out.extend_from_slice(&self.payload_a.to_le_bytes());
        out.extend_from_slice(&self.payload_b.to_le_bytes());
    }

    fn read_le(slice: &[u8]) -> Self {
        Self {
            kind: slice[0],
            flags: slice[1],
            span_start: u32::from_le_bytes([slice[2], slice[3], slice[4], slice[5]]),
            span_end: u32::from_le_bytes([slice[6], slice[7], slice[8], slice[9]]),
            payload_a: u32::from_le_bytes([slice[10], slice[11], slice[12], slice[13]]),
            payload_b: u32::from_le_bytes([slice[14], slice[15], slice[16], slice[17]]),
        }
    }
}

fn push_string(strings: &mut Vec<u8>, s: &str) -> (u32, u32) {
    let off = strings.len() as u32;
    let len = s.len() as u32;
    strings.extend_from_slice(s.as_bytes());
    (off, len)
}

fn literal_wire_kind(tok: Token, lex: &str) -> Option<WireLitKind> {
    match tok.kind {
        TokenKind::StrLit => Some(WireLitKind::Str),
        TokenKind::ByteStrLit => Some(WireLitKind::ByteStr),
        TokenKind::FloatLit(_, _) => Some(WireLitKind::Float),
        TokenKind::IntLit(_) | TokenKind::TypedIntLit(_, _) | TokenKind::Int64Lit(_, _) => {
            if lex.starts_with('\'') && lex.ends_with('\'') && lex.len() >= 3 {
                Some(WireLitKind::Char)
            } else {
                Some(WireLitKind::Int)
            }
        }
        _ => None,
    }
}

fn encode_stream_into(
    stream: &TokenStream,
    records: &mut Vec<WireRecord>,
    strings: &mut Vec<u8>,
) -> u32 {
    let mut direct_count = 0u32;
    for (tree, lex) in stream.iter_with_lexemes() {
        match tree {
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                let flags = match delim {
                    DelimKind::Paren => WireDelimiter::Paren as u8,
                    DelimKind::Brace => WireDelimiter::Brace as u8,
                    DelimKind::Bracket => WireDelimiter::Bracket as u8,
                };
                let rec_idx = records.len();
                records.push(WireRecord {
                    kind: WireTokenKind::Group as u8,
                    flags,
                    span_start: open_span.start,
                    span_end: close_span.end,
                    payload_a: 0,
                    payload_b: 0,
                });
                let child_count = encode_stream_into(inner, records, strings);
                records[rec_idx].payload_a = child_count;
                direct_count += 1;
            }
            TokenTree::Leaf(tok, _) => {
                if let Some(lit_kind) = literal_wire_kind(*tok, lex) {
                    let (off, len) = push_string(strings, lex);
                    records.push(WireRecord {
                        kind: WireTokenKind::Literal as u8,
                        flags: lit_kind as u8,
                        span_start: tok.span.start,
                        span_end: tok.span.end,
                        payload_a: off,
                        payload_b: len,
                    });
                    direct_count += 1;
                } else if is_ident_leaf(*tok, lex)
                    || is_keyword_kind(tok.kind)
                    || is_lifetime_lexeme(lex)
                {
                    let is_raw = u8::from(lex.starts_with("r#"));
                    let (off, len) = push_string(strings, lex);
                    records.push(WireRecord {
                        kind: WireTokenKind::Ident as u8,
                        flags: is_raw,
                        span_start: tok.span.start,
                        span_end: tok.span.end,
                        payload_a: off,
                        payload_b: len,
                    });
                    direct_count += 1;
                } else {
                    let mut chars = lex.chars().peekable();
                    while let Some(ch) = chars.next() {
                        let spacing = if chars.peek().is_some() {
                            WireSpacing::Joint as u8
                        } else {
                            WireSpacing::Alone as u8
                        };
                        records.push(WireRecord {
                            kind: WireTokenKind::Punct as u8,
                            flags: spacing,
                            span_start: tok.span.start,
                            span_end: tok.span.end,
                            payload_a: ch as u32,
                            payload_b: 0,
                        });
                        direct_count += 1;
                    }
                }
            }
        }
    }
    direct_count
}

/// Encodes a `TokenStream` into the compact zero-dependency `RUXTS01` binary wire format.
pub fn encode_ruxts01(stream: &TokenStream) -> Vec<u8> {
    let mut records = Vec::new();
    let mut strings = Vec::new();
    let _ = encode_stream_into(stream, &mut records, &mut strings);

    let total_bytes = RUXTS01_HEADER_BYTES + records.len() * RUXTS01_RECORD_BYTES + strings.len();
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&RUXTS01_MAGIC);
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    out.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    for rec in records {
        rec.write_le(&mut out);
    }
    out.extend_from_slice(&strings);
    out
}

fn decode_single_token_kind(lex: &str, expected_ident: bool) -> TokenKind {
    if expected_ident && (lex.starts_with("r#") || is_lifetime_lexeme(lex)) {
        return TokenKind::Ident;
    }
    let toks = SwarLexer::tokenize(lex);
    if toks.len() == 2 && toks[1].kind == TokenKind::Eof {
        return toks[0].kind;
    }
    if expected_ident {
        TokenKind::Ident
    } else {
        toks.first().map_or(TokenKind::Ident, |t| t.kind)
    }
}

fn read_str_slice<'a>(
    str_table: &'a str,
    off: u32,
    len: u32,
    span: Span,
) -> Result<&'a str, MacroError> {
    let start = off as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or_else(|| MacroError::new("RUXTS01 string offset overflow", span))?;
    str_table
        .get(start..end)
        .ok_or_else(|| MacroError::new("RUXTS01 string slice out of bounds", span))
}

fn flush_punct_run(run: &[(char, Span)], out: &mut TokenStream) {
    if run.is_empty() {
        return;
    }
    let mut combined = String::with_capacity(run.len());
    for &(ch, _) in run {
        combined.push(ch);
    }
    let mut toks = SwarLexer::tokenize(&combined);
    if toks.last().is_some_and(|t| t.kind == TokenKind::Eof) {
        toks.pop();
    }
    if toks.is_empty() {
        for &(ch, sp) in run {
            out.push_leaf(Token::new(TokenKind::Ident, sp), SyntaxContextId::ROOT, ch.to_string());
        }
        return;
    }
    let mut run_idx = 0usize;
    for tok in toks {
        let lex = &combined[tok.span.start as usize..tok.span.end as usize];
        let mut span = run.get(run_idx).map_or_else(Span::default, |x| x.1);
        let mut consumed_bytes = 0usize;
        while run_idx < run.len() && consumed_bytes < lex.len() {
            let (ch, ch_sp) = run[run_idx];
            if consumed_bytes == 0 {
                span = ch_sp;
            } else if ch_sp.end > span.end {
                span.end = ch_sp.end;
            }
            consumed_bytes += ch.len_utf8();
            run_idx += 1;
        }
        out.push_leaf(Token::new(tok.kind, span), SyntaxContextId::ROOT, lex);
    }
}

fn decode_records(
    rec_bytes: &[u8],
    str_table: &str,
    cursor: &mut usize,
    total_records: usize,
    target_children: Option<usize>,
) -> Result<TokenStream, MacroError> {
    let mut out = TokenStream::new();
    let mut seen_children = 0usize;
    let mut punct_run: Vec<(char, Span)> = Vec::new();

    while *cursor < total_records {
        if let Some(limit) = target_children {
            if seen_children >= limit {
                break;
            }
        }
        let off = *cursor * RUXTS01_RECORD_BYTES;
        let rec = WireRecord::read_le(&rec_bytes[off..off + RUXTS01_RECORD_BYTES]);
        *cursor += 1;
        seen_children += 1;
        let span = Span::new(rec.span_start, rec.span_end);

        if rec.kind != WireTokenKind::Punct as u8 && !punct_run.is_empty() {
            flush_punct_run(&punct_run, &mut out);
            punct_run.clear();
        }

        match rec.kind {
            0 => {
                let child_count = rec.payload_a as usize;
                let inner = decode_records(
                    rec_bytes,
                    str_table,
                    cursor,
                    total_records,
                    Some(child_count),
                )?;
                match rec.flags {
                    0..=2 => {
                        let delim = match rec.flags {
                            0 => DelimKind::Paren,
                            1 => DelimKind::Brace,
                            _ => DelimKind::Bracket,
                        };
                        let (open_sp, close_sp) = if span.end > span.start {
                            (
                                Span::new(span.start, span.start.saturating_add(1).min(span.end)),
                                Span::new(span.end.saturating_sub(1).max(span.start), span.end),
                            )
                        } else {
                            (span, span)
                        };
                        out.push_delimited(delim, open_sp, close_sp, inner);
                    }
                    3 => out.extend_from_stream(&inner),
                    other => {
                        return Err(MacroError::new(
                            format!("Invalid RUXTS01 group delimiter flags `{}`", other),
                            span,
                        ));
                    }
                }
            }
            1 => {
                let raw = read_str_slice(str_table, rec.payload_a, rec.payload_b, span)?;
                let text = if rec.flags == 1 && !raw.starts_with("r#") {
                    format!("r#{}", raw)
                } else {
                    raw.to_string()
                };
                let kind = decode_single_token_kind(&text, true);
                out.push_leaf(Token::new(kind, span), SyntaxContextId::ROOT, text);
            }
            2 => {
                let ch = char::from_u32(rec.payload_a).ok_or_else(|| {
                    MacroError::new("Invalid Unicode scalar in RUXTS01 punct record", span)
                })?;
                punct_run.push((ch, span));
                if rec.flags == WireSpacing::Alone as u8 {
                    flush_punct_run(&punct_run, &mut out);
                    punct_run.clear();
                }
            }
            3 => {
                let raw = read_str_slice(str_table, rec.payload_a, rec.payload_b, span)?;
                let kind = decode_single_token_kind(raw, false);
                out.push_leaf(Token::new(kind, span), SyntaxContextId::ROOT, raw);
            }
            other => {
                return Err(MacroError::new(
                    format!("Invalid RUXTS01 token record kind `{}`", other),
                    span,
                ));
            }
        }
    }

    if !punct_run.is_empty() {
        flush_punct_run(&punct_run, &mut out);
    }
    if let Some(limit) = target_children {
        if seen_children < limit {
            return Err(MacroError::new(
                "Truncated RUXTS01 group children in wire payload",
                Span::default(),
            ));
        }
    }
    Ok(out)
}

/// Decodes a `RUXTS01` binary buffer into a `TokenStream`.
pub fn decode_ruxts01(bytes: &[u8]) -> Result<TokenStream, MacroError> {
    if bytes.len() < RUXTS01_HEADER_BYTES {
        return Err(MacroError::new(
            "Truncated RUXTS01 header (expected at least 16 bytes)",
            Span::default(),
        ));
    }
    if bytes[..8] != RUXTS01_MAGIC {
        return Err(MacroError::new(
            "Invalid RUXTS01 wire magic header",
            Span::default(),
        ));
    }
    let token_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let string_bytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;

    let rec_bytes_len = token_count
        .checked_mul(RUXTS01_RECORD_BYTES)
        .ok_or_else(|| MacroError::new("RUXTS01 record table size overflow", Span::default()))?;
    let str_start = RUXTS01_HEADER_BYTES
        .checked_add(rec_bytes_len)
        .ok_or_else(|| MacroError::new("RUXTS01 offset overflow", Span::default()))?;
    let total_expected = str_start
        .checked_add(string_bytes)
        .ok_or_else(|| MacroError::new("RUXTS01 total size overflow", Span::default()))?;
    if bytes.len() != total_expected {
        return Err(MacroError::new(
            format!(
                "RUXTS01 wire payload length mismatch: expected {}, got {}",
                total_expected,
                bytes.len()
            ),
            Span::default(),
        ));
    }

    let str_table = std::str::from_utf8(&bytes[str_start..total_expected])
        .map_err(|_| MacroError::new("RUXTS01 string table contains invalid UTF-8", Span::default()))?;
    let mut cursor = 0usize;
    let stream = decode_records(
        &bytes[RUXTS01_HEADER_BYTES..str_start],
        str_table,
        &mut cursor,
        token_count,
        None,
    )?;
    if cursor != token_count {
        return Err(MacroError::new(
            "RUXTS01 decoder did not consume all token records",
            Span::default(),
        ));
    }
    Ok(stream)
}

fn collect_input_contexts(
    stream: &TokenStream,
    map: &mut HashMap<(u32, u32, String), SyntaxContextId>,
) {
    for (tree, lex) in stream.iter_with_lexemes() {
        match tree {
            TokenTree::Leaf(tok, ctx) => {
                if tok.span.start < tok.span.end {
                    map.entry((tok.span.start, tok.span.end, lex.to_string()))
                        .or_insert(*ctx);
                }
            }
            TokenTree::Delimited { stream: inner, .. } => collect_input_contexts(inner, map),
        }
    }
}

fn apply_hygiene_rec(
    stream: &TokenStream,
    input_map: &HashMap<(u32, u32, String), SyntaxContextId>,
    exp_ctx: SyntaxContextId,
    call_site_span: Span,
) -> TokenStream {
    let mut out = TokenStream::new();
    for (tree, lex) in stream.iter_with_lexemes() {
        match tree {
            TokenTree::Leaf(tok, _) => {
                let key = (tok.span.start, tok.span.end, lex.to_string());
                if let Some(&orig_ctx) = input_map.get(&key) {
                    out.push_leaf(*tok, orig_ctx, lex);
                } else {
                    let eff_span = if tok.span.start < tok.span.end {
                        tok.span
                    } else {
                        call_site_span
                    };
                    out.push_leaf(Token::new(tok.kind, eff_span), exp_ctx, lex);
                }
            }
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                let eff_open = if open_span.start < open_span.end {
                    *open_span
                } else {
                    call_site_span
                };
                let eff_close = if close_span.start < close_span.end {
                    *close_span
                } else {
                    call_site_span
                };
                out.push_delimited(
                    *delim,
                    eff_open,
                    eff_close,
                    apply_hygiene_rec(inner, input_map, exp_ctx, call_site_span),
                );
            }
        }
    }
    out
}

/// Restores hygienic `SyntaxContextId` marks on a procedural macro output stream:
/// tokens preserving call-site spans from `input_stream` retain their original context,
/// while newly synthesized bindings receive an isolated `is_def_site = true` context.
pub fn apply_proc_macro_hygiene(
    output: &TokenStream,
    hygiene: &mut HygieneTable,
    input_stream: &TokenStream,
    call_site_span: Span,
) -> TokenStream {
    let mut input_map = HashMap::new();
    collect_input_contexts(input_stream, &mut input_map);
    let exp_ctx = hygiene.enter_scope(SyntaxContextId::ROOT, true);
    apply_hygiene_rec(output, &input_map, exp_ctx, call_site_span)
}

/// Decodes a `RUXTS01` binary response and restores hygienic `SyntaxContextId`s via `HygieneTable`.
pub fn decode_ruxts01_hygienic(
    bytes: &[u8],
    hygiene: &mut HygieneTable,
    input_stream: &TokenStream,
    call_site_span: Span,
) -> Result<TokenStream, MacroError> {
    let raw = decode_ruxts01(bytes)?;
    Ok(apply_proc_macro_hygiene(&raw, hygiene, input_stream, call_site_span))
}

/// Invokes an external compiled `rux-proc-macro` plugin executable over `stdin`/`stdout`
/// using the `RUXTS01` binary wire protocol.
pub fn invoke_proc_macro_process(
    exe_path: &Path,
    input: &TokenStream,
) -> Result<TokenStream, MacroError> {
    let span = input.span();
    let payload = encode_ruxts01(input);
    let mut child = Command::new(exe_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            MacroError::new(
                format!("Failed to spawn proc-macro plugin `{}`: {}", exe_path.display(), e),
                span,
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload).map_err(|e| {
            MacroError::new(
                format!(
                    "Failed to write RUXTS01 payload to proc-macro `{}`: {}",
                    exe_path.display(),
                    e
                ),
                span,
            )
        })?;
    }

    let output = child.wait_with_output().map_err(|e| {
        MacroError::new(
            format!("Failed waiting on proc-macro plugin `{}`: {}", exe_path.display(), e),
            span,
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MacroError::new(
            format!(
                "Proc-macro plugin `{}` exited with {}: {}",
                exe_path.display(),
                output.status,
                stderr.trim()
            ),
            span,
        ));
    }
    decode_ruxts01(&output.stdout)
}

/// Resolves an external proc-macro plugin executable path via `RUX_PROC_MACRO_<NAME>`.
pub fn resolve_proc_macro_plugin_exe(name: &str) -> Option<PathBuf> {
    let upper = name.to_ascii_uppercase().replace('-', "_");
    let upper_key = format!("RUX_PROC_MACRO_{}", upper);
    if let Ok(val) = std::env::var(&upper_key) {
        if !val.trim().is_empty() {
            return Some(PathBuf::from(val));
        }
    }
    let raw_key = format!("RUX_PROC_MACRO_{}", name.replace('-', "_"));
    if raw_key != upper_key {
        if let Ok(val) = std::env::var(&raw_key) {
            if !val.trim().is_empty() {
                return Some(PathBuf::from(val));
            }
        }
    }
    None
}

/// Fast-path probe checking if any `RUX_PROC_MACRO_*` environment plugin could apply to `source`.
pub fn has_env_proc_macro_hint(source: &str) -> bool {
    if !source.contains("#[") && !source.contains('!') {
        return false;
    }
    std::env::vars_os().any(|(k, v)| {
        !v.is_empty()
            && k.to_str()
                .is_some_and(|ks| ks.starts_with("RUX_PROC_MACRO_"))
    })
}

/// In-tree procedural macro callback signature operating over `TokenStream`.
pub type ProcMacroCallback = fn(&TokenStream) -> Result<TokenStream, MacroError>;

/// Registered procedural macro entry in `ProcMacroRegistry`.
#[derive(Debug, Clone)]
pub struct ProcMacroEntry {
    pub kind: ProcMacroKind,
    pub macro_name: String,
    pub fn_name: String,
    pub helper_attrs: Vec<String>,
    pub plugin_exe: Option<PathBuf>,
    pub handler: Option<ProcMacroCallback>,
    pub fn_body: Option<TokenStream>,
}

/// Registry of active procedural macros (`#[proc_macro]`, `#[proc_macro_derive]`, `#[proc_macro_attribute]`).
#[derive(Debug, Default, Clone)]
pub struct ProcMacroRegistry {
    entries: HashMap<(u8, String), ProcMacroEntry>,
    helper_attr_set: HashSet<String>,
}

impl ProcMacroRegistry {
    /// Creates an empty procedural macro registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates a procedural macro entry.
    pub fn register(&mut self, entry: ProcMacroEntry) {
        for h in &entry.helper_attrs {
            self.helper_attr_set.insert(h.clone());
        }
        self.entries
            .insert((entry.kind as u8, entry.macro_name.clone()), entry);
    }

    /// Registers an in-tree Rust procedural macro handler function.
    pub fn register_handler(
        &mut self,
        kind: ProcMacroKind,
        macro_name: impl Into<String>,
        helper_attrs: Vec<String>,
        handler: ProcMacroCallback,
    ) {
        let name = macro_name.into();
        self.register(ProcMacroEntry {
            kind,
            fn_name: name.clone(),
            macro_name: name,
            helper_attrs,
            plugin_exe: None,
            handler: Some(handler),
            fn_body: None,
        });
    }

    /// Looks up a registered procedural macro by `(kind, macro_name)`.
    pub fn get(&self, kind: ProcMacroKind, name: &str) -> Option<&ProcMacroEntry> {
        self.entries.get(&(kind as u8, name.to_string()))
    }

    /// Returns `true` if `attr_name` is a registered helper attribute or `serde`.
    pub fn is_known_helper_attr(&self, attr_name: &str) -> bool {
        attr_name == "serde" || self.helper_attr_set.contains(attr_name)
    }
}

pub(super) fn run_via_ruxts01_bridge<F>(
    input: &TokenStream,
    hygiene: &mut HygieneTable,
    call_site_span: Span,
    expander: F,
) -> Result<TokenStream, MacroError>
where
    F: FnOnce(&TokenStream) -> Result<TokenStream, MacroError>,
{
    let req_bytes = encode_ruxts01(input);
    let decoded_in = decode_ruxts01(&req_bytes)?;
    let expanded = expander(&decoded_in)?;
    let resp_bytes = encode_ruxts01(&expanded);
    decode_ruxts01_hygienic(&resp_bytes, hygiene, input, call_site_span)
}

fn invoke_registered_entry(
    entry: Option<&ProcMacroEntry>,
    macro_name: &str,
    input: &TokenStream,
    hygiene: &mut HygieneTable,
    call_site_span: Span,
) -> Result<TokenStream, MacroError> {
    if let Some(exe) = entry
        .and_then(|e| e.plugin_exe.clone())
        .or_else(|| resolve_proc_macro_plugin_exe(macro_name))
        .or_else(|| {
            entry
                .filter(|e| e.handler.is_none() && e.fn_body.is_none())
                .and_then(|_| super::proc_dylib::resolve_proc_macro_bin_env())
        })
    {
        let out = super::proc_dylib::invoke_proc_macro_plugin(
            &exe,
            macro_name,
            input,
            encode_ruxts01,
            decode_ruxts01,
            invoke_proc_macro_process,
        )?;
        return Ok(apply_proc_macro_hygiene(&out, hygiene, input, call_site_span));
    }
    if let Some(handler) = entry.and_then(|e| e.handler) {
        return run_via_ruxts01_bridge(input, hygiene, call_site_span, handler);
    }
    if let Some(body) = entry.and_then(|e| e.fn_body.as_ref()) {
        return run_via_ruxts01_bridge(input, hygiene, call_site_span, |dec_in| {
            eval_inline_proc_macro_body(body, dec_in, call_site_span)
        });
    }
    Err(MacroError::new(
        format!("No procedural macro implementation registered for `{}`", macro_name),
        call_site_span,
    ))
}

fn scan_proc_macro_defs(stream: &TokenStream, registry: &mut ProcMacroRegistry) {
    let mut i = 0usize;
    while i < stream.len() {
        if let Some(TokenTree::Delimited {
            delim: DelimKind::Brace,
            stream: inner,
            ..
        }) = stream.get(i)
        {
            scan_proc_macro_defs(inner, registry);
            i += 1;
            continue;
        }
        let mut attrs = Vec::new();
        let mut cur = i;
        while let Some((attr, next)) = parse_attr_tree(stream, cur) {
            attrs.push(attr);
            cur = next;
        }
        if let Some((kind, derive_name, helpers)) = attrs.iter().find_map(parse_proc_macro_def_attr)
        {
            let mut fn_cur = cur;
            while fn_cur < stream.len() {
                if let Some(TokenTree::Leaf(tok, _)) = stream.get(fn_cur) {
                    if matches!(tok.kind, TokenKind::KwFn | TokenKind::Semi | TokenKind::LBrace) {
                        break;
                    }
                }
                fn_cur += 1;
            }
            if matches!(
                stream.get(fn_cur),
                Some(TokenTree::Leaf(Token { kind: TokenKind::KwFn, .. }, _))
            ) && matches!(stream.get(fn_cur + 1), Some(TokenTree::Leaf(_, _)))
            {
                let fn_name = stream.lexeme_at(fn_cur + 1).unwrap_or("").to_string();
                let macro_name = match kind {
                    ProcMacroKind::Derive => derive_name.unwrap_or_else(|| fn_name.clone()),
                    _ => fn_name.clone(),
                };
                let end = find_item_end(stream, fn_cur);
                let fn_body = stream.get(end.saturating_sub(1)).and_then(|t| match t {
                    TokenTree::Delimited {
                        delim: DelimKind::Brace,
                        stream: b,
                        ..
                    } => Some(b.clone()),
                    _ => None,
                });
                let plugin_exe = resolve_proc_macro_plugin_exe(&macro_name);
                registry.register(ProcMacroEntry {
                    kind,
                    macro_name,
                    fn_name,
                    helper_attrs: helpers,
                    plugin_exe,
                    handler: None,
                    fn_body,
                });
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

fn push_attr_slice(out: &mut TokenStream, attrs: &[ParsedAttrItem]) {
    for a in attrs {
        for (tree, lex) in &a.raw_attr {
            out.push_tree(tree, lex);
        }
    }
}

/// Expands all active procedural macros (`#[derive(Serialize, Deserialize)]`, custom derives,
/// `#[proc_macro_attribute]` items, and `#[proc_macro]` function-like invocations) inside `stream`.
///
/// Returns `(expanded_stream, did_expand)`. When `did_expand` is `false`, callers may keep the
/// original unexpanded token stream with zero overhead.
pub fn expand_proc_macros_in_stream(
    stream: &TokenStream,
    registry: &ProcMacroRegistry,
    hygiene: &mut HygieneTable,
    max_depth: usize,
) -> Result<(TokenStream, bool), MacroError> {
    let mut active_reg = registry.clone();
    scan_proc_macro_defs(stream, &mut active_reg);
    let mut trait_ctx = SerdeTraitContext::default();
    scan_serde_traits(stream, &mut trait_ctx);
    expand_proc_stream_rec(stream, &active_reg, &trait_ctx, hygiene, 0, max_depth)
}

fn is_builtin_derive_name(name: &str) -> bool {
    matches!(
        name,
        "Serialize" | "Deserialize" | "Debug" | "Clone" | "PartialEq" | "Eq" | "Default" | "Hash"
    )
}

fn is_derive_active(name: &str, registry: &ProcMacroRegistry) -> bool {
    is_builtin_derive_name(name)
        || registry.get(ProcMacroKind::Derive, name).is_some()
        || resolve_proc_macro_plugin_exe(name).is_some()
}

fn expand_proc_stream_rec(
    stream: &TokenStream,
    registry: &ProcMacroRegistry,
    trait_ctx: &SerdeTraitContext,
    hygiene: &mut HygieneTable,
    depth: usize,
    max_depth: usize,
) -> Result<(TokenStream, bool), MacroError> {
    if depth > max_depth {
        return Err(MacroError::new(
            format!("Procedural macro expansion depth limit ({}) exceeded", max_depth),
            stream.span(),
        ));
    }

    let mut out = TokenStream::new();
    let mut did_expand = false;
    let mut i = 0usize;

    while i < stream.len() {
        let mut attrs = Vec::new();
        let mut cur = i;
        while let Some((attr, next)) = parse_attr_tree(stream, cur) {
            attrs.push(attr);
            cur = next;
        }

        if !attrs.is_empty() {
            if attrs.iter().any(|a| parse_proc_macro_def_attr(a).is_some()) {
                push_attr_slice(&mut out, &attrs);
                i = cur;
                continue;
            }

            if let Some(attr_idx) = attrs.iter().position(|a| {
                registry.get(ProcMacroKind::Attribute, &a.name).is_some()
                    || resolve_proc_macro_plugin_exe(&a.name).is_some()
            }) {
                let target_attr = &attrs[attr_idx];
                let item_end = find_item_end(stream, cur);
                let mut item_stream = TokenStream::new();
                for (k, a) in attrs.iter().enumerate() {
                    if k != attr_idx {
                        push_attr_slice(&mut item_stream, std::slice::from_ref(a));
                    }
                }
                item_stream.extend_from_stream(&stream.slice(cur, item_end));
                let entry = registry.get(ProcMacroKind::Attribute, &target_attr.name);
                let replaced = invoke_registered_entry(
                    entry,
                    &target_attr.name,
                    &item_stream,
                    hygiene,
                    item_stream.span(),
                )?;
                let (rec_out, _) = expand_proc_stream_rec(
                    &replaced,
                    registry,
                    trait_ctx,
                    hygiene,
                    depth + 1,
                    max_depth,
                )?;
                out.extend_from_stream(&rec_out);
                did_expand = true;
                i = item_end;
                continue;
            }

            let mut active_derives = Vec::new();
            for a in &attrs {
                if a.name == "derive" {
                    for d in &a.derive_names {
                        if is_derive_active(d, registry) && !active_derives.contains(d) {
                            active_derives.push(d.clone());
                        }
                    }
                }
            }
            if !active_derives.is_empty() {
                let item_end = find_item_end(stream, cur);
                let mut full_item = TokenStream::new();
                push_attr_slice(&mut full_item, &attrs);
                full_item.extend_from_stream(&stream.slice(cur, item_end));

                let cleaned_item = strip_consumed_attrs_with(
                    &full_item,
                    &|n| is_derive_active(n, registry),
                    &|h| registry.is_known_helper_attr(h),
                    true,
                );
                let (clean_rec, _) = expand_proc_stream_rec(
                    &cleaned_item,
                    registry,
                    trait_ctx,
                    hygiene,
                    depth + 1,
                    max_depth,
                )?;
                out.extend_from_stream(&clean_rec);

                for dname in &active_derives {
                    let derived = if is_builtin_derive_name(dname)
                        && registry.get(ProcMacroKind::Derive, dname).is_none()
                        && resolve_proc_macro_plugin_exe(dname).is_none()
                    {
                        let sp = full_item.span();
                        run_via_ruxts01_bridge(&full_item, hygiene, sp, |decoded| {
                            synthesize_builtin_derive(dname, decoded, trait_ctx, sp)
                        })?
                    } else {
                        let entry = registry.get(ProcMacroKind::Derive, dname);
                        invoke_registered_entry(
                            entry,
                            dname,
                            &full_item,
                            hygiene,
                            full_item.span(),
                        )?
                    };
                    let (derived_rec, _) = expand_proc_stream_rec(
                        &derived,
                        registry,
                        trait_ctx,
                        hygiene,
                        depth + 1,
                        max_depth,
                    )?;
                    out.extend_from_stream(&derived_rec);
                }
                did_expand = true;
                i = item_end;
                continue;
            }

            push_attr_slice(&mut out, &attrs);
            i = cur;
            continue;
        }

        if let (
            Some(TokenTree::Leaf(name_tok, _)),
            Some(TokenTree::Leaf(Token { kind: TokenKind::Bang, .. }, _)),
            Some(TokenTree::Delimited {
                stream: args,
                open_span,
                close_span,
                ..
            }),
        ) = (stream.get(i), stream.get(i + 1), stream.get(i + 2))
        {
            let mname = stream.lexeme_at(i).unwrap_or("");
            if name_tok.kind == TokenKind::Ident
                && (registry.get(ProcMacroKind::Function, mname).is_some()
                    || resolve_proc_macro_plugin_exe(mname).is_some())
            {
                let entry = registry.get(ProcMacroKind::Function, mname);
                let call_span = Span::new(name_tok.span.start.min(open_span.start), close_span.end);
                let expanded = invoke_registered_entry(entry, mname, args, hygiene, call_span)?;
                let (rec_out, _) = expand_proc_stream_rec(
                    &expanded,
                    registry,
                    trait_ctx,
                    hygiene,
                    depth + 1,
                    max_depth,
                )?;
                out.extend_from_stream(&rec_out);
                did_expand = true;
                i += 3;
                continue;
            }
        }

        match stream.get(i) {
            Some(TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            }) => {
                let (inner_out, inner_expanded) = expand_proc_stream_rec(
                    inner,
                    registry,
                    trait_ctx,
                    hygiene,
                    depth,
                    max_depth,
                )?;
                did_expand |= inner_expanded;
                out.push_delimited(*delim, *open_span, *close_span, inner_out);
            }
            Some(tree) => out.push_tree(tree, stream.lexeme_at(i).unwrap_or("")),
            None => {}
        }
        i += 1;
    }

    Ok((out, did_expand))
}
