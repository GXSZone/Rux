//! TokenTree and TokenStream representation for `macro_rules!` parsing and expansion.
//!
//! Provides bidirectional conversion between raw `&str` / `&[Token]` and nested `TokenTree`
//! streams while preserving original `Span`s, `SyntaxContextId` hygiene marks, and exact
//! token lexemes across multi-source macro definitions and expansions.

#![cfg_attr(not(test), allow(dead_code))]

use super::hygiene::SyntaxContextId;
use crate::core::Span;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use std::fmt;

/// Error produced during token tree parsing, pattern compilation, matching, or expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroError {
    message: String,
    span: Span,
}

impl MacroError {
    /// Creates a new macro error diagnostic with a plain-English message and source span.
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Returns the human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns the source span associated with this error.
    pub fn span(&self) -> Span {
        self.span
    }
}

impl fmt::Display for MacroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at {}..{})", self.message, self.span.start, self.span.end)
    }
}

impl std::error::Error for MacroError {}

/// Delimiter kind enclosing a nested `TokenStream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DelimKind {
    Paren,
    Brace,
    Bracket,
}

impl DelimKind {
    /// Returns the opening delimiter `TokenKind`.
    pub const fn open_kind(self) -> TokenKind {
        match self {
            Self::Paren => TokenKind::LParen,
            Self::Brace => TokenKind::LBrace,
            Self::Bracket => TokenKind::LBracket,
        }
    }

    /// Returns the closing delimiter `TokenKind`.
    pub const fn close_kind(self) -> TokenKind {
        match self {
            Self::Paren => TokenKind::RParen,
            Self::Brace => TokenKind::RBrace,
            Self::Bracket => TokenKind::RBracket,
        }
    }

    /// Returns the opening delimiter character as a static slice.
    pub const fn open_str(self) -> &'static str {
        match self {
            Self::Paren => "(",
            Self::Brace => "{",
            Self::Bracket => "[",
        }
    }

    /// Returns the closing delimiter character as a static slice.
    pub const fn close_str(self) -> &'static str {
        match self {
            Self::Paren => ")",
            Self::Brace => "}",
            Self::Bracket => "]",
        }
    }

    /// Maps an opening delimiter `TokenKind` to `DelimKind`.
    pub const fn from_open(kind: TokenKind) -> Option<Self> {
        match kind {
            TokenKind::LParen => Some(Self::Paren),
            TokenKind::LBrace => Some(Self::Brace),
            TokenKind::LBracket => Some(Self::Bracket),
            _ => None,
        }
    }

    /// Maps a closing delimiter `TokenKind` to `DelimKind`.
    pub const fn from_close(kind: TokenKind) -> Option<Self> {
        match kind {
            TokenKind::RParen => Some(Self::Paren),
            TokenKind::RBrace => Some(Self::Brace),
            TokenKind::RBracket => Some(Self::Bracket),
            _ => None,
        }
    }
}

/// Single node in a nested macro token tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenTree {
    Leaf(Token, SyntaxContextId),
    Delimited {
        delim: DelimKind,
        open_span: Span,
        close_span: Span,
        stream: TokenStream,
    },
}

/// Self-contained sequence of `TokenTree` items paired with per-leaf lexeme text.
///
/// Keeping `trees` and `lexemes` private guarantees strict index alignment and allows
/// combining tokens from multiple `macro_rules!` definitions and call sites without
/// requiring a single backing source string.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TokenStream {
    trees: Vec<TokenTree>,
    lexemes: Vec<String>,
}

impl TokenStream {
    /// Creates an empty `TokenStream`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of top-level `TokenTree` items in this stream.
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    /// Returns `true` when this stream contains zero top-level items.
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// Returns the top-level `TokenTree` at `idx`, if in bounds.
    pub fn get(&self, idx: usize) -> Option<&TokenTree> {
        self.trees.get(idx)
    }

    /// Returns the last top-level `TokenTree` in this stream, if non-empty.
    pub fn last(&self) -> Option<&TokenTree> {
        self.trees.last()
    }

    /// Returns the stored lexeme for the leaf at `idx` (empty for `Delimited`).
    pub fn lexeme_at(&self, idx: usize) -> Option<&str> {
        self.lexemes.get(idx).map(String::as_str)
    }

    /// Returns an iterator over top-level `TokenTree` items.
    pub fn iter(&self) -> impl Iterator<Item = &TokenTree> {
        self.trees.iter()
    }

    /// Iterates over `(tree, lexeme)` pairs in this stream.
    pub fn iter_with_lexemes(&self) -> impl Iterator<Item = (&TokenTree, &str)> {
        self.trees
            .iter()
            .zip(self.lexemes.iter().map(String::as_str))
    }

    /// Appends an arbitrary `TokenTree` (leaf or delimited) alongside its lexeme.
    pub fn push_tree(&mut self, tree: &TokenTree, lexeme: &str) {
        match tree {
            TokenTree::Leaf(tok, ctx) => self.push_leaf(*tok, *ctx, lexeme),
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream,
            } => self.push_delimited(*delim, *open_span, *close_span, stream.clone()),
        }
    }

    /// Appends a single `Leaf` token with its hygiene context and lexeme text.
    pub fn push_leaf(
        &mut self,
        token: Token,
        ctx: SyntaxContextId,
        lexeme: impl Into<String>,
    ) {
        self.trees.push(TokenTree::Leaf(token, ctx));
        self.lexemes.push(lexeme.into());
    }

    /// Appends a `Delimited` subtree.
    pub fn push_delimited(
        &mut self,
        delim: DelimKind,
        open_span: Span,
        close_span: Span,
        stream: TokenStream,
    ) {
        self.trees.push(TokenTree::Delimited {
            delim,
            open_span,
            close_span,
            stream,
        });
        self.lexemes.push(String::new());
    }

    /// Appends all items from `other` into `self`.
    pub fn extend_from_stream(&mut self, other: &TokenStream) {
        self.trees.extend(other.trees.iter().cloned());
        self.lexemes.extend(other.lexemes.iter().cloned());
    }

    /// Extracts a sub-stream covering `[start..end)`.
    pub fn slice(&self, start: usize, end: usize) -> Self {
        let clamped_end = end.min(self.trees.len());
        let clamped_start = start.min(clamped_end);
        Self {
            trees: self.trees[clamped_start..clamped_end].to_vec(),
            lexemes: self.lexemes[clamped_start..clamped_end].to_vec(),
        }
    }

    /// Returns the combined source span covering the first through last items in this stream.
    pub fn span(&self) -> Span {
        let Some(first) = self.trees.first() else {
            return Span::default();
        };
        let last = self.trees.last().unwrap_or(first);
        Span::new(tree_span(first).start, tree_span(last).end)
    }

    /// Returns a cloned stream where every leaf carries `transform(ctx)`.
    pub fn map_contexts<F>(&self, mut transform: F) -> Self
    where
        F: FnMut(SyntaxContextId) -> SyntaxContextId,
    {
        self.map_contexts_inner(&mut transform)
    }

    fn map_contexts_inner<F>(&self, transform: &mut F) -> Self
    where
        F: FnMut(SyntaxContextId) -> SyntaxContextId,
    {
        let mut out = Self::new();
        for (tree, lex) in self.iter_with_lexemes() {
            match tree {
                TokenTree::Leaf(tok, ctx) => {
                    out.push_leaf(*tok, transform(*ctx), lex);
                }
                TokenTree::Delimited {
                    delim,
                    open_span,
                    close_span,
                    stream,
                } => {
                    out.push_delimited(
                        *delim,
                        *open_span,
                        *close_span,
                        stream.map_contexts_inner(transform),
                    );
                }
            }
        }
        out
    }

    /// Tokenizes raw source text with `SwarLexer` and parses it into a `TokenStream`.
    pub fn from_source(source: &str) -> Result<Self, MacroError> {
        let tokens = SwarLexer::tokenize(source);
        Self::from_tokens_with_ctx(&tokens, source, SyntaxContextId::ROOT)
    }

    /// Parses a flat `&[Token]` slice backed by `source` into a nested `TokenStream`.
    pub fn from_tokens(tokens: &[Token], source: &str) -> Result<Self, MacroError> {
        Self::from_tokens_with_ctx(tokens, source, SyntaxContextId::ROOT)
    }

    /// Parses a flat `&[Token]` slice backed by `source`, assigning `ctx` to each leaf.
    pub fn from_tokens_with_ctx(
        tokens: &[Token],
        source: &str,
        ctx: SyntaxContextId,
    ) -> Result<Self, MacroError> {
        let mut cursor = 0usize;
        let stream = parse_delim_group(tokens, source, ctx, &mut cursor, None)?;
        if cursor < tokens.len() && tokens[cursor].kind != TokenKind::Eof {
            return Err(MacroError::new(
                "Unexpected trailing tokens in token stream",
                tokens[cursor].span,
            ));
        }
        Ok(stream)
    }

    /// Flattens nested `TokenTree` items into `(Token, SyntaxContextId, String)` tuples,
    /// reconstructing opening and closing delimiter tokens with their original spans.
    pub fn flatten_tokens(&self) -> Vec<(Token, SyntaxContextId, String)> {
        let mut out = Vec::new();
        self.flatten_into(&mut out);
        out
    }

    fn flatten_into(&self, out: &mut Vec<(Token, SyntaxContextId, String)>) {
        for (tree, lex) in self.iter_with_lexemes() {
            match tree {
                TokenTree::Leaf(tok, ctx) => {
                    out.push((*tok, *ctx, lex.to_string()));
                }
                TokenTree::Delimited {
                    delim,
                    open_span,
                    close_span,
                    stream,
                } => {
                    out.push((
                        Token::new(delim.open_kind(), *open_span),
                        SyntaxContextId::ROOT,
                        delim.open_str().to_string(),
                    ));
                    stream.flatten_into(out);
                    out.push((
                        Token::new(delim.close_kind(), *close_span),
                        SyntaxContextId::ROOT,
                        delim.close_str().to_string(),
                    ));
                }
            }
        }
    }

    /// Flattens this stream into a plain `Vec<Token>`, preserving all spans.
    pub fn to_flat_tokens(&self) -> Vec<Token> {
        self.flatten_tokens().into_iter().map(|(t, _, _)| t).collect()
    }

    /// Serializes this `TokenStream` back into canonical source text with safe token spacing.
    pub fn to_source_string(&self) -> String {
        let flat = self.flatten_tokens();
        serialize_flat_tokens(&flat)
    }
}

/// Returns the span of a single `TokenTree`.
pub fn tree_span(tree: &TokenTree) -> Span {
    match tree {
        TokenTree::Leaf(tok, _) => tok.span,
        TokenTree::Delimited {
            open_span,
            close_span,
            ..
        } => Span::new(open_span.start, close_span.end),
    }
}

/// Returns `true` if `lexeme` represents a Rust lifetime token (e.g. `'a`, `'static`, `'_`).
pub fn is_lifetime_lexeme(lexeme: &str) -> bool {
    let bytes = lexeme.as_bytes();
    bytes.len() >= 2
        && bytes[0] == b'\''
        && bytes[bytes.len() - 1] != b'\''
        && (bytes[1].is_ascii_alphabetic() || bytes[1] == b'_')
}

/// Returns `true` if `token` + `lexeme` represents an identifier (excluding `$` and lifetimes).
pub fn is_ident_leaf(token: Token, lexeme: &str) -> bool {
    token.kind == TokenKind::Ident
        && lexeme != "$"
        && !is_lifetime_lexeme(lexeme)
        && lexeme
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || !c.is_ascii())
}

/// Returns `true` if `token` + `lexeme` is a valid macro definition or invocation name
/// (including `print`/`println`, which `SwarLexer` tokenizes as dedicated keywords).
pub fn is_macro_name_leaf(token: Token, lexeme: &str) -> bool {
    is_ident_leaf(token, lexeme)
        || matches!(token.kind, TokenKind::KwPrint | TokenKind::KwPrintln)
}

/// Returns `true` if `kind` is a Rust keyword recognized by `SwarLexer`.
pub const fn is_keyword_kind(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::KwFn
            | TokenKind::KwPub
            | TokenKind::KwImpl
            | TokenKind::KwTrait
            | TokenKind::KwConst
            | TokenKind::KwStruct
            | TokenKind::KwEnum
            | TokenKind::KwMatch
            | TokenKind::KwMod
            | TokenKind::KwUse
            | TokenKind::KwLet
            | TokenKind::KwMut
            | TokenKind::KwReturn
            | TokenKind::KwIf
            | TokenKind::KwElse
            | TokenKind::KwWhile
            | TokenKind::KwFor
            | TokenKind::KwIn
            | TokenKind::KwLoop
            | TokenKind::KwBreak
            | TokenKind::KwContinue
            | TokenKind::KwAs
            | TokenKind::KwTrue
            | TokenKind::KwFalse
            | TokenKind::KwMove
            | TokenKind::KwPrint
            | TokenKind::KwPrintln
            | TokenKind::KwUnsafe
            | TokenKind::KwUnion
    )
}

/// Returns the static canonical text for keywords and punctuation `TokenKind`s.
pub const fn static_token_text(kind: TokenKind) -> Option<&'static str> {
    match kind {
        TokenKind::KwFn => Some("fn"),
        TokenKind::KwPub => Some("pub"),
        TokenKind::KwImpl => Some("impl"),
        TokenKind::KwTrait => Some("trait"),
        TokenKind::KwConst => Some("const"),
        TokenKind::KwStruct => Some("struct"),
        TokenKind::KwEnum => Some("enum"),
        TokenKind::KwMatch => Some("match"),
        TokenKind::KwMod => Some("mod"),
        TokenKind::KwUse => Some("use"),
        TokenKind::KwLet => Some("let"),
        TokenKind::KwMut => Some("mut"),
        TokenKind::KwReturn => Some("return"),
        TokenKind::KwIf => Some("if"),
        TokenKind::KwElse => Some("else"),
        TokenKind::KwWhile => Some("while"),
        TokenKind::KwFor => Some("for"),
        TokenKind::KwIn => Some("in"),
        TokenKind::KwLoop => Some("loop"),
        TokenKind::KwBreak => Some("break"),
        TokenKind::KwContinue => Some("continue"),
        TokenKind::KwAs => Some("as"),
        TokenKind::KwTrue => Some("true"),
        TokenKind::KwFalse => Some("false"),
        TokenKind::KwMove => Some("move"),
        TokenKind::KwPrint => Some("print"),
        TokenKind::KwPrintln => Some("println"),
        TokenKind::KwUnsafe => Some("unsafe"),
        TokenKind::KwUnion => Some("union"),
        TokenKind::LParen => Some("("),
        TokenKind::RParen => Some(")"),
        TokenKind::LBrace => Some("{"),
        TokenKind::RBrace => Some("}"),
        TokenKind::LBracket => Some("["),
        TokenKind::RBracket => Some("]"),
        TokenKind::Colon => Some(":"),
        TokenKind::ColonColon => Some("::"),
        TokenKind::Semi => Some(";"),
        TokenKind::Comma => Some(","),
        TokenKind::Dot => Some("."),
        TokenKind::DotDot => Some(".."),
        TokenKind::DotDotDot => Some("..."),
        TokenKind::DotDotEq => Some("..="),
        TokenKind::Arrow => Some("->"),
        TokenKind::FatArrow => Some("=>"),
        TokenKind::Plus => Some("+"),
        TokenKind::PlusEq => Some("+="),
        TokenKind::Minus => Some("-"),
        TokenKind::MinusEq => Some("-="),
        TokenKind::Star => Some("*"),
        TokenKind::StarEq => Some("*="),
        TokenKind::Slash => Some("/"),
        TokenKind::SlashEq => Some("/="),
        TokenKind::Percent => Some("%"),
        TokenKind::PercentEq => Some("%="),
        TokenKind::Amp => Some("&"),
        TokenKind::AmpEq => Some("&="),
        TokenKind::AmpAmp => Some("&&"),
        TokenKind::Pipe => Some("|"),
        TokenKind::PipeEq => Some("|="),
        TokenKind::PipePipe => Some("||"),
        TokenKind::Caret => Some("^"),
        TokenKind::CaretEq => Some("^="),
        TokenKind::Shl => Some("<<"),
        TokenKind::ShlEq => Some("<<="),
        TokenKind::Shr => Some(">>"),
        TokenKind::ShrEq => Some(">>="),
        TokenKind::Eq => Some("="),
        TokenKind::EqEq => Some("=="),
        TokenKind::BangEq => Some("!="),
        TokenKind::Lt => Some("<"),
        TokenKind::LtEq => Some("<="),
        TokenKind::Gt => Some(">"),
        TokenKind::GtEq => Some(">="),
        TokenKind::Bang => Some("!"),
        TokenKind::Question => Some("?"),
        TokenKind::Hash => Some("#"),
        TokenKind::Eof => Some(""),
        TokenKind::Ident
        | TokenKind::Lifetime
        | TokenKind::IntLit(_)
        | TokenKind::TypedIntLit(_, _)
        | TokenKind::Int64Lit(_, _)
        | TokenKind::FloatLit(_, _)
        | TokenKind::StrLit
        | TokenKind::ByteStrLit => None,
    }
}

fn parse_delim_group(
    tokens: &[Token],
    source: &str,
    ctx: SyntaxContextId,
    cursor: &mut usize,
    expected_close: Option<(DelimKind, Span)>,
) -> Result<TokenStream, MacroError> {
    let mut stream = TokenStream::new();
    while *cursor < tokens.len() {
        let tok = tokens[*cursor];
        if tok.kind == TokenKind::Eof {
            break;
        }
        if let Some(delim) = DelimKind::from_open(tok.kind) {
            *cursor += 1;
            let inner = parse_delim_group(tokens, source, ctx, cursor, Some((delim, tok.span)))?;
            if *cursor >= tokens.len() || tokens[*cursor].kind != delim.close_kind() {
                return Err(MacroError::new(
                    format!("Unclosed delimiter `{}`", delim.open_str()),
                    tok.span,
                ));
            }
            let close_tok = tokens[*cursor];
            *cursor += 1;
            stream.push_delimited(delim, tok.span, close_tok.span, inner);
            continue;
        }
        if let Some(close_delim) = DelimKind::from_close(tok.kind) {
            match expected_close {
                Some((exp_delim, _)) if exp_delim == close_delim => {
                    return Ok(stream);
                }
                Some((exp_delim, open_sp)) => {
                    return Err(MacroError::new(
                        format!(
                            "Mismatched closing delimiter `{}` (expected `{}` opened at {}..{})",
                            close_delim.close_str(),
                            exp_delim.close_str(),
                            open_sp.start,
                            open_sp.end
                        ),
                        tok.span,
                    ));
                }
                None => {
                    return Err(MacroError::new(
                        format!("Unexpected closing delimiter `{}`", close_delim.close_str()),
                        tok.span,
                    ));
                }
            }
        }

        // Reconstruct unclosed single-quote lifetimes (`'a`, `'static`, `'_`) split by SwarLexer.
        let (merged_tok, merged_lex) = coalesce_lifetime_token(tokens, source, cursor);
        stream.push_leaf(merged_tok, ctx, merged_lex);
    }

    if let Some((exp_delim, open_sp)) = expected_close {
        return Err(MacroError::new(
            format!("Unclosed delimiter `{}`", exp_delim.open_str()),
            open_sp,
        ));
    }
    Ok(stream)
}

fn coalesce_lifetime_token(tokens: &[Token], source: &str, cursor: &mut usize) -> (Token, String) {
    let tok = tokens[*cursor];
    *cursor += 1;
    let lex = slice_token_lexeme(tok, source);

    if tok.kind == TokenKind::Lifetime {
        return (tok, lex);
    }
    if matches!(tok.kind, TokenKind::IntLit(_)) && is_lifetime_lexeme(&lex) {
        if let Some(&next_tok) = tokens.get(*cursor) {
            if next_tok.span.start == tok.span.end
                && (next_tok.kind == TokenKind::Ident || is_keyword_kind(next_tok.kind))
            {
                let next_lex = slice_token_lexeme(next_tok, source);
                if next_lex
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    *cursor += 1;
                    let combined_span = Span::new(tok.span.start, next_tok.span.end);
                    let mut combined_lex = lex;
                    combined_lex.push_str(&next_lex);
                    return (Token::new(TokenKind::Ident, combined_span), combined_lex);
                }
            }
        }
        return (Token::new(TokenKind::Ident, tok.span), lex);
    }

    (tok, lex)
}

fn slice_token_lexeme(tok: Token, source: &str) -> String {
    let start = tok.span.start as usize;
    let end = tok.span.end as usize;
    if start <= end && end <= source.len() {
        source[start..end].to_string()
    } else if let Some(s) = static_token_text(tok.kind) {
        s.to_string()
    } else {
        match tok.kind {
            TokenKind::IntLit(v) => v.to_string(),
            TokenKind::TypedIntLit(v, _) => v.to_string(),
            TokenKind::Int64Lit(v, _) => v.to_string(),
            _ => String::new(),
        }
    }
}

/// Serializes flattened `(Token, SyntaxContextId, String)` items into valid spaced source text.
pub fn serialize_flat_tokens(flat: &[(Token, SyntaxContextId, String)]) -> String {
    let mut out = String::new();
    for i in 0..flat.len() {
        let (tok, _, ref lex) = flat[i];
        if tok.kind == TokenKind::Eof {
            continue;
        }
        if i > 0 {
            let (prev_tok, _, ref prev_lex) = flat[i - 1];
            if needs_space_between(prev_tok.kind, prev_lex, tok.kind, lex) {
                out.push(' ');
            }
        }
        out.push_str(lex);
    }
    out
}

fn is_word_like(kind: TokenKind, lex: &str) -> bool {
    if is_keyword_kind(kind) {
        return true;
    }
    match kind {
        TokenKind::Ident => lex != "$" && !lex.is_empty(),
        TokenKind::Lifetime
        | TokenKind::IntLit(_)
        | TokenKind::TypedIntLit(_, _)
        | TokenKind::Int64Lit(_, _)
        | TokenKind::FloatLit(_, _)
        | TokenKind::StrLit
        | TokenKind::ByteStrLit => true,
        _ => false,
    }
}

fn needs_space_between(
    prev_kind: TokenKind,
    prev_lex: &str,
    cur_kind: TokenKind,
    cur_lex: &str,
) -> bool {
    if prev_lex == "$" || prev_kind == TokenKind::ColonColon || cur_kind == TokenKind::ColonColon {
        return false;
    }
    if matches!(
        prev_kind,
        TokenKind::LParen | TokenKind::LBracket | TokenKind::Hash | TokenKind::Bang
    ) {
        return false;
    }
    if matches!(
        cur_kind,
        TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::Comma
            | TokenKind::Semi
            | TokenKind::Bang
    ) {
        return false;
    }
    if matches!(cur_kind, TokenKind::LParen | TokenKind::LBracket)
        && (is_word_like(prev_kind, prev_lex)
            || matches!(prev_kind, TokenKind::Bang | TokenKind::Hash))
    {
        return false;
    }
    if prev_kind == TokenKind::Dot || cur_kind == TokenKind::Dot {
        return matches!(prev_kind, TokenKind::IntLit(_)) && cur_kind == TokenKind::Dot;
    }
    if is_word_like(prev_kind, prev_lex) && is_word_like(cur_kind, cur_lex) {
        return true;
    }
    if matches!(prev_kind, TokenKind::RParen | TokenKind::RBracket)
        && is_word_like(cur_kind, cur_lex)
    {
        return true;
    }
    if prev_kind == TokenKind::LBrace && cur_kind == TokenKind::RBrace {
        return false;
    }
    if matches!(prev_kind, TokenKind::Comma | TokenKind::Semi | TokenKind::Colon) {
        return true;
    }
    if matches!(
        prev_kind,
        TokenKind::LBrace | TokenKind::RBrace | TokenKind::FatArrow | TokenKind::Arrow
    ) || matches!(
        cur_kind,
        TokenKind::LBrace | TokenKind::RBrace | TokenKind::FatArrow | TokenKind::Arrow
    ) {
        return true;
    }
    // Prevent adjacent punctuation tokens from fusing into multi-char operators (`- >`, `= >`, `: :`).
    if would_fuse_tokens(prev_lex, cur_lex) {
        return true;
    }
    // Put spaces around binary/assignment operators for readable canonical formatting.
    is_spaced_operator(prev_kind) || is_spaced_operator(cur_kind)
}

fn is_spaced_operator(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Eq
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::Plus
            | TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::Slash
            | TokenKind::SlashEq
            | TokenKind::Percent
            | TokenKind::PercentEq
            | TokenKind::LtEq
            | TokenKind::GtEq
            | TokenKind::AmpEq
            | TokenKind::AmpAmp
            | TokenKind::Pipe
            | TokenKind::PipeEq
            | TokenKind::PipePipe
            | TokenKind::Shl
            | TokenKind::ShlEq
            | TokenKind::Shr
            | TokenKind::ShrEq
            | TokenKind::Caret
            | TokenKind::CaretEq
    )
}

fn would_fuse_tokens(a: &str, b: &str) -> bool {
    let Some(last) = a.chars().last() else {
        return false;
    };
    let Some(first) = b.chars().next() else {
        return false;
    };
    matches!(
        (last, first),
        (':', ':')
            | ('.', '.')
            | ('-', '>')
            | ('-', '=')
            | ('=', '=')
            | ('=', '>')
            | ('+', '=')
            | ('*', '=')
            | ('/', '=')
            | ('%', '=')
            | ('!', '=')
            | ('<', '=')
            | ('<', '<')
            | ('>', '=')
            | ('>', '>')
            | ('&', '&')
            | ('|', '|')
            | ('\'', _)
            | ('b', '"' | '\'')
    )
}
