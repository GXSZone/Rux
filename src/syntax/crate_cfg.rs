//! Target-aware `#[cfg(...)]` and `cfg!(...)` predicate evaluator backed by
//! [`crate::core::ext_meta::CfgEnv`].

use crate::core::cold_meta::CrateAttrQuery;
use crate::core::ext_meta::CfgEnv;
use crate::core::pod_ast::AstTable;
use crate::syntax::lexer::{Token, TokenKind};

/// Evaluation mode for `test` predicates inside `#[cfg(...)]` vs `cfg!(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum CfgEvalMode {
    /// Default single-pass module parse mode: keeps both `#[cfg(test)]` and
    /// `#[cfg(not(test))]` items while tagging `is_cfg_test`.
    AttrDualTest,
    /// Strict target/flag mode: evaluates `test` directly from `CfgEnv::test_mode`.
    Strict,
}

/// Immutable token stream view for evaluating `cfg` predicates without
/// introducing a module dependency back onto `parser::state`.
pub(in crate::syntax) struct CfgTokenView<'a> {
    pub(in crate::syntax) source: &'a str,
    pub(in crate::syntax) tokens: &'a [Token],
    pub(in crate::syntax) token_lexemes: Option<&'a [String]>,
    pub(in crate::syntax) cfg_env: &'a CfgEnv,
    pub(in crate::syntax) table: &'a AstTable,
}

impl<'a> CfgTokenView<'a> {
    #[inline]
    fn peek(&self, cursor: usize) -> Token {
        self.tokens.get(cursor).copied().unwrap_or(Token {
            kind: TokenKind::Eof,
            span: crate::core::Span::new(0, 0),
        })
    }

    #[inline]
    fn lex_at(&self, idx: usize) -> &str {
        if let Some(lexemes) = self.token_lexemes {
            if let Some(s) = lexemes.get(idx) {
                return s.as_str();
            }
        }
        self.tokens
            .get(idx)
            .map(|t| t.lexeme(self.source))
            .unwrap_or("")
    }

    fn strip_attr_quotes(raw: &str) -> &str {
        raw.trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw)
    }

    fn skip_balanced_parens(&self, cursor: &mut usize) {
        if self.peek(*cursor).kind != TokenKind::LParen {
            return;
        }
        *cursor += 1;
        let mut depth = 1usize;
        while *cursor < self.tokens.len() && depth > 0 {
            let kind = self.tokens[*cursor].kind;
            *cursor += 1;
            match kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => depth -= 1,
                TokenKind::Eof => break,
                _ => {}
            }
        }
    }

    fn eval_atom(&self, key: &str, value: Option<&str>) -> bool {
        if key == "feature" {
            if let Some(feat) = value {
                return self.cfg_env.matches_atom("feature", Some(feat))
                    || self
                        .table
                        .cold
                        .query_crate_attr(CrateAttrQuery::Feature(feat));
            }
        }
        self.cfg_env.matches_atom(key, value)
    }

    fn eval_predicate(&self, cursor: &mut usize, mode: CfgEvalMode) -> (Option<bool>, bool) {
        let tok_idx = *cursor;
        let tok = self.peek(tok_idx);
        if tok.kind == TokenKind::Eof {
            return (Some(false), false);
        }
        *cursor += 1;
        let key = self.lex_at(tok_idx).to_string();
        if tok.kind != TokenKind::Ident {
            return (Some(false), false);
        }
        match key.as_str() {
            "all" if self.peek(*cursor).kind == TokenKind::LParen => {
                *cursor += 1;
                let mut has_unknown_test = false;
                let mut disabled = false;
                let mut saw_test = false;
                while self.peek(*cursor).kind != TokenKind::Eof
                    && self.peek(*cursor).kind != TokenKind::RParen
                {
                    if self.peek(*cursor).kind == TokenKind::Comma {
                        *cursor += 1;
                        continue;
                    }
                    let (res, is_t) = self.eval_predicate(cursor, mode);
                    saw_test |= is_t;
                    match res {
                        Some(false) => disabled = true,
                        None => has_unknown_test = true,
                        Some(true) => {}
                    }
                }
                if self.peek(*cursor).kind == TokenKind::RParen {
                    *cursor += 1;
                }
                if disabled {
                    (Some(false), false)
                } else if has_unknown_test {
                    (None, saw_test)
                } else {
                    (Some(true), saw_test)
                }
            }
            "any" if self.peek(*cursor).kind == TokenKind::LParen => {
                *cursor += 1;
                let mut enabled = false;
                let mut has_unknown_test = false;
                let mut saw_test = false;
                while self.peek(*cursor).kind != TokenKind::Eof
                    && self.peek(*cursor).kind != TokenKind::RParen
                {
                    if self.peek(*cursor).kind == TokenKind::Comma {
                        *cursor += 1;
                        continue;
                    }
                    let (res, is_t) = self.eval_predicate(cursor, mode);
                    saw_test |= is_t;
                    match res {
                        Some(true) => enabled = true,
                        None => has_unknown_test = true,
                        Some(false) => {}
                    }
                }
                if self.peek(*cursor).kind == TokenKind::RParen {
                    *cursor += 1;
                }
                if enabled {
                    (Some(true), saw_test)
                } else if has_unknown_test {
                    (None, saw_test)
                } else {
                    (Some(false), false)
                }
            }
            "not" if self.peek(*cursor).kind == TokenKind::LParen => {
                *cursor += 1;
                let (inner, _) = if self.peek(*cursor).kind != TokenKind::RParen {
                    self.eval_predicate(cursor, mode)
                } else {
                    (Some(false), false)
                };
                let mut depth = 1usize;
                while self.peek(*cursor).kind != TokenKind::Eof && depth > 0 {
                    let kind = self.tokens[*cursor].kind;
                    *cursor += 1;
                    match kind {
                        TokenKind::LParen => depth += 1,
                        TokenKind::RParen => depth -= 1,
                        _ => {}
                    }
                }
                match inner {
                    Some(b) => (Some(!b), false),
                    None => (None, false),
                }
            }
            "test" => match mode {
                CfgEvalMode::AttrDualTest => (None, true),
                CfgEvalMode::Strict => (Some(self.cfg_env.test_mode), self.cfg_env.test_mode),
            },
            "true" => (Some(true), false),
            "false" => (Some(false), false),
            _ => {
                if self.peek(*cursor).kind == TokenKind::Eq {
                    *cursor += 1;
                    let vidx = *cursor;
                    let vtok = self.peek(vidx);
                    if vtok.kind != TokenKind::Eof {
                        *cursor += 1;
                    }
                    let val = if vtok.kind == TokenKind::StrLit {
                        Self::strip_attr_quotes(self.lex_at(vidx)).to_string()
                    } else {
                        self.lex_at(vidx).to_string()
                    };
                    (Some(self.eval_atom(&key, Some(&val))), false)
                } else {
                    self.skip_balanced_parens(cursor);
                    (Some(self.eval_atom(&key, None)), false)
                }
            }
        }
    }
}

/// Evaluates a `#[cfg(...)]` predicate starting right after the opening `(`.
///
/// Consumes through the matching `)` and returns `(enabled_opt, is_cfg_test)`.
pub(in crate::syntax) fn eval_cfg_attr_tokens(
    view: &CfgTokenView<'_>,
    cursor: &mut usize,
    mode: CfgEvalMode,
) -> (Option<bool>, bool) {
    let mut disabled = false;
    let mut has_unknown_test = false;
    let mut saw_test = false;
    loop {
        if view.peek(*cursor).kind == TokenKind::Eof || view.peek(*cursor).kind == TokenKind::RParen {
            break;
        }
        if view.peek(*cursor).kind == TokenKind::Comma {
            *cursor += 1;
            continue;
        }
        let (res, is_t) = view.eval_predicate(cursor, mode);
        saw_test |= is_t;
        match res {
            Some(false) => disabled = true,
            None => has_unknown_test = true,
            Some(true) => {}
        }
        if view.peek(*cursor).kind != TokenKind::Comma {
            break;
        }
    }
    let mut pdepth = 1usize;
    while view.peek(*cursor).kind != TokenKind::Eof && pdepth > 0 {
        let kind = view.tokens[*cursor].kind;
        *cursor += 1;
        match kind {
            TokenKind::LParen => pdepth += 1,
            TokenKind::RParen => pdepth -= 1,
            _ => {}
        }
    }
    if disabled {
        (Some(false), false)
    } else if has_unknown_test {
        (None, saw_test)
    } else {
        (Some(true), saw_test)
    }
}

/// Evaluates a `#[cfg_attr(pred, ...)]` predicate starting right after the opening `(`.
///
/// Leaves `*cursor` positioned at the first token of the nested attribute (or past `)`
/// when the predicate evaluated to `false`).
pub(in crate::syntax) fn eval_cfg_attr_guard(
    view: &CfgTokenView<'_>,
    cursor: &mut usize,
    mode: CfgEvalMode,
) -> (bool, bool) {
    let (res, is_test_cfg) = view.eval_predicate(cursor, mode);
    let enabled = res != Some(false);
    if view.peek(*cursor).kind == TokenKind::Comma {
        *cursor += 1;
    }
    if !enabled {
        let mut pdepth = 1usize;
        while view.peek(*cursor).kind != TokenKind::Eof && pdepth > 0 {
            let kind = view.tokens[*cursor].kind;
            *cursor += 1;
            match kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth -= 1,
                _ => {}
            }
        }
    }
    (enabled, is_test_cfg)
}

/// Evaluates a `cfg!(...)` macro invocation starting at `!` through its closing delimiter.
pub(in crate::syntax) fn eval_cfg_macro_tokens(
    view: &CfgTokenView<'_>,
    cursor: &mut usize,
) -> (bool, u32) {
    let mut end_pos = view.peek(*cursor).span.end;
    if view.peek(*cursor).kind == TokenKind::Bang {
        *cursor += 1;
    }
    let open = view.peek(*cursor);
    let close_kind = match open.kind {
        TokenKind::LParen => TokenKind::RParen,
        TokenKind::LBracket => TokenKind::RBracket,
        TokenKind::LBrace => TokenKind::RBrace,
        _ => return (false, open.span.end),
    };
    *cursor += 1;
    let (res, _) = view.eval_predicate(cursor, CfgEvalMode::Strict);
    let mut depth = 1usize;
    while view.peek(*cursor).kind != TokenKind::Eof && depth > 0 {
        let tok = view.tokens[*cursor];
        *cursor += 1;
        end_pos = tok.span.end;
        if tok.kind == open.kind {
            depth += 1;
        } else if tok.kind == close_kind {
            depth -= 1;
        }
    }
    (res.unwrap_or(false), end_pos)
}

/// Top-level external `mod <name>;` declaration discovered in a Rust source file.
#[derive(Debug, Clone)]
pub struct ExternalModDecl {
    pub name: String,
    pub vis_prefix: String,
    pub path_override: Option<String>,
    pub cfg_disabled: bool,
    pub span_start: usize,
    pub span_end: usize,
}

fn skip_balanced_delims(tokens: &[Token], cursor: &mut usize) {
    let open = tokens.get(*cursor).map(|t| t.kind);
    let close = match open {
        Some(TokenKind::LParen) => TokenKind::RParen,
        Some(TokenKind::LBracket) => TokenKind::RBracket,
        Some(TokenKind::LBrace) => TokenKind::LBrace,
        _ => return,
    };
    let close = if close == TokenKind::LBrace { TokenKind::RBrace } else { close };
    let open = open.unwrap();
    *cursor += 1;
    let mut depth = 1usize;
    while *cursor < tokens.len() && depth > 0 {
        let kind = tokens[*cursor].kind;
        *cursor += 1;
        if kind == open {
            depth += 1;
        } else if kind == close {
            depth -= 1;
        } else if kind == TokenKind::Eof {
            break;
        }
    }
}

fn skip_non_mod_item(tokens: &[Token], cursor: &mut usize) {
    let mut paren = 0usize;
    let mut brack = 0usize;
    while *cursor < tokens.len() {
        let kind = tokens[*cursor].kind;
        *cursor += 1;
        match kind {
            TokenKind::Eof => break,
            TokenKind::LParen => paren += 1,
            TokenKind::RParen => paren = paren.saturating_sub(1),
            TokenKind::LBracket => brack += 1,
            TokenKind::RBracket => brack = brack.saturating_sub(1),
            TokenKind::LBrace if paren == 0 && brack == 0 => {
                *cursor -= 1;
                skip_balanced_delims(tokens, cursor);
                break;
            }
            TokenKind::Semi if paren == 0 && brack == 0 => break,
            _ => {}
        }
    }
}

/// Scans top-level items in `source` for external `mod <name>;` declarations,
/// evaluating `#[cfg(...)]`, `#[cfg_attr(..., path = "...")]`, and `#[path = "..."]`.
pub fn collect_external_mod_decls(source: &str, cfg_env: &CfgEnv) -> Vec<ExternalModDecl> {
    let tokens = crate::syntax::lexer::SwarLexer::tokenize(source);
    let empty_table = AstTable::default();
    let view = CfgTokenView {
        source,
        tokens: &tokens,
        token_lexemes: None,
        cfg_env,
        table: &empty_table,
    };
    let mut out = Vec::new();
    let mut cursor = 0usize;

    while cursor < tokens.len() && tokens[cursor].kind != TokenKind::Eof {
        if tokens[cursor].kind == TokenKind::Semi {
            cursor += 1;
            continue;
        }
        let mut decl_start: Option<usize> = None;
        let mut path_override: Option<String> = None;
        let mut cfg_disabled = false;

        while cursor < tokens.len() && tokens[cursor].kind == TokenKind::Hash {
            if tokens.get(cursor + 1).is_some_and(|t| t.kind == TokenKind::Bang) {
                cursor += 2;
                if tokens.get(cursor).is_some_and(|t| t.kind == TokenKind::LBracket) {
                    skip_balanced_delims(&tokens, &mut cursor);
                }
                decl_start = None;
                path_override = None;
                cfg_disabled = false;
                continue;
            }
            if decl_start.is_none() {
                decl_start = Some(tokens[cursor].span.start as usize);
            }
            cursor += 1;
            if tokens.get(cursor).is_none_or(|t| t.kind != TokenKind::LBracket) {
                continue;
            }
            let attr_end = {
                let mut probe = cursor;
                skip_balanced_delims(&tokens, &mut probe);
                probe
            };
            cursor += 1; // `[`
            if cursor < attr_end {
                let name = view.lex_at(cursor);
                if name == "path"
                    && cursor + 2 < attr_end
                    && tokens[cursor + 1].kind == TokenKind::Eq
                    && tokens[cursor + 2].kind == TokenKind::StrLit
                {
                    let val = crate::syntax::lexer::unescape_rust_str(
                        view.lex_at(cursor + 2),
                    );
                    path_override = Some(val);
                } else if name == "cfg" && tokens.get(cursor + 1).is_some_and(|t| t.kind == TokenKind::LParen) {
                    let mut pcur = cursor + 2;
                    let (res, _) = eval_cfg_attr_tokens(&view, &mut pcur, CfgEvalMode::Strict);
                    if res == Some(false) {
                        cfg_disabled = true;
                    }
                } else if name == "cfg_attr"
                    && tokens.get(cursor + 1).is_some_and(|t| t.kind == TokenKind::LParen)
                {
                    let mut pcur = cursor + 2;
                    let (enabled, _) = eval_cfg_attr_guard(&view, &mut pcur, CfgEvalMode::Strict);
                    if enabled
                        && pcur + 2 < attr_end
                        && view.lex_at(pcur) == "path"
                        && tokens[pcur + 1].kind == TokenKind::Eq
                        && tokens[pcur + 2].kind == TokenKind::StrLit
                    {
                        let val = crate::syntax::lexer::unescape_rust_str(
                            view.lex_at(pcur + 2),
                        );
                        path_override = Some(val);
                    }
                }
            }
            cursor = attr_end;
        }

        if cursor >= tokens.len() || tokens[cursor].kind == TokenKind::Eof {
            break;
        }

        let vis_start = tokens[cursor].span.start as usize;
        let mut vis_end = vis_start;
        if tokens[cursor].kind == TokenKind::KwPub {
            vis_end = tokens[cursor].span.end as usize;
            cursor += 1;
            if tokens.get(cursor).is_some_and(|t| t.kind == TokenKind::LParen) {
                skip_balanced_delims(&tokens, &mut cursor);
                vis_end = tokens[cursor.saturating_sub(1)].span.end as usize;
            }
        }

        if tokens.get(cursor).is_some_and(|t| t.kind == TokenKind::KwMod)
            && tokens.get(cursor + 1).is_some_and(|t| t.kind == TokenKind::Ident)
            && tokens.get(cursor + 2).is_some_and(|t| t.kind == TokenKind::Semi)
        {
            let name = view.lex_at(cursor + 1).to_string();
            let span_start = decl_start.unwrap_or(vis_start);
            let span_end = tokens[cursor + 2].span.end as usize;
            let vis_prefix = source[vis_start..vis_end].trim().to_string();
            out.push(ExternalModDecl {
                name,
                vis_prefix,
                path_override,
                cfg_disabled,
                span_start,
                span_end,
            });
            cursor += 3;
            continue;
        }

        skip_non_mod_item(&tokens, &mut cursor);
    }

    out
}
