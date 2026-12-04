//! Attribute (`#[repr]`, `#[cfg]`, `#[inline]`, `#[lang]`) and visibility parsing
//! for `rux::syntax`.

use crate::core::cold_meta::{
    ColdLintLevel, CrateAttrOp, InlineHint, LangItem, LintAttrEntry, ProcMacroKind, ProcMacroMeta,
    TestAttrMeta,
};
use crate::core::ext_meta::{ExternLinkLib, LinkLibKind};
use crate::core::layout::{ReprInt, ReprKind, ReprSpec, ReprTarget};
use crate::core::{Span, SymbolId};
use crate::syntax::crate_cfg::{
    eval_cfg_attr_guard, eval_cfg_attr_tokens, CfgEvalMode, CfgTokenView,
};
use crate::syntax::lexer::TokenKind;
use crate::syntax::parser::state::{ParseError, ParsedAttrFlags, PodParser};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn skip_prescan_item(&mut self) {
        let mut brace = 0usize;
        let mut brack = 0usize;
        let mut paren = 0usize;
        while !self.is_eof() {
            match self.advance().kind {
                TokenKind::LBrace => brace += 1,
                TokenKind::RBrace => {
                    brace = brace.saturating_sub(1);
                    if brace == 0 && brack == 0 && paren == 0 {
                        break;
                    }
                }
                TokenKind::LBracket => brack += 1,
                TokenKind::RBracket => brack = brack.saturating_sub(1),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                TokenKind::Semi if brace == 0 && brack == 0 && paren == 0 => break,
                _ => {}
            }
        }
    }

    pub(in crate::syntax) fn skip_visibility(&mut self) {
        if self.peek().kind == TokenKind::KwPub {
            self.advance();
            if self.peek().kind == TokenKind::LParen {
                self.advance();
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    self.advance();
                }
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                }
            }
        }
    }

    fn strip_attr_quotes(raw: &str) -> &str {
        raw.trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw)
    }

    fn skip_balanced_parens(&mut self) {
        if self.peek().kind != TokenKind::LParen {
            return;
        }
        self.advance();
        let mut pdepth = 1usize;
        while !self.is_eof() && pdepth > 0 {
            match self.advance().kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth -= 1,
                _ => {}
            }
        }
    }

    #[inline]
    fn cfg_eval_mode(&self) -> CfgEvalMode {
        if self.has_explicit_cfg_env {
            CfgEvalMode::Strict
        } else {
            CfgEvalMode::AttrDualTest
        }
    }

    fn eval_cfg_predicate(&mut self) -> (Option<bool>, bool) {
        let mode = self.cfg_eval_mode();
        let view = CfgTokenView {
            source: self.source,
            tokens: &self.tokens,
            token_lexemes: self.token_lexemes.as_deref(),
            cfg_env: &self.cfg_env,
            table: &self.table,
        };
        let mut cursor = self.cursor;
        let out = eval_cfg_attr_tokens(&view, &mut cursor, mode);
        self.cursor = cursor;
        out
    }

    fn parse_str_attr_value(&mut self) -> Option<String> {
        if self.peek().kind != TokenKind::Eq {
            return None;
        }
        self.advance();
        if self.peek().kind == TokenKind::StrLit {
            let (_, vidx) = self.advance_idx();
            return Some(Self::strip_attr_quotes(self.lex_at(vidx)).to_string());
        }
        if !self.is_eof() && self.peek().kind != TokenKind::RBracket {
            self.advance();
        }
        None
    }

    fn parse_link_attr_args(&mut self, attr_span: Span, flags: &mut ParsedAttrFlags) {
        self.expect(TokenKind::LParen, "`(`");
        let mut lib_name: Option<String> = None;
        let mut kind = LinkLibKind::Dylib;
        let mut modifiers = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            let (ktok, kidx) = self.advance_idx();
            if ktok.kind != TokenKind::Ident {
                continue;
            }
            let key = self.lex_at(kidx).to_string();
            let Some(val) = self.parse_str_attr_value() else {
                continue;
            };
            match key.as_str() {
                "name" => lib_name = Some(val),
                "kind" => match LinkLibKind::parse(&val) {
                    Some(k) => kind = k,
                    None => self.errors.push(ParseError {
                        message: format!("Unsupported `#[link(kind = \"{}\")]` value", val),
                        span: ktok.span,
                    }),
                },
                "modifiers" => modifiers.push(val),
                _ => {}
            }
        }
        if self.peek().kind == TokenKind::RParen {
            self.advance();
        }
        if let Some(name) = lib_name {
            flags.link_libs.push(ExternLinkLib {
                name,
                kind,
                modifiers,
            });
        } else {
            self.errors.push(ParseError {
                message: "`#[link(...)]` attribute requires `name = \"...\"`".to_string(),
                span: attr_span,
            });
        }
    }

    fn parse_inner_attr_item(&mut self, lx: &str) {
        match lx {
            "no_std" => self.table.cold.apply_crate_attr(CrateAttrOp::NoStd(true)),
            "no_main" => self.table.cold.apply_crate_attr(CrateAttrOp::NoMain(true)),
            "feature" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let mut pdepth = 1usize;
                while !self.is_eof() && pdepth > 0 {
                    let (t, tidx) = self.advance_idx();
                    match t.kind {
                        TokenKind::LParen => pdepth += 1,
                        TokenKind::RParen => pdepth -= 1,
                        TokenKind::Ident if pdepth == 1 => {
                            let feat = self.lex_at(tidx).to_string();
                            self.table.cold.apply_crate_attr(CrateAttrOp::Feature(feat));
                        }
                        _ => {}
                    }
                }
            }
            "allow" | "warn" | "deny" | "forbid" if self.peek().kind == TokenKind::LParen => {
                if let Some(lvl) = Self::parse_lint_level_kw(lx) {
                    let mut entries = Vec::new();
                    self.parse_lint_arg_list(lvl, &mut entries);
                    for entry in entries {
                        self.table.cold.apply_crate_attr(CrateAttrOp::Lint(entry));
                    }
                }
            }
            _ => {
                if self.peek().kind == TokenKind::LParen {
                    self.skip_balanced_parens();
                } else if self.peek().kind == TokenKind::Eq {
                    self.advance();
                    if !self.is_eof() && self.peek().kind != TokenKind::RBracket {
                        self.advance();
                    }
                }
            }
        }
    }

    fn parse_lint_level_kw(kw: &str) -> Option<ColdLintLevel> {
        match kw {
            "allow" => Some(ColdLintLevel::Allow),
            "warn" => Some(ColdLintLevel::Warn),
            "deny" => Some(ColdLintLevel::Deny),
            "forbid" => Some(ColdLintLevel::Forbid),
            _ => None,
        }
    }

    fn parse_lint_arg_list(&mut self, level: ColdLintLevel, out: &mut Vec<LintAttrEntry>) {
        self.advance(); // `(`
        let mut cur = String::new();
        let mut pdepth = 1usize;
        while !self.is_eof() && pdepth > 0 {
            let (t, tidx) = self.advance_idx();
            match t.kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => {
                    pdepth -= 1;
                    if pdepth == 0 && !cur.is_empty() {
                        out.push(LintAttrEntry { level, lint: std::mem::take(&mut cur) });
                    }
                }
                TokenKind::Comma if pdepth == 1 => {
                    if !cur.is_empty() {
                        out.push(LintAttrEntry { level, lint: std::mem::take(&mut cur) });
                    }
                }
                TokenKind::Ident | TokenKind::ColonColon | TokenKind::Minus if pdepth == 1 => {
                    cur.push_str(self.lex_at(tidx));
                }
                _ => {}
            }
        }
    }

    pub(in crate::syntax) fn collect_lint_attrs_from_range(
        &self,
        start_cursor: usize,
        end_cursor: usize,
        out: &mut Vec<LintAttrEntry>,
    ) {
        if start_cursor + 2 >= end_cursor || self.tokens[start_cursor + 1].kind == TokenKind::Bang {
            return;
        }
        let mut i = start_cursor + 1;
        if self.tokens[i].kind != TokenKind::LBracket {
            return;
        }
        i += 1;
        let limit = end_cursor.min(self.tokens.len());
        while i < limit && self.tokens[i].kind != TokenKind::RBracket {
            if self.tokens[i].kind != TokenKind::Ident {
                i += 1;
                continue;
            }
            let kw = self.lex_at(i);
            let Some(level) = Self::parse_lint_level_kw(kw) else {
                i += 1;
                continue;
            };
            i += 1;
            if i >= limit || self.tokens[i].kind != TokenKind::LParen {
                continue;
            }
            i += 1;
            let mut cur = String::new();
            let mut depth = 1usize;
            while i < limit && depth > 0 {
                match self.tokens[i].kind {
                    TokenKind::LParen => depth += 1,
                    TokenKind::RParen => {
                        depth -= 1;
                        if depth == 0 && !cur.is_empty() {
                            out.push(LintAttrEntry { level, lint: std::mem::take(&mut cur) });
                        }
                    }
                    TokenKind::Comma if depth == 1 => {
                        if !cur.is_empty() {
                            out.push(LintAttrEntry { level, lint: std::mem::take(&mut cur) });
                        }
                    }
                    TokenKind::Ident | TokenKind::ColonColon | TokenKind::Minus if depth == 1 => {
                        cur.push_str(self.lex_at(i));
                    }
                    _ => {}
                }
                i += 1;
            }
        }
    }

    fn decode_attr_str_lit(raw: &str) -> String {
        let inner = raw
            .trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw);
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('0') => out.push('\0'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    pub(in crate::syntax) fn collect_test_attr_meta_from_range(
        &self,
        start_cursor: usize,
        end_cursor: usize,
        flag_is_test: bool,
        out: &mut TestAttrMeta,
    ) {
        if flag_is_test {
            out.is_test = true;
        }
        if start_cursor + 2 >= end_cursor || self.tokens[start_cursor + 1].kind == TokenKind::Bang {
            return;
        }
        let mut i = start_cursor + 1;
        if self.tokens[i].kind != TokenKind::LBracket {
            return;
        }
        i += 1;
        let limit = end_cursor.min(self.tokens.len());
        while i < limit && self.tokens[i].kind != TokenKind::RBracket {
            if self.tokens[i].kind == TokenKind::Comma {
                i += 1;
                continue;
            }
            let mut last_ident: Option<String> = None;
            while i < limit && self.tokens[i].kind == TokenKind::Ident {
                last_ident = Some(self.lex_at(i).to_string());
                i += 1;
                if i < limit && self.tokens[i].kind == TokenKind::ColonColon {
                    i += 1;
                } else {
                    break;
                }
            }
            let Some(attr_name) = last_ident else {
                i += 1;
                continue;
            };
            match attr_name.as_str() {
                "test" => out.is_test = true,
                "ignore" => {
                    out.is_ignore = true;
                    if i + 1 < limit
                        && self.tokens[i].kind == TokenKind::Eq
                        && self.tokens[i + 1].kind == TokenKind::StrLit
                    {
                        out.ignore_reason = Some(Self::decode_attr_str_lit(self.lex_at(i + 1)));
                        i += 2;
                    }
                }
                "should_panic" => {
                    out.should_panic = true;
                    if i < limit && self.tokens[i].kind == TokenKind::LParen {
                        i += 1;
                        let mut depth = 1usize;
                        while i < limit && depth > 0 {
                            match self.tokens[i].kind {
                                TokenKind::LParen => {
                                    depth += 1;
                                    i += 1;
                                }
                                TokenKind::RParen => {
                                    depth -= 1;
                                    i += 1;
                                }
                                TokenKind::Ident
                                    if depth == 1
                                        && self.lex_at(i) == "expected"
                                        && i + 2 < limit
                                        && self.tokens[i + 1].kind == TokenKind::Eq
                                        && self.tokens[i + 2].kind == TokenKind::StrLit =>
                                {
                                    out.expected_panic =
                                        Some(Self::decode_attr_str_lit(self.lex_at(i + 2)));
                                    i += 3;
                                }
                                TokenKind::StrLit if depth == 1 && out.expected_panic.is_none() => {
                                    out.expected_panic =
                                        Some(Self::decode_attr_str_lit(self.lex_at(i)));
                                    i += 1;
                                }
                                _ => i += 1,
                            }
                        }
                    }
                }
                _ => {
                    if i < limit && self.tokens[i].kind == TokenKind::LParen {
                        i += 1;
                        let mut depth = 1usize;
                        while i < limit && depth > 0 {
                            match self.tokens[i].kind {
                                TokenKind::LParen => depth += 1,
                                TokenKind::RParen => depth -= 1,
                                _ => {}
                            }
                            i += 1;
                        }
                    } else if i < limit && self.tokens[i].kind == TokenKind::Eq {
                        i += 1;
                        if i < limit && self.tokens[i].kind != TokenKind::RBracket {
                            i += 1;
                        }
                    }
                }
            }
        }
    }

    fn parse_outer_attr_item(
        &mut self,
        lx: &str,
        span: Span,
        flags: &mut ParsedAttrFlags,
    ) {
        match lx {
            "repr" if self.peek().kind == TokenKind::LParen => {
                if let Some(spec) = self.parse_repr_attr_args(span) {
                    match flags.repr {
                        Some(ref mut existing) => {
                            if let Err(msg) = existing.merge(spec) {
                                self.errors.push(ParseError { message: msg, span });
                            }
                        }
                        None => flags.repr = Some(spec),
                    }
                }
            }
            "derive" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let mut pdepth = 1usize;
                while !self.is_eof() && pdepth > 0 {
                    let (t, tidx) = self.advance_idx();
                    match t.kind {
                        TokenKind::LParen => pdepth += 1,
                        TokenKind::RParen => pdepth -= 1,
                        TokenKind::Ident if pdepth == 1 && self.lex_at(tidx) == "Copy" => {
                            flags.derive_copy = true;
                        }
                        _ => {}
                    }
                }
            }
            "cfg" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let (res, is_test_cfg) = self.eval_cfg_predicate();
                if res == Some(false) {
                    flags.cfg_disabled = true;
                } else if is_test_cfg {
                    flags.is_cfg_test = true;
                }
            }
            "cfg_attr" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let mode = self.cfg_eval_mode();
                let (enabled, is_test_cfg) = {
                    let view = CfgTokenView {
                        source: self.source,
                        tokens: &self.tokens,
                        token_lexemes: self.token_lexemes.as_deref(),
                        cfg_env: &self.cfg_env,
                        table: &self.table,
                    };
                    let mut cursor = self.cursor;
                    let out = eval_cfg_attr_guard(&view, &mut cursor, mode);
                    self.cursor = cursor;
                    out
                };
                if is_test_cfg {
                    flags.is_cfg_test = true;
                }
                if enabled {
                    while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                            continue;
                        }
                        let (ntok, nidx) = self.advance_idx();
                        if ntok.kind == TokenKind::Ident {
                            let nested = self.lex_at(nidx).to_string();
                            self.parse_outer_attr_item(&nested, ntok.span, flags);
                        }
                    }
                    if self.peek().kind == TokenKind::RParen {
                        self.advance();
                    }
                }
            }
            "no_mangle" => flags.no_mangle = true,
            "path" if self.peek().kind == TokenKind::Eq => {
                if let Some(val) = self.parse_str_attr_value() {
                    flags.mod_path = Some(val);
                }
            }
            "export_name" if self.peek().kind == TokenKind::Eq => {
                if let Some(val) = self.parse_str_attr_value() {
                    flags.export_name = Some(val);
                }
            }
            "link_name" if self.peek().kind == TokenKind::Eq => {
                if let Some(val) = self.parse_str_attr_value() {
                    flags.link_name = Some(val);
                }
            }
            "link_section" if self.peek().kind == TokenKind::Eq => {
                if let Some(val) = self.parse_str_attr_value() {
                    flags.link_section = Some(val);
                }
            }
            "link" if self.peek().kind == TokenKind::LParen => {
                self.parse_link_attr_args(span, flags);
            }
            "inline" => {
                if self.peek().kind == TokenKind::LParen {
                    self.advance();
                    let mut pdepth = 1usize;
                    let mut hint = InlineHint::Always;
                    while !self.is_eof() && pdepth > 0 {
                        let (t, tidx) = self.advance_idx();
                        match t.kind {
                            TokenKind::LParen => pdepth += 1,
                            TokenKind::RParen => pdepth -= 1,
                            TokenKind::Ident if pdepth == 1 => {
                                if self.lex_at(tidx) == "never" {
                                    hint = InlineHint::Never;
                                } else if self.lex_at(tidx) == "always" {
                                    hint = InlineHint::Always;
                                }
                            }
                            _ => {}
                        }
                    }
                    flags.inline_hint = hint;
                } else {
                    flags.inline_hint = InlineHint::Always;
                }
            }
            "cold" => flags.is_cold = true,
            "rustc_intrinsic" => flags.is_intrinsic = true,
            "lang" if self.peek().kind == TokenKind::Eq => {
                self.advance();
                if self.peek().kind == TokenKind::StrLit {
                    let (_, vidx) = self.advance_idx();
                    let val = Self::strip_attr_quotes(self.lex_at(vidx));
                    flags.lang_item = LangItem::parse(val);
                }
            }
            "test" => flags.is_test = true,
            "proc_macro" => flags.proc_macro_kind = Some(ProcMacroKind::Function),
            "proc_macro_attribute" => flags.proc_macro_kind = Some(ProcMacroKind::Attribute),
            "proc_macro_derive" if self.peek().kind == TokenKind::LParen => {
                self.parse_proc_macro_derive_args(flags);
            }
            _ => {
                if self.peek().kind == TokenKind::LParen {
                    self.skip_balanced_parens();
                } else if self.peek().kind == TokenKind::Eq {
                    self.advance();
                    if !self.is_eof() && self.peek().kind != TokenKind::RBracket {
                        self.advance();
                    }
                }
            }
        }
    }

    /// Parses `#[...]` or `#![...]` attributes and extracts Wave A2/A5 crate and item flags.
    pub(in crate::syntax) fn parse_attribute_flags(&mut self) -> ParsedAttrFlags {
        self.advance(); // `#`
        let is_inner = if self.peek().kind == TokenKind::Bang {
            self.advance();
            true
        } else {
            false
        };
        let mut flags = ParsedAttrFlags::default();
        if self.peek().kind != TokenKind::LBracket {
            return flags;
        }
        self.advance(); // `[`
        while !self.is_eof() && self.peek().kind != TokenKind::RBracket {
            let (tok, tok_idx) = self.advance_idx();
            match tok.kind {
                TokenKind::Comma => continue,
                TokenKind::LBracket => {
                    let mut bdepth = 1usize;
                    while !self.is_eof() && bdepth > 0 {
                        match self.advance().kind {
                            TokenKind::LBracket => bdepth += 1,
                            TokenKind::RBracket => bdepth -= 1,
                            _ => {}
                        }
                    }
                }
                TokenKind::LParen => {
                    let mut pdepth = 1usize;
                    while !self.is_eof() && pdepth > 0 {
                        match self.advance().kind {
                            TokenKind::LParen => pdepth += 1,
                            TokenKind::RParen => pdepth -= 1,
                            _ => {}
                        }
                    }
                }
                TokenKind::Ident => {
                    let lx = self.lex_at(tok_idx).to_string();
                    if is_inner {
                        self.parse_inner_attr_item(&lx);
                    } else {
                        self.parse_outer_attr_item(&lx, tok.span, &mut flags);
                    }
                }
                _ => {}
            }
        }
        if self.peek().kind == TokenKind::RBracket {
            self.advance();
        }
        if is_inner {
            ParsedAttrFlags::default()
        } else {
            flags
        }
    }

    fn parse_proc_macro_derive_args(&mut self, flags: &mut ParsedAttrFlags) {
        self.advance(); // `(`
        flags.proc_macro_kind = Some(ProcMacroKind::Derive);
        let mut pdepth = 1usize;
        while !self.is_eof() && pdepth > 0 {
            let (t, tidx) = self.advance_idx();
            match t.kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth -= 1,
                TokenKind::Ident if pdepth == 1 => {
                    let ident = self.lex_at(tidx).to_string();
                    if ident == "attributes" && self.peek().kind == TokenKind::LParen {
                        self.advance(); // `(`
                        let mut adepth = 1usize;
                        while !self.is_eof() && adepth > 0 {
                            let (at, aidx) = self.advance_idx();
                            match at.kind {
                                TokenKind::LParen => adepth += 1,
                                TokenKind::RParen => adepth -= 1,
                                TokenKind::Ident if adepth == 1 => {
                                    let attr_name = self.lex_at(aidx).to_string();
                                    if !flags.proc_macro_helper_attrs.contains(&attr_name) {
                                        flags.proc_macro_helper_attrs.push(attr_name);
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if flags.proc_macro_derive_name.is_none() {
                        flags.proc_macro_derive_name = Some(ident);
                    }
                }
                _ => {}
            }
        }
    }

    fn parse_repr_attr_args(&mut self, attr_span: Span) -> Option<ReprSpec> {
        self.expect(TokenKind::LParen, "`(`");
        let mut spec = ReprSpec::of(ReprKind::Rust);
        let mut saw_any = false;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            let (item_tok, item_idx) = self.advance_idx();
            let item_lex = self.lex_at(item_idx).to_string();
            saw_any = true;
            let mut part = ReprSpec::of(ReprKind::Rust);
            match item_lex.as_str() {
                "C" => part.kind = ReprKind::C,
                "Rust" => part.kind = ReprKind::Rust,
                "transparent" => part.kind = ReprKind::Transparent,
                "packed" => {
                    if self.peek().kind == TokenKind::LParen {
                        self.advance();
                        let val = self.parse_repr_align_number(item_tok.span);
                        self.expect(TokenKind::RParen, "`)`");
                        part.packed = Some(val);
                    } else {
                        part.packed = Some(1);
                    }
                }
                "align" => {
                    if self.peek().kind == TokenKind::LParen {
                        self.advance();
                        let val = self.parse_repr_align_number(item_tok.span);
                        self.expect(TokenKind::RParen, "`)`");
                        part.align = Some(val);
                    } else {
                        self.errors.push(ParseError {
                            message: "invalid `repr(align)` attribute: expected alignment argument".to_string(),
                            span: item_tok.span,
                        });
                    }
                }
                other => {
                    if let Some(ir) = ReprInt::parse(other) {
                        part.int_repr = Some(ir);
                    } else {
                        self.errors.push(ParseError {
                            message: format!("unrecognized representation hint `{}`", other),
                            span: item_tok.span,
                        });
                        if self.peek().kind == TokenKind::LParen {
                            self.advance();
                            let mut pdepth = 1usize;
                            while !self.is_eof() && pdepth > 0 {
                                match self.advance().kind {
                                    TokenKind::LParen => pdepth += 1,
                                    TokenKind::RParen => pdepth -= 1,
                                    _ => {}
                                }
                            }
                        }
                        continue;
                    }
                }
            }
            if let Err(msg) = spec.merge(part) {
                self.errors.push(ParseError {
                    message: msg,
                    span: item_tok.span,
                });
            }
        }
        if self.peek().kind == TokenKind::RParen {
            self.advance();
        }
        if !saw_any {
            self.errors.push(ParseError {
                message: "empty `#[repr()]` attribute".to_string(),
                span: attr_span,
            });
            return None;
        }
        if let Err(msg) = spec.validate_for(ReprTarget::Generic) {
            self.errors.push(ParseError {
                message: msg,
                span: attr_span,
            });
        }
        Some(spec)
    }

    fn parse_repr_align_number(&mut self, fallback_span: Span) -> u32 {
        let tok = self.peek();
        match tok.kind {
            TokenKind::IntLit(v) | TokenKind::TypedIntLit(v, _) if v >= 0 => {
                self.advance();
                v as u32
            }
            TokenKind::Int64Lit(v, _) if v <= u32::MAX as u64 => {
                self.advance();
                v as u32
            }
            _ => {
                self.advance();
                self.errors.push(ParseError {
                    message: "expected positive integer alignment inside `#[repr(...)]`".to_string(),
                    span: if tok.span.start < tok.span.end { tok.span } else { fallback_span },
                });
                0
            }
        }
    }

    pub(in crate::syntax) fn register_proc_macro_fn(
        &mut self,
        attrs: &ParsedAttrFlags,
        fn_name: SymbolId,
        fn_idx: usize,
        span: Span,
    ) {
        let Some(kind) = attrs.proc_macro_kind else {
            return;
        };
        let macro_name_str = match kind {
            ProcMacroKind::Derive => attrs
                .proc_macro_derive_name
                .clone()
                .unwrap_or_else(|| {
                    let full = self.table.symbols.resolve(fn_name);
                    full.rsplit("::").next().unwrap_or(full).to_string()
                }),
            ProcMacroKind::Function | ProcMacroKind::Attribute => {
                let full = self.table.symbols.resolve(fn_name);
                full.rsplit("::").next().unwrap_or(full).to_string()
            }
        };
        let macro_name = self.table.symbols.intern(&macro_name_str);
        let helper_attrs: Vec<SymbolId> = attrs
            .proc_macro_helper_attrs
            .iter()
            .map(|h| self.table.symbols.intern(h))
            .collect();
        self.table.cold.push_proc_macro(ProcMacroMeta {
            kind,
            macro_name,
            fn_name,
            fn_idx: Some(fn_idx as u32),
            helper_attrs,
            span,
        });
        let mut sig = self.table.signature("", Some(&self.table.functions[fn_idx]));
        sig.set_proc_macro(true);
        debug_assert!(sig.is_proc_macro());
    }
}
