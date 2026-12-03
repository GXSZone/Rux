//! Attribute (`#[repr]`, `#[cfg]`, `#[inline]`, `#[lang]`) and visibility parsing
//! for `rux::syntax`.

use crate::core::cold_meta::{CrateAttrOp, CrateAttrQuery};
use crate::core::cold_meta::{InlineHint, LangItem};
use crate::core::layout::{ReprInt, ReprKind, ReprSpec, ReprTarget};
use crate::core::Span;
use crate::syntax::lexer::TokenKind;
use crate::syntax::parser::state::{ParseError, ParsedAttrFlags, PodParser};

impl<'a> PodParser<'a> {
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

    fn eval_cfg_predicate(&mut self) -> (Option<bool>, bool) {
        let (tok, tok_idx) = self.advance_idx();
        let key = self.lex_at(tok_idx).to_string();
        if tok.kind != TokenKind::Ident {
            return (Some(false), false);
        }
        match key.as_str() {
            "all" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let mut has_unknown_test = false;
                let mut disabled = false;
                let mut saw_test = false;
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        continue;
                    }
                    let (res, is_t) = self.eval_cfg_predicate();
                    saw_test |= is_t;
                    match res {
                        Some(false) => disabled = true,
                        None => has_unknown_test = true,
                        Some(true) => {}
                    }
                }
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                }
                if disabled {
                    (Some(false), false)
                } else if has_unknown_test {
                    (None, saw_test)
                } else {
                    (Some(true), false)
                }
            }
            "any" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let mut enabled = false;
                let mut has_unknown_test = false;
                let mut saw_test = false;
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        continue;
                    }
                    let (res, is_t) = self.eval_cfg_predicate();
                    saw_test |= is_t;
                    match res {
                        Some(true) => enabled = true,
                        None => has_unknown_test = true,
                        Some(false) => {}
                    }
                }
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                }
                if enabled {
                    (Some(true), false)
                } else if has_unknown_test {
                    (None, saw_test)
                } else {
                    (Some(false), false)
                }
            }
            "not" if self.peek().kind == TokenKind::LParen => {
                self.advance();
                let (inner, _) = if self.peek().kind != TokenKind::RParen {
                    self.eval_cfg_predicate()
                } else {
                    (Some(false), false)
                };
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    self.advance();
                }
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                }
                match inner {
                    Some(b) => (Some(!b), false),
                    None => (None, false),
                }
            }
            "test" => (None, true),
            "true" => (Some(true), false),
            "false" => (Some(false), false),
            "windows" => (Some(cfg!(windows)), false),
            "unix" => (Some(cfg!(unix)), false),
            "linux" => (Some(std::env::consts::OS == "linux"), false),
            "macos" => (Some(std::env::consts::OS == "macos"), false),
            "debug_assertions" => (Some(cfg!(debug_assertions)), false),
            _ => {
                if self.peek().kind == TokenKind::Eq {
                    self.advance();
                    let (vtok, vidx) = self.advance_idx();
                    let val = if vtok.kind == TokenKind::StrLit {
                        Self::strip_attr_quotes(self.lex_at(vidx)).to_string()
                    } else {
                        self.lex_at(vidx).to_string()
                    };
                    let matched = match key.as_str() {
                        "target_arch" => val == std::env::consts::ARCH,
                        "target_os" => val == std::env::consts::OS,
                        "target_family" => val == std::env::consts::FAMILY,
                        "target_pointer_width" => {
                            let pw = if cfg!(target_pointer_width = "64") {
                                "64"
                            } else {
                                "32"
                            };
                            val == pw
                        }
                        "target_endian" => {
                            let ed = if cfg!(target_endian = "little") {
                                "little"
                            } else {
                                "big"
                            };
                            val == ed
                        }
                        "feature" => self.table.cold.query_crate_attr(CrateAttrQuery::Feature(&val)),
                        _ => false,
                    };
                    (Some(matched), false)
                } else {
                    self.skip_balanced_parens();
                    (Some(false), false)
                }
            }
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
                let mut pdepth = 1usize;
                while !self.is_eof() && pdepth > 0 {
                    match self.advance().kind {
                        TokenKind::LParen => pdepth += 1,
                        TokenKind::RParen => pdepth -= 1,
                        _ => {}
                    }
                }
                if res == Some(false) {
                    flags.cfg_disabled = true;
                } else if is_test_cfg {
                    flags.is_cfg_test = true;
                }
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
}
