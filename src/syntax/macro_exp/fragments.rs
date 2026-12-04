//! Fragment specifier parsers for all 13 Rust `macro_rules!` fragment kinds.
//!
//! Recognizes `ident`, `path`, `ty`, `expr`, `stmt`, `pat`, `block`, `item`,
//! `literal`, `tt`, `meta`, `vis`, and `lifetime` over nested `TokenStream`s
//! without modifying `TokenStream` ownership or losing source spans.

#![cfg_attr(not(test), allow(dead_code))]

use super::tt::{is_ident_leaf, is_lifetime_lexeme, DelimKind, TokenStream, TokenTree};
use crate::syntax::lexer::{Token, TokenKind};

/// All 13 standard Rust `macro_rules!` fragment specifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FragmentKind {
    Ident,
    Path,
    Ty,
    Expr,
    Stmt,
    Pat,
    Block,
    Item,
    Literal,
    Tt,
    Meta,
    Vis,
    Lifetime,
}

impl FragmentKind {
    /// Parses a fragment specifier name following `$var:`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "ident" => Some(Self::Ident),
            "path" => Some(Self::Path),
            "ty" => Some(Self::Ty),
            "expr" => Some(Self::Expr),
            "stmt" => Some(Self::Stmt),
            "pat" => Some(Self::Pat),
            "block" => Some(Self::Block),
            "item" => Some(Self::Item),
            "literal" => Some(Self::Literal),
            "tt" => Some(Self::Tt),
            "meta" => Some(Self::Meta),
            "vis" => Some(Self::Vis),
            "lifetime" => Some(Self::Lifetime),
            _ => None,
        }
    }

    /// Returns the canonical specifier keyword.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ident => "ident",
            Self::Path => "path",
            Self::Ty => "ty",
            Self::Expr => "expr",
            Self::Stmt => "stmt",
            Self::Pat => "pat",
            Self::Block => "block",
            Self::Item => "item",
            Self::Literal => "literal",
            Self::Tt => "tt",
            Self::Meta => "meta",
            Self::Vis => "vis",
            Self::Lifetime => "lifetime",
        }
    }
}

/// Returns candidate exclusive end indices in `stream` starting at `pos` for `kind`.
pub fn match_fragment_candidates(stream: &TokenStream, pos: usize, kind: FragmentKind) -> Vec<usize> {
    let mut cursor = Cursor::new(stream, pos);
    cursor.match_candidates(kind)
}

struct Cursor<'a> {
    stream: &'a TokenStream,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(stream: &'a TokenStream, pos: usize) -> Self {
        Self { stream, pos }
    }

    fn match_candidates(&mut self, kind: FragmentKind) -> Vec<usize> {
        if kind == FragmentKind::Pat {
            return self.parse_pat_candidates();
        }
        let ok = match kind {
            FragmentKind::Ident => self.parse_ident(),
            FragmentKind::Lifetime => self.parse_lifetime(),
            FragmentKind::Literal => self.parse_literal(),
            FragmentKind::Tt => self.parse_tt(),
            FragmentKind::Block => self.parse_block(),
            FragmentKind::Vis => self.parse_vis(),
            FragmentKind::Path => self.parse_path(),
            FragmentKind::Ty => self.parse_ty(),
            FragmentKind::Meta => self.parse_meta(),
            FragmentKind::Expr => self.parse_expr(true),
            FragmentKind::Stmt => self.parse_stmt(),
            FragmentKind::Item => self.parse_item(),
            FragmentKind::Pat => unreachable!(),
        };
        if ok {
            vec![self.pos]
        } else {
            Vec::new()
        }
    }

    fn peek(&self) -> Option<&'a TokenTree> {
        self.stream.get(self.pos)
    }

    fn peek_lex(&self) -> &'a str {
        self.stream.lexeme_at(self.pos).unwrap_or("")
    }

    fn peek_kind(&self) -> Option<TokenKind> {
        match self.peek() {
            Some(TokenTree::Leaf(tok, _)) => Some(tok.kind),
            _ => None,
        }
    }

    fn peek_n(&self, offset: usize) -> Option<(&'a TokenTree, &'a str)> {
        let idx = self.pos + offset;
        Some((
            self.stream.get(idx)?,
            self.stream.lexeme_at(idx).unwrap_or(""),
        ))
    }

    fn advance(&mut self) -> Option<&'a TokenTree> {
        let t = self.stream.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn eat_kind(&mut self, kind: TokenKind) -> bool {
        if self.peek_kind() == Some(kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_lex(&mut self, lex: &str) -> bool {
        if matches!(self.peek(), Some(TokenTree::Leaf(_, _))) && self.peek_lex() == lex {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_delim(&mut self, delim: DelimKind) -> bool {
        if matches!(
            self.peek(),
            Some(TokenTree::Delimited { delim: d, .. }) if *d == delim
        ) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_any_delim(&mut self) -> bool {
        self.eat_delim(DelimKind::Paren)
            || self.eat_delim(DelimKind::Bracket)
            || self.eat_delim(DelimKind::Brace)
    }

    fn parse_ident(&mut self) -> bool {
        let Some(TokenTree::Leaf(tok, _)) = self.peek() else {
            return false;
        };
        if is_ident_leaf(*tok, self.peek_lex()) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn parse_path_segment_ident(&mut self) -> bool {
        let Some(TokenTree::Leaf(tok, _)) = self.peek() else {
            return false;
        };
        let lex = self.peek_lex();
        if is_ident_leaf(*tok, lex) || matches!(lex, "self" | "super" | "crate" | "Self") {
            self.advance();
            true
        } else {
            false
        }
    }

    fn parse_lifetime(&mut self) -> bool {
        if matches!(self.peek(), Some(TokenTree::Leaf(_, _)))
            && is_lifetime_lexeme(self.peek_lex())
        {
            self.advance();
            true
        } else {
            false
        }
    }

    fn parse_literal(&mut self) -> bool {
        let save = self.pos;
        if self.eat_kind(TokenKind::Minus) {
            if matches!(
                self.peek_kind(),
                Some(
                    TokenKind::IntLit(_)
                        | TokenKind::TypedIntLit(_, _)
                        | TokenKind::Int64Lit(_, _)
                        | TokenKind::FloatLit(_, _)
                )
            ) && !is_lifetime_lexeme(self.peek_lex())
            {
                self.advance();
                return true;
            }
            self.pos = save;
            return false;
        }
        match self.peek_kind() {
            Some(
                TokenKind::IntLit(_)
                | TokenKind::TypedIntLit(_, _)
                | TokenKind::Int64Lit(_, _)
                | TokenKind::FloatLit(_, _)
                | TokenKind::StrLit
                | TokenKind::ByteStrLit
                | TokenKind::KwTrue
                | TokenKind::KwFalse,
            ) => {
                if is_lifetime_lexeme(self.peek_lex()) {
                    return false;
                }
                self.advance();
                true
            }
            _ => false,
        }
    }

    fn parse_tt(&mut self) -> bool {
        self.advance().is_some()
    }

    fn parse_block(&mut self) -> bool {
        self.eat_delim(DelimKind::Brace)
    }

    fn parse_vis(&mut self) -> bool {
        if self.eat_kind(TokenKind::KwPub) {
            let _ = self.eat_delim(DelimKind::Paren);
        }
        // `vis` legitimately matches 0 tokens when no `pub` modifier is present.
        true
    }

    fn parse_balanced_generics(&mut self) -> bool {
        let save = self.pos;
        if !self.eat_kind(TokenKind::Lt) {
            return false;
        }
        let mut depth = 1usize;
        while let Some(tree) = self.peek() {
            match tree {
                TokenTree::Leaf(Token { kind: TokenKind::Lt, .. }, _) => {
                    depth += 1;
                    self.advance();
                }
                TokenTree::Leaf(Token { kind: TokenKind::Gt, .. }, _) => {
                    self.advance();
                    depth -= 1;
                    if depth == 0 {
                        return true;
                    }
                }
                TokenTree::Leaf(Token { kind: TokenKind::Shr, .. }, _) => {
                    self.advance();
                    if depth <= 2 {
                        return true;
                    }
                    depth -= 2;
                }
                TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _) => {
                    self.pos = save;
                    return false;
                }
                _ => {
                    self.advance();
                }
            }
        }
        self.pos = save;
        false
    }

    fn parse_path(&mut self) -> bool {
        let save = self.pos;
        let _ = self.eat_kind(TokenKind::ColonColon);
        if !self.parse_path_segment_ident() {
            self.pos = save;
            return false;
        }
        loop {
            if self.peek_kind() == Some(TokenKind::Lt) {
                let _ = self.parse_balanced_generics();
            }
            if self.peek_kind() == Some(TokenKind::ColonColon) {
                let seg_save = self.pos;
                self.advance();
                if self.peek_kind() == Some(TokenKind::Lt) {
                    if !self.parse_balanced_generics() {
                        self.pos = seg_save;
                        break;
                    }
                    if self.peek_kind() == Some(TokenKind::ColonColon) {
                        continue;
                    }
                    break;
                }
                if !self.parse_path_segment_ident() {
                    self.pos = seg_save;
                    break;
                }
            } else {
                break;
            }
        }
        true
    }

    fn parse_ty(&mut self) -> bool {
        let save = self.pos;
        if self.eat_kind(TokenKind::Bang) || self.eat_lex("_") {
            return true;
        }
        if self.eat_delim(DelimKind::Paren) || self.eat_delim(DelimKind::Bracket) {
            return true;
        }
        if self.eat_kind(TokenKind::Amp) {
            let _ = self.parse_lifetime();
            let _ = self.eat_kind(TokenKind::KwMut);
            if self.parse_ty() {
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.eat_kind(TokenKind::Star) {
            if !(self.eat_kind(TokenKind::KwConst) || self.eat_kind(TokenKind::KwMut)) {
                self.pos = save;
                return false;
            }
            if self.parse_ty() {
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.eat_kind(TokenKind::KwFn) {
            if !self.eat_delim(DelimKind::Paren) {
                self.pos = save;
                return false;
            }
            if self.eat_kind(TokenKind::Arrow) && !self.parse_ty() {
                self.pos = save;
                return false;
            }
            return true;
        }
        if self.eat_lex("impl") || self.eat_lex("dyn") {
            if !self.parse_trait_bound_list() {
                self.pos = save;
                return false;
            }
            return true;
        }
        if self.parse_path() {
            return true;
        }
        self.pos = save;
        false
    }

    fn parse_trait_bound_list(&mut self) -> bool {
        if !(self.parse_lifetime() || self.parse_path()) {
            return false;
        }
        while self.eat_kind(TokenKind::Plus) {
            if !(self.parse_lifetime() || self.parse_path()) {
                break;
            }
        }
        true
    }

    fn parse_meta(&mut self) -> bool {
        if !self.parse_path() {
            return false;
        }
        if self.eat_kind(TokenKind::Eq) {
            return self.parse_expr(true);
        }
        let _ = self.eat_any_delim();
        true
    }

    fn parse_pat_candidates(&mut self) -> Vec<usize> {
        let mut ends = Vec::new();
        let _ = self.eat_kind(TokenKind::Pipe);
        if !self.parse_single_pat() {
            return ends;
        }
        ends.push(self.pos);
        while self.eat_kind(TokenKind::Pipe) {
            if !self.parse_single_pat() {
                break;
            }
            ends.push(self.pos);
        }
        // Longest-first order matches full or-patterns for `$p:pat => ...` while allowing
        // `$p:pat | $q:pat` to backtrack to an earlier arm boundary.
        ends.reverse();
        ends
    }

    fn parse_single_pat(&mut self) -> bool {
        let save = self.pos;
        if self.eat_lex("_") || self.eat_kind(TokenKind::DotDot) {
            return true;
        }
        if self.eat_delim(DelimKind::Paren) || self.eat_delim(DelimKind::Bracket) {
            return true;
        }
        if self.eat_kind(TokenKind::Amp) {
            let _ = self.eat_kind(TokenKind::KwMut);
            if self.parse_single_pat() {
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.parse_literal() {
            if self.eat_kind(TokenKind::DotDotEq) || self.eat_kind(TokenKind::DotDot) {
                let _ = self.parse_literal();
            }
            return true;
        }
        let _ = self.eat_lex("ref");
        if self.eat_kind(TokenKind::KwMut) {
            if self.parse_ident() {
                if self.eat_lex("@") && !self.parse_single_pat() {
                    self.pos = save;
                    return false;
                }
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.parse_path() {
            if self.eat_lex("@") {
                if !self.parse_single_pat() {
                    self.pos = save;
                    return false;
                }
                return true;
            }
            let _ = self.eat_delim(DelimKind::Paren) || self.eat_delim(DelimKind::Brace);
            return true;
        }
        self.pos = save;
        false
    }

    fn parse_expr(&mut self, allow_struct: bool) -> bool {
        if !self.parse_prefix_expr(allow_struct) {
            return false;
        }
        loop {
            if is_expr_terminator(self.peek_kind()) {
                break;
            }
            if is_binary_op_kind(self.peek_kind()) {
                let op_kind = self.peek_kind();
                let op_save = self.pos;
                self.advance();
                if matches!(op_kind, Some(TokenKind::DotDot | TokenKind::DotDotEq))
                    && is_expr_terminator(self.peek_kind())
                {
                    return true;
                }
                if !self.parse_prefix_expr(allow_struct) {
                    self.pos = op_save;
                    break;
                }
                continue;
            }
            break;
        }
        true
    }

    fn parse_prefix_expr(&mut self, allow_struct: bool) -> bool {
        let save = self.pos;
        if matches!(
            self.peek_kind(),
            Some(TokenKind::Bang | TokenKind::Minus | TokenKind::Star)
        ) {
            self.advance();
            if self.parse_prefix_expr(allow_struct) {
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.eat_kind(TokenKind::Amp) {
            if self.peek_lex() == "raw"
                && matches!(
                    self.peek_n(1).map(|(t, _)| match t {
                        TokenTree::Leaf(tok, _) => Some(tok.kind),
                        _ => None,
                    }),
                    Some(Some(TokenKind::KwConst | TokenKind::KwMut))
                )
            {
                self.advance();
                self.advance();
            } else {
                let _ = self.eat_kind(TokenKind::KwMut);
            }
            if self.parse_prefix_expr(allow_struct) {
                return true;
            }
            self.pos = save;
            return false;
        }
        if self.eat_kind(TokenKind::KwReturn) {
            if !is_expr_terminator(self.peek_kind()) {
                let _ = self.parse_expr(allow_struct);
            }
            return true;
        }
        if self.eat_kind(TokenKind::KwBreak) || self.eat_kind(TokenKind::KwContinue) {
            let _ = self.parse_lifetime();
            if !is_expr_terminator(self.peek_kind()) {
                let _ = self.parse_expr(allow_struct);
            }
            return true;
        }
        if !self.parse_primary_expr(allow_struct) {
            self.pos = save;
            return false;
        }
        self.parse_postfix_chain();
        true
    }

    fn parse_primary_expr(&mut self, allow_struct: bool) -> bool {
        let save = self.pos;
        if self.eat_kind(TokenKind::KwMove) {
            if self.parse_closure_expr() {
                return true;
            }
            self.pos = save;
            return false;
        }
        if matches!(
            self.peek_kind(),
            Some(TokenKind::Pipe | TokenKind::PipePipe)
        ) && self.parse_closure_expr()
        {
            return true;
        }
        if self.parse_literal() {
            return true;
        }
        if self.eat_any_delim() {
            return true;
        }
        if self.parse_control_flow_expr() {
            return true;
        }
        if self.parse_path() {
            if self.eat_kind(TokenKind::Bang) {
                if self.eat_any_delim() {
                    return true;
                }
                self.pos = save;
                return false;
            }
            if allow_struct
                && matches!(
                    self.peek(),
                    Some(TokenTree::Delimited {
                        delim: DelimKind::Brace,
                        ..
                    })
                )
            {
                self.advance();
            }
            return true;
        }
        self.pos = save;
        false
    }

    fn parse_closure_expr(&mut self) -> bool {
        let save = self.pos;
        if self.eat_kind(TokenKind::PipePipe) {
            if self.parse_expr(true) {
                return true;
            }
            self.pos = save;
            return false;
        }
        if !self.eat_kind(TokenKind::Pipe) {
            return false;
        }
        while let Some(tree) = self.peek() {
            if matches!(tree, TokenTree::Leaf(Token { kind: TokenKind::Pipe, .. }, _)) {
                self.advance();
                if self.eat_kind(TokenKind::Arrow) && !self.parse_ty() {
                    self.pos = save;
                    return false;
                }
                return self.parse_expr(true);
            }
            self.advance();
        }
        self.pos = save;
        false
    }

    fn parse_control_flow_expr(&mut self) -> bool {
        let save = self.pos;
        match self.peek_kind() {
            Some(TokenKind::KwIf) => {
                self.advance();
                if self.eat_kind(TokenKind::KwLet) {
                    let pat_ends = self.parse_pat_candidates();
                    let Some(&pat_end) = pat_ends.first() else {
                        self.pos = save;
                        return false;
                    };
                    self.pos = pat_end;
                    if !self.eat_kind(TokenKind::Eq) {
                        self.pos = save;
                        return false;
                    }
                }
                if !self.parse_expr(false) || !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
                if self.eat_kind(TokenKind::KwElse) {
                    if self.peek_kind() == Some(TokenKind::KwIf) {
                        return self.parse_control_flow_expr();
                    }
                    if !self.eat_delim(DelimKind::Brace) {
                        self.pos = save;
                        return false;
                    }
                }
                true
            }
            Some(TokenKind::KwWhile) => {
                self.advance();
                if !self.parse_expr(false) || !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
                true
            }
            Some(TokenKind::KwLoop) => {
                self.advance();
                if !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
                true
            }
            Some(TokenKind::KwFor) => {
                self.advance();
                let pat_ends = self.parse_pat_candidates();
                let Some(&first_end) = pat_ends.last() else {
                    self.pos = save;
                    return false;
                };
                self.pos = first_end;
                if !self.eat_kind(TokenKind::KwIn)
                    || !self.parse_expr(false)
                    || !self.eat_delim(DelimKind::Brace)
                {
                    self.pos = save;
                    return false;
                }
                true
            }
            Some(TokenKind::KwMatch) => {
                self.advance();
                if !self.parse_expr(false) || !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
                true
            }
            Some(TokenKind::KwUnsafe) => {
                self.advance();
                if !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
                true
            }
            _ => false,
        }
    }

    fn parse_postfix_chain(&mut self) {
        loop {
            if self.eat_delim(DelimKind::Paren)
                || self.eat_delim(DelimKind::Bracket)
                || self.eat_kind(TokenKind::Question)
            {
                continue;
            }
            if self.peek_kind() == Some(TokenKind::Dot) {
                let dot_save = self.pos;
                self.advance();
                let got_field = if self.parse_ident() {
                    true
                } else if matches!(self.peek_kind(), Some(TokenKind::IntLit(_))) {
                    self.advance();
                    true
                } else {
                    false
                };
                if got_field {
                    if self.peek_kind() == Some(TokenKind::ColonColon)
                        && matches!(
                            self.peek_n(1),
                            Some((TokenTree::Leaf(Token { kind: TokenKind::Lt, .. }, _), _))
                        )
                    {
                        self.advance();
                        let _ = self.parse_balanced_generics();
                    }
                    let _ = self.eat_delim(DelimKind::Paren);
                    continue;
                }
                self.pos = dot_save;
                break;
            }
            if self.peek_kind() == Some(TokenKind::KwAs) {
                let as_save = self.pos;
                self.advance();
                if self.parse_ty() {
                    continue;
                }
                self.pos = as_save;
                break;
            }
            break;
        }
    }

    fn parse_stmt(&mut self) -> bool {
        let save = self.pos;
        if self.eat_kind(TokenKind::KwLet) {
            let pat_ends = self.parse_pat_candidates();
            let Some(&best_end) = pat_ends.first() else {
                self.pos = save;
                return false;
            };
            self.pos = best_end;
            if self.eat_kind(TokenKind::Colon) && !self.parse_ty() {
                self.pos = save;
                return false;
            }
            if self.eat_kind(TokenKind::Eq) {
                if !self.parse_expr(true) {
                    self.pos = save;
                    return false;
                }
                if self.eat_kind(TokenKind::KwElse) && !self.eat_delim(DelimKind::Brace) {
                    self.pos = save;
                    return false;
                }
            }
            return true;
        }
        if self.parse_item_core(false) {
            return true;
        }
        self.pos = save;
        self.parse_expr(true)
    }

    fn parse_item(&mut self) -> bool {
        self.parse_item_core(true)
    }

    fn parse_item_core(&mut self, consume_trailing_semi: bool) -> bool {
        let save = self.pos;
        while self.peek_kind() == Some(TokenKind::Hash)
            && matches!(
                self.peek_n(1),
                Some((
                    TokenTree::Delimited {
                        delim: DelimKind::Bracket,
                        ..
                    },
                    _
                ))
            )
        {
            self.advance();
            self.advance();
        }
        let _ = self.parse_vis();

        while matches!(self.peek_lex(), "unsafe" | "async" | "extern")
            || self.peek_kind() == Some(TokenKind::KwConst)
        {
            if self.peek_kind() == Some(TokenKind::KwConst) {
                if matches!(
                    self.peek_n(1),
                    Some((TokenTree::Leaf(Token { kind: TokenKind::KwFn, .. }, _), _))
                ) {
                    self.advance();
                    continue;
                }
                break;
            }
            self.advance();
            if self.peek_kind() == Some(TokenKind::StrLit) {
                self.advance();
            }
        }

        match self.peek_kind() {
            Some(
                TokenKind::KwFn
                | TokenKind::KwStruct
                | TokenKind::KwUnion
                | TokenKind::KwEnum
                | TokenKind::KwTrait
                | TokenKind::KwImpl
                | TokenKind::KwMod,
            ) => {
                self.advance();
                while let Some(tree) = self.peek() {
                    match tree {
                        TokenTree::Delimited {
                            delim: DelimKind::Brace,
                            ..
                        } => {
                            self.advance();
                            return true;
                        }
                        TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _) => {
                            if consume_trailing_semi {
                                self.advance();
                            }
                            return true;
                        }
                        _ => {
                            self.advance();
                        }
                    }
                }
                self.pos = save;
                false
            }
            Some(TokenKind::KwUse | TokenKind::KwConst) => {
                self.advance();
                self.consume_until_semi(save, consume_trailing_semi)
            }
            Some(TokenKind::Ident) if matches!(self.peek_lex(), "type" | "static") => {
                self.advance();
                self.consume_until_semi(save, consume_trailing_semi)
            }
            Some(TokenKind::Ident) if self.peek_lex() == "macro_rules" => {
                self.advance();
                if !self.eat_kind(TokenKind::Bang) || !self.parse_ident() {
                    self.pos = save;
                    return false;
                }
                self.consume_macro_item_tail(save, consume_trailing_semi)
            }
            _ => {
                if self.parse_path() && self.eat_kind(TokenKind::Bang) {
                    return self.consume_macro_item_tail(save, consume_trailing_semi);
                }
                self.pos = save;
                false
            }
        }
    }

    fn consume_macro_item_tail(&mut self, save: usize, consume_semi: bool) -> bool {
        if self.eat_delim(DelimKind::Brace) {
            return true;
        }
        if self.eat_delim(DelimKind::Paren) || self.eat_delim(DelimKind::Bracket) {
            if consume_semi {
                let _ = self.eat_kind(TokenKind::Semi);
            }
            return true;
        }
        self.pos = save;
        false
    }

    fn consume_until_semi(&mut self, save: usize, consume_semi: bool) -> bool {
        while let Some(tree) = self.peek() {
            if matches!(tree, TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _)) {
                if consume_semi {
                    self.advance();
                }
                return true;
            }
            self.advance();
        }
        self.pos = save;
        false
    }
}

fn is_expr_terminator(kind: Option<TokenKind>) -> bool {
    matches!(
        kind,
        None | Some(TokenKind::Comma | TokenKind::Semi | TokenKind::FatArrow)
    )
}

fn is_binary_op_kind(kind: Option<TokenKind>) -> bool {
    matches!(
        kind,
        Some(
            TokenKind::Plus
                | TokenKind::PlusEq
                | TokenKind::Minus
                | TokenKind::MinusEq
                | TokenKind::Star
                | TokenKind::StarEq
                | TokenKind::Slash
                | TokenKind::SlashEq
                | TokenKind::Percent
                | TokenKind::PercentEq
                | TokenKind::Amp
                | TokenKind::AmpEq
                | TokenKind::AmpAmp
                | TokenKind::Pipe
                | TokenKind::PipeEq
                | TokenKind::PipePipe
                | TokenKind::Caret
                | TokenKind::CaretEq
                | TokenKind::Shl
                | TokenKind::ShlEq
                | TokenKind::Shr
                | TokenKind::ShrEq
                | TokenKind::Eq
                | TokenKind::EqEq
                | TokenKind::BangEq
                | TokenKind::Lt
                | TokenKind::LtEq
                | TokenKind::Gt
                | TokenKind::GtEq
                | TokenKind::DotDot
                | TokenKind::DotDotEq
        )
    )
}
