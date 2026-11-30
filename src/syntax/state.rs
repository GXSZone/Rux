//! Shared parser cursor state, error list, and zero-cycle AST builder context for `rux::syntax`.

use crate::core::pod_ast::{AstTable, EnumDef, StructDef};
use crate::core::{ExprId, Span, SymbolId, TypeId};
use crate::syntax::generics::{ClosureBinding, GenericTemplate};
use crate::syntax::lexer::{Token, TokenKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

pub struct PodParser<'a> {
    pub(super) source: &'a str,
    pub(super) tokens: Vec<Token>,
    pub(super) cursor: usize,
    pub(super) table: AstTable,
    pub(super) errors: Vec<ParseError>,
    pub(super) const_values: HashMap<SymbolId, i32>,
    pub(super) std_fn_aliases: HashMap<String, &'static str>,
    pub(super) current_impl: Option<(usize, SymbolId, String)>,
    pub(super) current_return_ty: TypeId,
    pub(super) slice_vars: HashSet<SymbolId>,
    pub(super) vec_vars: HashMap<SymbolId, TypeId>,
    pub(super) map_vars: HashMap<SymbolId, (TypeId, TypeId)>,
    pub(super) string_vars: HashSet<SymbolId>,
    pub(super) bytes_alias_str: HashMap<SymbolId, SymbolId>,
    pub(super) result_vars: HashSet<SymbolId>,
    pub(super) local_structs: HashMap<SymbolId, usize>,
    pub(super) local_enums: HashMap<SymbolId, usize>,
    pub(super) generic_templates: HashMap<String, GenericTemplate>,
    pub(super) monomorphized_types: HashSet<String>,
    pub(super) expected_struct_name: Option<String>,
    pub(super) pending_close_gt: bool,
    pub(super) closure_vars: HashMap<SymbolId, ClosureBinding>,
    pub(super) last_closure_expr: Option<(ExprId, ClosureBinding)>,
    pub(super) scoped_scalars: HashSet<SymbolId>,
    pub(super) synth_counter: u32,
    pub(super) parse_mono_items: fn(&mut PodParser<'_>),
}

impl<'a> PodParser<'a> {
    pub(super) fn new(
        source: &'a str,
        tokens: Vec<Token>,
        parse_mono_items: fn(&mut PodParser<'_>),
    ) -> Self {
        Self {
            source,
            tokens,
            cursor: 0,
            table: AstTable::default(),
            errors: Vec::new(),
            const_values: HashMap::new(),
            std_fn_aliases: HashMap::new(),
            current_impl: None,
            current_return_ty: TypeId::UNIT,
            slice_vars: HashSet::new(),
            vec_vars: HashMap::new(),
            map_vars: HashMap::new(),
            string_vars: HashSet::new(),
            bytes_alias_str: HashMap::new(),
            result_vars: HashSet::new(),
            local_structs: HashMap::new(),
            local_enums: HashMap::new(),
            generic_templates: HashMap::new(),
            monomorphized_types: HashSet::new(),
            expected_struct_name: None,
            pending_close_gt: false,
            closure_vars: HashMap::new(),
            last_closure_expr: None,
            scoped_scalars: HashSet::new(),
            synth_counter: 0,
            parse_mono_items,
        }
    }

    #[inline(always)]
    pub(super) fn peek(&self) -> Token {
        self.tokens
            .get(self.cursor)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(super) fn peek_n(&self, n: usize) -> Token {
        self.tokens
            .get(self.cursor + n)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(super) fn advance(&mut self) -> Token {
        let t = self.peek();
        if self.cursor + 1 < self.tokens.len() {
            self.cursor += 1;
        }
        t
    }

    #[inline(always)]
    pub(super) fn is_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    pub(super) fn expect(&mut self, expected: TokenKind, desc: &str) -> Token {
        let tok = self.peek();
        if tok.kind != expected {
            self.errors.push(ParseError {
                message: format!("Expected {}, found `{}`", desc, tok.lexeme(self.source)),
                span: tok.span,
            });
        }
        self.advance()
    }

    #[inline]
    pub(super) fn intern_tok(&mut self, tok: Token) -> SymbolId {
        self.table.symbols.intern(tok.lexeme(self.source))
    }

    pub(super) fn fresh_synth_sym(&mut self, prefix: &str) -> SymbolId {
        let id = self.synth_counter;
        self.synth_counter += 1;
        self.table.symbols.intern(&format!("__{}_{}", prefix, id))
    }

    #[inline(always)]
    pub(super) fn span_of(&self, expr: ExprId) -> Span {
        self.table
            .pod
            .expr_node(expr)
            .map(|(_, sp)| sp)
            .unwrap_or_default()
    }

    pub(super) fn lookup_struct(&self, sym: SymbolId) -> Option<(usize, &StructDef)> {
        self.table.structs.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(super) fn lookup_enum(&self, sym: SymbolId) -> Option<(usize, &EnumDef)> {
        self.table.enums.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(super) fn skip_visibility(&mut self) {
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

    /// Parses `#[...]` or `#![...]` attributes and returns `true` if `derive(... Copy ...)` is present.
    pub(super) fn parse_attribute_has_copy(&mut self) -> bool {
        self.advance(); // `#`
        if self.peek().kind == TokenKind::Bang {
            self.advance(); // `#!`
        }
        let mut has_copy = false;
        if self.peek().kind == TokenKind::LBracket {
            self.advance();
            let mut depth = 1usize;
            let mut in_derive = false;
            while !self.is_eof() && depth > 0 {
                let tok = self.advance();
                match tok.kind {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => depth -= 1,
                    TokenKind::Ident => {
                        let lx = tok.lexeme(self.source);
                        if lx == "derive" {
                            in_derive = true;
                        } else if in_derive && lx == "Copy" {
                            has_copy = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        has_copy
    }
}
