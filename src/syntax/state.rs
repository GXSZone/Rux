//! Shared parser cursor state, error list, and zero-cycle AST builder context for `rux::syntax`.

use crate::core::cold_meta::UnionDef;
use crate::core::layout::{ReprInt, ReprKind, ReprSpec, ReprTarget};
use crate::core::pod_ast::{AstTable, EnumDef, ExprView, StmtView, StructDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{ClosureBinding, GenericFnTemplate, GenericTemplate};
use crate::syntax::lexer::{Token, TokenKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub(super) struct PendingForIterChain {
    pub(super) coll_expr: ExprId,
    pub(super) elem_ty: TypeId,
    pub(super) enum_idx_sym: Option<SymbolId>,
    pub(super) stages_raw: Vec<(u8, SymbolId, ExprId, TypeId)>,
    pub(super) is_slice: bool,
    pub(super) array_len: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct ParsedAttrFlags {
    pub(super) derive_copy: bool,
    pub(super) is_test: bool,
    pub(super) is_cfg_test: bool,
    pub(super) repr: Option<ReprSpec>,
}

impl ParsedAttrFlags {
    pub(super) fn merge_from(&mut self, other: Self, errors: &mut Vec<ParseError>, span: Span) {
        self.derive_copy |= other.derive_copy;
        self.is_test |= other.is_test;
        self.is_cfg_test |= other.is_cfg_test;
        if let Some(repr) = other.repr {
            match self.repr {
                Some(ref mut existing) => {
                    if let Err(msg) = existing.merge(repr) {
                        errors.push(ParseError { message: msg, span });
                    }
                }
                None => self.repr = Some(repr),
            }
        }
    }
}

pub struct PodParser<'a> {
    pub(super) source: &'a str,
    pub(super) tokens: Vec<Token>,
    pub(super) token_lexemes: Option<Vec<String>>,
    pub(super) cursor: usize,
    pub(super) table: AstTable,
    pub(super) errors: Vec<ParseError>,
    pub(super) const_values: HashMap<SymbolId, i32>,
    pub(super) const_int64_values: HashMap<SymbolId, (u64, TypeId)>,
    pub(super) std_fn_aliases: HashMap<String, &'static str>,
    pub(super) use_aliases: HashMap<String, String>,
    pub(super) inline_mods: HashSet<String>,
    pub(super) mod_stack: Vec<String>,
    pub(super) in_cfg_test_mod: bool,
    pub(super) mod_local_fns: HashMap<String, String>,
    pub(super) mod_local_structs: HashMap<String, usize>,
    pub(super) mod_local_enums: HashMap<String, usize>,
    pub(super) mod_local_unions: HashMap<String, usize>,
    pub(super) current_impl: Option<(usize, SymbolId, String)>,
    pub(super) current_return_ty: TypeId,
    pub(super) slice_vars: HashSet<SymbolId>,
    pub(super) str_vars: HashSet<SymbolId>,
    pub(super) array_vars: HashMap<SymbolId, u32>,
    pub(super) vec_vars: HashMap<SymbolId, TypeId>,
    pub(super) untyped_vec_vars: HashSet<SymbolId>,
    pub(super) untyped_vec_links: HashMap<SymbolId, (ExprId, Vec<SymbolId>)>,
    pub(super) untyped_push_links: HashMap<SymbolId, Vec<(ExprId, Vec<SymbolId>)>>,
    pub(super) inferred_let_vars: HashSet<SymbolId>,
    pub(super) map_vars: HashMap<SymbolId, (TypeId, TypeId)>,
    pub(super) string_vars: HashSet<SymbolId>,
    pub(super) bytes_alias_str: HashMap<SymbolId, SymbolId>,
    pub(super) result_vars: HashSet<SymbolId>,
    pub(super) local_structs: HashMap<SymbolId, usize>,
    pub(super) local_enums: HashMap<SymbolId, usize>,
    pub(super) local_unions: HashMap<SymbolId, usize>,
    pub(super) ref_params: HashSet<SymbolId>,
    pub(super) ref_param_kinds: HashMap<SymbolId, BorrowKind>,
    pub(super) generic_templates: HashMap<String, GenericTemplate>,
    pub(super) generic_fn_templates: HashMap<String, GenericFnTemplate>,
    pub(super) monomorphized_types: HashSet<String>,
    pub(super) monomorphized_fns: HashSet<String>,
    pub(super) monomorphized_origins: HashMap<String, (String, Vec<String>)>,
    pub(super) active_generic_params: HashSet<String>,
    pub(super) current_fn_name: Option<SymbolId>,
    pub(super) current_fn_params: Vec<(SymbolId, TypeId)>,
    pub(super) expected_struct_name: Option<String>,
    pub(super) expected_float_ty: Option<TypeId>,
    pub(super) expected_int_ty: Option<TypeId>,
    pub(super) expected_atomic_ty: Option<TypeId>,
    pub(super) expected_ptr_ty: Option<TypeId>,
    pub(super) unsuffixed_floats: HashMap<ExprId, Span>,
    pub(super) unsuffixed_ints: HashSet<ExprId>,
    pub(super) pending_close_gt: bool,
    pub(super) stop_postfix_at_as: bool,
    pub(super) closure_vars: HashMap<SymbolId, ClosureBinding>,
    pub(super) last_closure_expr: Option<(ExprId, ClosureBinding)>,
    pub(super) scoped_scalars: HashSet<SymbolId>,
    pub(super) scalar_var_types: HashMap<SymbolId, TypeId>,
    pub(super) match_type_hints: HashMap<ExprId, TypeId>,
    pub(super) pending_stmts: Vec<(StmtView, Span)>,
    pub(super) in_expr_block: bool,
    pub(super) allow_for_iter: bool,
    pub(super) pending_for_iter: Option<PendingForIterChain>,
    pub(super) synth_counter: u32,
    pub(super) parse_mono_items: fn(&mut PodParser<'_>),
    pub(super) parse_stmt_block: fn(&mut PodParser<'_>) -> (Vec<(StmtView, Span)>, Span),
    pub(super) parse_expr_hook: fn(&mut PodParser<'_>, u8) -> ExprId,
}

impl<'a> PodParser<'a> {
    #[inline(always)]
    pub(in crate::syntax) const fn is_64bit_int_ty(ty: TypeId) -> bool {
        matches!(
            ty,
            TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE
        )
    }

    pub(super) fn new(
        source: &'a str,
        tokens: Vec<Token>,
        parse_mono_items: fn(&mut PodParser<'_>),
        parse_stmt_block: fn(&mut PodParser<'_>) -> (Vec<(StmtView, Span)>, Span),
        parse_expr_hook: fn(&mut PodParser<'_>, u8) -> ExprId,
    ) -> Self {
        Self {
            source,
            tokens,
            token_lexemes: None,
            cursor: 0,
            table: AstTable::default(),
            errors: Vec::new(),
            const_values: HashMap::new(),
            const_int64_values: HashMap::new(),
            std_fn_aliases: HashMap::new(),
            use_aliases: HashMap::new(),
            inline_mods: HashSet::new(),
            mod_stack: Vec::new(),
            in_cfg_test_mod: false,
            mod_local_fns: HashMap::new(),
            mod_local_structs: HashMap::new(),
            mod_local_enums: HashMap::new(),
            mod_local_unions: HashMap::new(),
            current_impl: None,
            current_return_ty: TypeId::UNIT,
            slice_vars: HashSet::new(),
            str_vars: HashSet::new(),
            array_vars: HashMap::new(),
            vec_vars: HashMap::new(),
            untyped_vec_vars: HashSet::new(),
            untyped_vec_links: HashMap::new(),
            untyped_push_links: HashMap::new(),
            inferred_let_vars: HashSet::new(),
            map_vars: HashMap::new(),
            string_vars: HashSet::new(),
            bytes_alias_str: HashMap::new(),
            result_vars: HashSet::new(),
            local_structs: HashMap::new(),
            local_enums: HashMap::new(),
            local_unions: HashMap::new(),
            ref_params: HashSet::new(),
            ref_param_kinds: HashMap::new(),
            generic_templates: HashMap::new(),
            generic_fn_templates: HashMap::new(),
            monomorphized_types: HashSet::new(),
            monomorphized_fns: HashSet::new(),
            monomorphized_origins: HashMap::new(),
            active_generic_params: HashSet::new(),
            current_fn_name: None,
            current_fn_params: Vec::new(),
            expected_struct_name: None,
            expected_float_ty: None,
            expected_int_ty: None,
            expected_atomic_ty: None,
            expected_ptr_ty: None,
            unsuffixed_floats: HashMap::new(),
            unsuffixed_ints: HashSet::new(),
            pending_close_gt: false,
            stop_postfix_at_as: false,
            closure_vars: HashMap::new(),
            last_closure_expr: None,
            scoped_scalars: HashSet::new(),
            scalar_var_types: HashMap::new(),
            match_type_hints: HashMap::new(),
            pending_stmts: Vec::new(),
            in_expr_block: false,
            allow_for_iter: false,
            pending_for_iter: None,
            synth_counter: 0,
            parse_mono_items,
            parse_stmt_block,
            parse_expr_hook,
        }
    }

    pub(super) fn with_token_lexemes(mut self, lexemes: Vec<String>) -> Self {
        self.token_lexemes = Some(lexemes);
        self
    }

    #[inline(always)]
    pub(super) fn lex_at(&self, idx: usize) -> &str {
        if let Some(ref lexs) = self.token_lexemes {
            lexs.get(idx).map(String::as_str).unwrap_or("")
        } else {
            self.tokens
                .get(idx)
                .map(|t| t.lexeme(self.source))
                .unwrap_or("")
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
    pub(super) fn peek_lex(&self) -> &str {
        self.lex_at(self.cursor)
    }

    #[inline(always)]
    pub(super) fn peek_n(&self, n: usize) -> Token {
        self.tokens
            .get(self.cursor + n)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(super) fn peek_n_lex(&self, n: usize) -> &str {
        self.lex_at(self.cursor + n)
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
    pub(super) fn advance_idx(&mut self) -> (Token, usize) {
        let idx = self.cursor;
        let t = self.advance();
        (t, idx)
    }

    #[inline(always)]
    pub(super) fn is_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    pub(super) fn expect(&mut self, expected: TokenKind, desc: &str) -> Token {
        let tok = self.peek();
        if tok.kind != expected {
            let found = self.peek_lex().to_string();
            self.errors.push(ParseError {
                message: format!("Expected {}, found `{}`", desc, found),
                span: tok.span,
            });
        }
        self.advance()
    }

    #[inline(always)]
    pub(super) fn is_ident_like(kind: TokenKind) -> bool {
        matches!(kind, TokenKind::Ident | TokenKind::KwUnion)
    }

    #[inline(always)]
    pub(super) fn expect_idx(&mut self, expected: TokenKind, desc: &str) -> (Token, usize) {
        let idx = self.cursor;
        if expected == TokenKind::Ident && Self::is_ident_like(self.peek().kind) {
            return (self.advance(), idx);
        }
        let tok = self.expect(expected, desc);
        (tok, idx)
    }

    #[inline]
    pub(super) fn intern_at(&mut self, idx: usize) -> SymbolId {
        if let Some(ref lexs) = self.token_lexemes {
            let s = lexs.get(idx).map(String::as_str).unwrap_or("");
            self.table.symbols.intern(s)
        } else {
            let s = self
                .tokens
                .get(idx)
                .map(|t| t.lexeme(self.source))
                .unwrap_or("");
            self.table.symbols.intern(s)
        }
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

    pub(super) fn qualify_in_mod(&self, raw: &str) -> String {
        if self.mod_stack.is_empty() {
            raw.to_string()
        } else {
            format!("{}::{}", self.mod_stack.join("::"), raw)
        }
    }

    pub(super) fn resolve_module_path(&self, segs: &[String]) -> Vec<String> {
        if segs.is_empty() {
            return Vec::new();
        }
        if segs[0] == "crate" {
            return segs[1..].to_vec();
        }
        if segs[0] == "self" {
            let mut out = self.mod_stack.clone();
            out.extend_from_slice(&segs[1..]);
            return out;
        }
        if segs[0] == "super" {
            let mut up = 0usize;
            while up < segs.len() && segs[up] == "super" {
                up += 1;
            }
            let keep = self.mod_stack.len().saturating_sub(up);
            let mut out = self.mod_stack[..keep].to_vec();
            out.extend_from_slice(&segs[up..]);
            return out;
        }
        segs.to_vec()
    }

    pub(super) fn lookup_struct(&self, sym: SymbolId) -> Option<(usize, &StructDef)> {
        self.table.structs.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(super) fn lookup_enum(&self, sym: SymbolId) -> Option<(usize, &EnumDef)> {
        self.table.enums.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(super) fn lookup_union(&self, sym: SymbolId) -> Option<(usize, &UnionDef)> {
        let idx = self.table.cold.find_union_index(sym)?;
        self.table.cold.union_def(idx).map(|d| (idx, d))
    }

    pub(super) fn lookup_union_by_name(&self, name: &str) -> Option<(usize, &UnionDef)> {
        if let Some(&idx) = self.mod_local_unions.get(name) {
            return self.table.cold.union_def(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            if let Some(found) = (0..)
                .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
                .find(|(_, d)| self.table.symbols.resolve(d.name) == aliased)
            {
                return Some(found);
            }
        }
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            if let Some(found) = (0..)
                .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
                .find(|(_, d)| self.table.symbols.resolve(d.name) == qual)
            {
                return Some(found);
            }
        }
        (0..)
            .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
            .find(|(_, d)| self.table.symbols.resolve(d.name) == name)
    }

    pub(super) fn lookup_struct_by_name(&self, name: &str) -> Option<(usize, &StructDef)> {
        if let Some(&idx) = self.mod_local_structs.get(name) {
            return self.table.structs.get(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            if let Some(found) = self
                .table
                .structs
                .iter()
                .enumerate()
                .find(|(_, d)| self.table.symbols.resolve(d.name) == aliased)
            {
                return Some(found);
            }
        }
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            if let Some(found) = self
                .table
                .structs
                .iter()
                .enumerate()
                .find(|(_, d)| self.table.symbols.resolve(d.name) == qual)
            {
                return Some(found);
            }
        }
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| self.table.symbols.resolve(d.name) == name)
    }

    pub(super) fn lookup_enum_by_name(&self, name: &str) -> Option<(usize, &EnumDef)> {
        if let Some(&idx) = self.mod_local_enums.get(name) {
            return self.table.enums.get(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            if let Some(found) = self
                .table
                .enums
                .iter()
                .enumerate()
                .find(|(_, d)| self.table.symbols.resolve(d.name) == aliased)
            {
                return Some(found);
            }
        }
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            if let Some(found) = self
                .table
                .enums
                .iter()
                .enumerate()
                .find(|(_, d)| self.table.symbols.resolve(d.name) == qual)
            {
                return Some(found);
            }
        }
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| self.table.symbols.resolve(d.name) == name)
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

    /// Parses `#[...]` or `#![...]` attributes and extracts `Copy`, `test`, and `cfg(test)` flags.
    pub(super) fn parse_attribute_flags(&mut self) -> ParsedAttrFlags {
        self.advance(); // `#`
        if self.peek().kind == TokenKind::Bang {
            self.advance(); // `#!`
        }
        let mut flags = ParsedAttrFlags::default();
        if self.peek().kind == TokenKind::LBracket {
            self.advance();
            let mut depth = 1usize;
            let mut paren_depth = 0usize;
            let mut in_derive = false;
            let mut in_cfg = false;
            let mut not_depth: Option<usize> = None;
            let mut top_idents: Vec<String> = Vec::new();
            while !self.is_eof() && depth > 0 {
                let (tok, tok_idx) = self.advance_idx();
                match tok.kind {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => depth -= 1,
                    TokenKind::LParen if depth == 1 => {
                        paren_depth += 1;
                    }
                    TokenKind::RParen if depth == 1 => {
                        paren_depth = paren_depth.saturating_sub(1);
                        if not_depth.is_some_and(|nd| paren_depth < nd) {
                            not_depth = None;
                        }
                        if paren_depth == 0 {
                            in_derive = false;
                            in_cfg = false;
                            not_depth = None;
                        }
                    }
                    TokenKind::Ident if depth == 1 => {
                        let lx = self.lex_at(tok_idx).to_string();
                        if paren_depth == 0 {
                            if lx == "repr" && self.peek().kind == TokenKind::LParen {
                                if let Some(spec) = self.parse_repr_attr_args(tok.span) {
                                    match flags.repr {
                                        Some(ref mut existing) => {
                                            if let Err(msg) = existing.merge(spec) {
                                                self.errors.push(ParseError {
                                                    message: msg,
                                                    span: tok.span,
                                                });
                                            }
                                        }
                                        None => flags.repr = Some(spec),
                                    }
                                }
                                top_idents.push(lx);
                                continue;
                            }
                            if lx == "derive" {
                                in_derive = true;
                            } else if lx == "cfg" {
                                in_cfg = true;
                            }
                            top_idents.push(lx);
                        } else if in_derive && lx == "Copy" {
                            flags.derive_copy = true;
                        } else if in_cfg && lx == "not" {
                            not_depth = Some(paren_depth + 1);
                        } else if in_cfg && lx == "test" && not_depth.is_none() {
                            flags.is_cfg_test = true;
                        }
                    }
                    _ => {}
                }
            }
            if top_idents.last().map(|s| s.as_str()) == Some("test") && !in_cfg && !in_derive {
                flags.is_test = true;
            }
        }
        flags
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

    pub(super) fn collect_expr_untyped_arg_roots(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        if expr == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return;
        };
        match view {
            ExprView::Var(sym)
            | ExprView::Borrow { target: sym, .. }
            | ExprView::BorrowField { base: sym, .. } => {
                if (self.untyped_vec_vars.contains(&sym)
                    || self.untyped_vec_links.contains_key(&sym)
                    || self.untyped_push_links.contains_key(&sym))
                    && !out.contains(&sym)
                {
                    out.push(sym);
                }
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
            }
            ExprView::ArrayIndex { base: sym, .. } => {
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
                if let Some(entries) = self.untyped_push_links.get(&sym) {
                    for (_, linked) in entries {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                }
            }
            ExprView::FieldAccess { base, .. }
            | ExprView::SliceIndex { base, .. }
            | ExprView::Deref(base) => {
                self.collect_expr_untyped_arg_roots(base, out, depth + 1);
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                for &elem in self.table.pod.expr_list(list_start, list_len) {
                    self.collect_expr_untyped_arg_roots(elem, out, depth + 1);
                }
            }
            _ => {}
        }
    }

    pub(super) fn record_untyped_push_link(&mut self, recv: ExprId, arg: ExprId) {
        let mut arg_roots = Vec::new();
        self.collect_expr_untyped_arg_roots(arg, &mut arg_roots, 0);
        if arg_roots.is_empty() {
            return;
        }
        let mut cur = recv;
        let mut recv_sym = None;
        for _ in 0..8 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => {
                    recv_sym = Some(sym);
                    break;
                }
                Some(ExprView::Deref(inner)) => cur = inner,
                _ => break,
            }
        }
        if let Some(rsym) = recv_sym {
            if self.untyped_vec_vars.contains(&rsym) || self.inferred_let_vars.contains(&rsym) {
                self.untyped_push_links
                    .entry(rsym)
                    .or_default()
                    .push((arg, arg_roots));
            }
        }
    }

    fn collect_expr_target_vec_syms(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        if expr == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return;
        };
        match view {
            ExprView::Var(sym)
            | ExprView::Borrow { target: sym, .. }
            | ExprView::BorrowField { base: sym, .. } => {
                if !out.contains(&sym) {
                    out.push(sym);
                }
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
            }
            ExprView::ArrayIndex { base: sym, .. } => {
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
                if let Some(entries) = self.untyped_push_links.get(&sym) {
                    for (_, linked) in entries {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let mut inner = Vec::new();
                self.collect_expr_target_vec_syms(base, &mut inner, depth + 1);
                for sym in inner {
                    if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                    if let Some(entries) = self.untyped_push_links.get(&sym) {
                        for (_, linked) in entries {
                            for &r in linked {
                                if !out.contains(&r) {
                                    out.push(r);
                                }
                            }
                        }
                    }
                }
            }
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => {
                self.collect_expr_target_vec_syms(base, out, depth + 1);
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                for &elem in self.table.pod.expr_list(list_start, list_len) {
                    self.collect_expr_target_vec_syms(elem, out, depth + 1);
                }
            }
            _ => {}
        }
    }

    pub(super) fn collect_expr_untyped_vec_roots(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        let mut syms = Vec::new();
        self.collect_expr_target_vec_syms(expr, &mut syms, depth);
        for s in syms {
            if self.untyped_vec_vars.contains(&s) && !out.contains(&s) {
                out.push(s);
            }
        }
    }

    pub(super) fn backpatch_untyped_vec_vars(
        &mut self,
        targets: &[SymbolId],
        elem_ty: TypeId,
        resolve_ty: fn(&PodParser<'a>, ExprId) -> Option<TypeId>,
        resolve_elem_ty: fn(&PodParser<'a>, ExprId) -> Option<TypeId>,
    ) {
        let mut updated = Vec::new();
        for &vsym in targets {
            if self.untyped_vec_vars.remove(&vsym) {
                self.vec_vars.insert(vsym, elem_ty);
                updated.push(vsym);
            }
        }
        if updated.is_empty() {
            return;
        }
        for _ in 0..8 {
            let mut changed = false;
            let link_entries: Vec<(SymbolId, ExprId, Vec<SymbolId>)> = self
                .untyped_vec_links
                .iter()
                .map(|(&sym, &(init, ref roots))| (sym, init, roots.clone()))
                .collect();
            for (sym, init, roots) in link_entries {
                if !self.inferred_let_vars.contains(&sym)
                    || !roots.iter().any(|r| updated.contains(r))
                {
                    continue;
                }
                if let Some(new_ty) = resolve_ty(self, init).filter(|&t| t != TypeId::UNKNOWN) {
                    if self.vec_vars.contains_key(&sym) {
                        if let TypeKind::Vec(e) = new_ty.classify() {
                            if self.vec_vars.get(&sym) != Some(&e) {
                                self.vec_vars.insert(sym, e);
                                if !updated.contains(&sym) {
                                    updated.push(sym);
                                }
                                changed = true;
                            }
                        }
                    } else if self.scalar_var_types.get(&sym) != Some(&new_ty) {
                        self.scalar_var_types.insert(sym, new_ty);
                        if !updated.contains(&sym) {
                            updated.push(sym);
                        }
                        changed = true;
                    }
                }
            }
            let push_entries: Vec<(SymbolId, ExprId, Vec<SymbolId>)> = self
                .untyped_push_links
                .iter()
                .flat_map(|(&sym, entries)| {
                    entries
                        .iter()
                        .map(move |(arg, roots)| (sym, *arg, roots.clone()))
                })
                .collect();
            for (sym, arg, roots) in push_entries {
                if !roots.iter().any(|r| updated.contains(r)) {
                    continue;
                }
                if let Some(elem_t) = resolve_elem_ty(self, arg).filter(|&t| t != TypeId::UNKNOWN)
                {
                    self.untyped_vec_vars.remove(&sym);
                    if self.vec_vars.get(&sym) != Some(&elem_t) {
                        self.vec_vars.insert(sym, elem_t);
                        if !updated.contains(&sym) {
                            updated.push(sym);
                        }
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}
