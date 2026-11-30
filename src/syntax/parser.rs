//! # DP2 `syntax::parser` — Standard Rust (`.rs`) Recursive-Descent & Pratt Parser Emitting 16B POD Nodes
//!
//! Parses standard Rust modules (`mod`, `use`, `pub`, `const`, `#[derive(Copy)]`), `struct` & `impl` blocks
//! (`Self`, `&self`, `&mut self`), tagged `enum` & `match`, zero-overhead `println!` / `print!` formatting,
//! `for i in a..b` / `loop` / `while` / `break` / `continue`, `as` casts, and automatic non-`Copy` moves.

use crate::core::pod_ast::{AstTable, ConstDef, EnumDef, ExprView, ImportDecl, MatchArm, StmtView, StructDef};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macros::{emit_formatted_prints, eval_const_expr, unescape_rust_str};
use crate::syntax::sugar::{
    build_assert_eq_stmt, build_elem_borrow_expr, build_if_let_parts, build_ordered_struct_init,
    build_short_circuit_expr, emit_for_collection_loop, emit_for_range_loop, emit_vec_push_stmt,
    emit_while_let_loop, ensure_builtin_enum, lower_adt_method_sugar, normalize_std_path,
    resolve_prelude_variant, token_binop_prec,
};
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
    pub(super) string_vars: HashSet<SymbolId>,
    pub(super) bytes_alias_str: HashMap<SymbolId, SymbolId>,
    pub(super) result_vars: HashSet<SymbolId>,
    pub(super) local_structs: HashMap<SymbolId, usize>,
    pub(super) synth_counter: u32,
}

impl<'a> PodParser<'a> {
    pub(super) fn new(source: &'a str, tokens: Vec<Token>) -> Self {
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
            string_vars: HashSet::new(),
            bytes_alias_str: HashMap::new(),
            result_vars: HashSet::new(),
            local_structs: HashMap::new(),
            synth_counter: 0,
        }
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
            self.advance(); // `#!` inner attribute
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

    pub(super) fn parse_mod_decl(&mut self) {
        let kw = self.expect(TokenKind::KwMod, "`mod`");
        let name_tok = self.expect(TokenKind::Ident, "module name");
        let module_name = self.intern_tok(name_tok);
        let semi = self.expect(TokenKind::Semi, "`;`");
        self.table.imports.push(ImportDecl {
            module_name,
            item_name: None,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    pub(super) fn parse_use_decl(&mut self) {
        let kw = self.expect(TokenKind::KwUse, "`use`");
        let mut segments: Vec<String> = Vec::new();
        let mut is_glob = false;

        loop {
            let tok = self.peek();
            if tok.kind == TokenKind::Star {
                self.advance();
                is_glob = true;
                break;
            } else if matches!(tok.kind, TokenKind::Ident | TokenKind::KwMod)
                || tok.lexeme(self.source) == "crate"
                || tok.lexeme(self.source) == "self"
                || tok.lexeme(self.source) == "super"
            {
                let seg = self.advance();
                segments.push(seg.lexeme(self.source).to_string());
            } else if tok.kind == TokenKind::LBrace {
                // Skip grouped `use a::{b, c};` gracefully while registering individual items
                self.advance();
                let prefix = segments.first().cloned().unwrap_or_default();
                while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                    if self.peek().kind == TokenKind::Ident {
                        let it = self.advance();
                        if !matches!(prefix.as_str(), "std" | "core" | "") {
                            let msym = self.table.symbols.intern(&prefix);
                            let isym = self.intern_tok(it);
                            self.table.imports.push(ImportDecl {
                                module_name: msym,
                                item_name: Some(isym),
                                span: it.span,
                            });
                        }
                    } else {
                        self.advance();
                    }
                }
                if self.peek().kind == TokenKind::RBrace {
                    self.advance();
                }
                let _ = self.expect(TokenKind::Semi, "`;`");
                return;
            } else {
                break;
            }

            if self.peek().kind == TokenKind::ColonColon {
                self.advance();
            } else {
                break;
            }
        }
        let semi = self.expect(TokenKind::Semi, "`;`");

        if segments.first().map(|s| s.as_str()) == Some("crate")
            || segments.first().map(|s| s.as_str()) == Some("self")
        {
            segments.remove(0);
        }
        if segments.is_empty() {
            return;
        }
        if matches!(segments[0].as_str(), "std" | "core") {
            let joined = segments.join("::");
            if joined == "std::fs::write" {
                self.std_fn_aliases.insert("write".into(), "fs_write");
            } else if joined == "std::process::exit" {
                self.std_fn_aliases.insert("exit".into(), "process_exit");
            }
            return;
        }

        let module_name = self.table.symbols.intern(&segments[0]);
        let item_name = if is_glob || segments.len() < 2 {
            None
        } else {
            Some(self.table.symbols.intern(segments.last().unwrap()))
        };
        self.table.imports.push(ImportDecl {
            module_name,
            item_name,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    pub(super) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let name_tok = self.expect(TokenKind::Ident, "constant name");
        let name = self.intern_tok(name_tok);
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let _ = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let expr = self.parse_expr(0);
        let semi = self.expect(TokenKind::Semi, "`;`");
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(name, val);
        self.table.constants.push(ConstDef {
            name,
            value: val,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    #[inline(always)]
    pub(super) fn peek(&self) -> Token {
        self.tokens.get(self.cursor).copied().unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(super) fn peek_n(&self, n: usize) -> Token {
        self.tokens.get(self.cursor + n).copied().unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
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
        self.table.pod.expr_node(expr).map(|(_, sp)| sp).unwrap_or_default()
    }

    pub(super) fn lookup_struct(&self, sym: SymbolId) -> Option<(usize, &StructDef)> {
        self.table.structs.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(super) fn lookup_enum(&self, sym: SymbolId) -> Option<(usize, &EnumDef)> {
        self.table.enums.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    fn expand_print_macro(&mut self, kw: Token, newline: bool, out: &mut Vec<(StmtView, Span)>) {
        if self.peek().kind == TokenKind::Bang {
            self.advance();
        }
        self.expect(TokenKind::LParen, "`(`");

        if self.peek().kind == TokenKind::RParen {
            let rp = self.advance();
            let semi = self.expect(TokenKind::Semi, "`;`");
            let empty_sym = self.table.symbols.intern("");
            let empty_expr = self.table.pod.push_expr(ExprView::StrLit(empty_sym), kw.span);
            out.push((
                StmtView::Print {
                    value: empty_expr,
                    newline,
                },
                Span::new(kw.span.start, semi.span.end.max(rp.span.end)),
            ));
            return;
        }

        // Standard Rust format string expansion: `println!("x = {}, y = {}", x, y);`
        if self.peek().kind == TokenKind::StrLit {
            let fmt_tok = self.advance();
            let fmt_str = unescape_rust_str(fmt_tok.lexeme(self.source));
            let mut fmt_args = Vec::new();
            while self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
                fmt_args.push(self.parse_expr(0));
            }
            self.expect(TokenKind::RParen, "`)`");
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_span = Span::new(kw.span.start, semi.span.end);
            emit_formatted_prints(
                &mut self.table,
                &fmt_str,
                fmt_tok.span,
                full_span,
                fmt_args,
                newline,
                out,
            );
            return;
        }

        let val = self.parse_expr(0);
        self.expect(TokenKind::RParen, "`)`");
        let semi = self.expect(TokenKind::Semi, "`;`");
        out.push((
            StmtView::Print { value: val, newline },
            Span::new(kw.span.start, semi.span.end),
        ));
    }

    fn infer_expr_struct_idx(&self, expr: ExprId) -> Option<usize> {
        match self.table.pod.expr_node(expr).map(|(v, _)| v)? {
            ExprView::StructInit { struct_name, .. } => self.lookup_struct(struct_name).map(|(i, _)| i),
            ExprView::Var(sym) => self.local_structs.get(&sym).copied(),
            ExprView::ArrayIndex { base, .. } => {
                let elem_ty = self.vec_vars.get(&base)?;
                match elem_ty.classify() {
                    TypeKind::Struct(sidx) => Some(sidx),
                    _ => None,
                }
            }
            ExprView::Call { callee, .. } => {
                let f = self.table.functions.iter().find(|f| f.name == callee)?;
                match f.return_ty.classify() {
                    TypeKind::Struct(sidx) => Some(sidx),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn infer_expr_type_hint(&self, expr: ExprId) -> TypeId {
        if let Some(sidx) = self.infer_expr_struct_idx(expr) {
            return TypeId::struct_type(sidx as u32);
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::EnumInit { enum_name, .. }) => self
                .lookup_enum(enum_name)
                .map(|(i, _)| TypeId::enum_type(i as u32))
                .unwrap_or(TypeId::I32),
            Some(e) if self.is_string_expr_view(e) => TypeId::STRING,
            _ => TypeId::I32,
        }
    }

    fn is_string_expr_view(&self, view: ExprView) -> bool {
        match view {
            ExprView::Var(sym) => self.string_vars.contains(&sym),
            ExprView::Borrow { target, .. } => self.string_vars.contains(&target),
            ExprView::Call { callee, .. } => matches!(
                self.table.symbols.resolve(callee),
                "String::new" | "String::from" | "to_string"
            ),
            _ => false,
        }
    }

    fn is_string_expr(&self, expr: ExprId) -> bool {
        self.table
            .pod
            .expr_node(expr)
            .map(|(v, _)| self.is_string_expr_view(v))
            .unwrap_or(false)
    }

    fn infer_vec_pop_elem_ty(&self, expr: ExprId) -> Option<TypeId> {
        if let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(expr) {
            if self.table.symbols.resolve(callee) == "Vec::pop" && arg_count >= 1 {
                let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                if let Some((ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }, _)) =
                    self.table.pod.expr_node(recv)
                {
                    return self.vec_vars.get(&sym).copied();
                }
            }
        }
        None
    }

    fn is_vec_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.vec_vars.contains_key(&sym),
            Some(ExprView::Call { callee, .. }) => {
                let cname = self.table.symbols.resolve(callee);
                cname == "Vec::new" || cname == "Vec::with_capacity"
            }
            _ => false,
        }
    }

    fn is_result_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.result_vars.contains(&sym),
            Some(ExprView::EnumInit { enum_name, .. }) => {
                self.table.symbols.resolve(enum_name) == "Result"
            }
            Some(ExprView::Call { callee, .. }) => self
                .table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .and_then(|f| match f.return_ty.classify() {
                    TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                    _ => None,
                })
                .map(|e| self.table.symbols.resolve(e.name) == "Result")
                .unwrap_or(false),
            _ => false,
        }
    }

    fn parse_enum_pattern(&mut self) -> (SymbolId, SymbolId, [SymbolId; 2], u8) {
        let mut enum_name = SymbolId::NONE;
        let variant_name;
        let mut bindings = [SymbolId::NONE; 2];
        let mut binding_count = 0u8;

        let p_tok = self.advance();
        let raw_first = p_tok.lexeme(self.source).to_string();
        if self.peek().kind == TokenKind::ColonColon {
            if raw_first == "Option" || raw_first == "Result" {
                let _ = ensure_builtin_enum(&mut self.table, &raw_first);
            }
            enum_name = self.table.symbols.intern(&raw_first);
            self.advance();
            let v_tok = self.expect(TokenKind::Ident, "enum variant");
            variant_name = self.intern_tok(v_tok);
        } else if let Some((e_str, v_str, _)) = resolve_prelude_variant(&raw_first) {
            let _ = ensure_builtin_enum(&mut self.table, e_str);
            enum_name = self.table.symbols.intern(e_str);
            variant_name = self.table.symbols.intern(v_str);
        } else {
            variant_name = self.table.symbols.intern(&raw_first);
        }

        if self.peek().kind == TokenKind::LParen {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let b_tok = self.expect(TokenKind::Ident, "pattern binding");
                if (binding_count as usize) < bindings.len() && b_tok.lexeme(self.source) != "_" {
                    bindings[binding_count as usize] = self.intern_tok(b_tok);
                    binding_count += 1;
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::RParen, "`)`");
        }
        (enum_name, variant_name, bindings, binding_count)
    }

    pub(super) fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
        match self.peek().kind {
            TokenKind::Semi => {
                self.advance();
            }
            TokenKind::KwPrint | TokenKind::KwPrintln => {
                let kw = self.advance();
                let newline = kw.kind == TokenKind::KwPrintln;
                self.expand_print_macro(kw, newline, out);
            }
            TokenKind::KwLoop => {
                let kw = self.advance();
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), kw.span);
                let (items, blk_span) = self.parse_stmt_vec();
                let (body_start, body_len) = self.table.pod.push_stmts(&items);
                out.push((
                    StmtView::While {
                        cond,
                        body_start,
                        body_len,
                    },
                    Span::new(kw.span.start, blk_span.end),
                ));
            }
            TokenKind::KwFor => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let var_tok = self.expect(TokenKind::Ident, "loop variable");
                let var_sym = self.intern_tok(var_tok);
                self.expect(TokenKind::KwIn, "`in`");
                let start_or_coll = self.parse_expr(0);

                if self.peek().kind == TokenKind::LBrace {
                    let coll_sym = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
                        Some(ExprView::Borrow { target, .. } | ExprView::Var(target)) => target,
                        _ => var_sym,
                    };
                    let idx_sym = self.fresh_synth_sym("for_idx");
                    let cur_sym = self.fresh_synth_sym("for_cur");
                    let end_sym = self.fresh_synth_sym("for_end");
                    let is_slice = self.slice_vars.contains(&coll_sym);
                    let elem_ty = if is_slice {
                        TypeId::I32
                    } else {
                        self.vec_vars.get(&coll_sym).copied().unwrap_or(TypeId::I32)
                    };
                    let prev_local_struct = self.local_structs.get(&var_sym).copied();
                    if let TypeKind::Struct(sidx) = elem_ty.classify() {
                        self.local_structs.insert(var_sym, sidx);
                    }
                    let (user_body, blk_span) = self.parse_stmt_vec();
                    if let Some(prev_s) = prev_local_struct {
                        self.local_structs.insert(var_sym, prev_s);
                    } else if matches!(elem_ty.classify(), TypeKind::Struct(_)) {
                        self.local_structs.remove(&var_sym);
                    }
                    emit_for_collection_loop(
                        &mut self.table,
                        coll_sym,
                        is_slice,
                        elem_ty,
                        var_sym,
                        idx_sym,
                        cur_sym,
                        end_sym,
                        user_body,
                        var_tok.span,
                        Span::new(kw.span.start, blk_span.end),
                        out,
                    );
                    return;
                }

                let inclusive = if self.peek().kind == TokenKind::DotDotEq {
                    self.advance();
                    true
                } else {
                    self.expect(TokenKind::DotDot, "`..`");
                    false
                };
                let end_expr = self.parse_expr(0);
                let cur_sym = self.fresh_synth_sym("for_cur");
                let end_sym = self.fresh_synth_sym("for_end");
                let (user_body, blk_span) = self.parse_stmt_vec();
                emit_for_range_loop(
                    &mut self.table,
                    var_sym,
                    cur_sym,
                    end_sym,
                    start_or_coll,
                    end_expr,
                    inclusive,
                    user_body,
                    var_tok.span,
                    Span::new(kw.span.start, blk_span.end),
                    out,
                );
            }
            TokenKind::KwWhile => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::KwLet {
                    self.advance();
                    let (enum_sym, var_sym, binds, b_cnt) = self.parse_enum_pattern();
                    self.expect(TokenKind::Eq, "`=`");
                    let scrut_expr = self.parse_expr(0);
                    let bind_ty = self.infer_vec_pop_elem_ty(scrut_expr).unwrap_or(TypeId::I32);
                    let prev_bind_struct = if binds[0] != SymbolId::NONE {
                        self.local_structs.get(&binds[0]).copied()
                    } else {
                        None
                    };
                    if let TypeKind::Struct(sidx) = bind_ty.classify() {
                        if binds[0] != SymbolId::NONE {
                            self.local_structs.insert(binds[0], sidx);
                        }
                    }
                    let scrut_sym = self.fresh_synth_sym("wlet_scrut");
                    let (user_body, blk_span) = self.parse_stmt_vec();
                    if binds[0] != SymbolId::NONE {
                        if let Some(prev_s) = prev_bind_struct {
                            self.local_structs.insert(binds[0], prev_s);
                        } else if matches!(bind_ty.classify(), TypeKind::Struct(_)) {
                            self.local_structs.remove(&binds[0]);
                        }
                    }
                    emit_while_let_loop(
                        &mut self.table,
                        scrut_sym,
                        scrut_expr,
                        enum_sym,
                        var_sym,
                        binds,
                        b_cnt,
                        bind_ty,
                        user_body,
                        kw.span,
                        Span::new(kw.span.start, blk_span.end),
                        out,
                    );
                    return;
                }
                let cond = self.parse_expr(0);
                let (items, blk_span) = self.parse_stmt_vec();
                let (body_start, body_len) = self.table.pod.push_stmts(&items);
                out.push((StmtView::While { cond, body_start, body_len }, Span::new(kw.span.start, blk_span.end)));
            }
            TokenKind::KwIf => {
                let kw = self.advance();
                let mut if_let_extractors = Vec::new();
                let mut if_let_bind_ty = TypeId::I32;
                let mut if_let_bound_sym = SymbolId::NONE;
                let mut prev_if_bind_struct = None;
                let cond = if self.peek().kind == TokenKind::KwLet {
                    self.advance();
                    let (enum_sym, var_sym, binds, b_cnt) = self.parse_enum_pattern();
                    self.expect(TokenKind::Eq, "`=`");
                    let scrut_expr = self.parse_expr(0);
                    if_let_bind_ty = self.infer_vec_pop_elem_ty(scrut_expr).unwrap_or(TypeId::I32);
                    if_let_bound_sym = binds[0];
                    if if_let_bound_sym != SymbolId::NONE {
                        prev_if_bind_struct = self.local_structs.get(&if_let_bound_sym).copied();
                        if let TypeKind::Struct(sidx) = if_let_bind_ty.classify() {
                            self.local_structs.insert(if_let_bound_sym, sidx);
                        }
                    }
                    let scrut_sym = self.fresh_synth_sym("iflet_scrut");
                    out.push((
                        StmtView::Let {
                            name: scrut_sym,
                            mutable: false,
                            ty: TypeId::UNKNOWN,
                            init: scrut_expr,
                        },
                        kw.span,
                    ));
                    let (bool_cond, exts) = build_if_let_parts(
                        &mut self.table,
                        scrut_sym,
                        enum_sym,
                        var_sym,
                        binds,
                        b_cnt,
                        kw.span,
                    );
                    if_let_extractors = exts;
                    bool_cond
                } else {
                    self.parse_expr(0)
                };
                let (mut then_items, then_span) = self.parse_stmt_vec();
                if if_let_bound_sym != SymbolId::NONE {
                    if let Some(prev_s) = prev_if_bind_struct {
                        self.local_structs.insert(if_let_bound_sym, prev_s);
                    } else if matches!(if_let_bind_ty.classify(), TypeKind::Struct(_)) {
                        self.local_structs.remove(&if_let_bound_sym);
                    }
                }
                if !if_let_extractors.is_empty() {
                    let mut prefix_lets = Vec::with_capacity(if_let_extractors.len());
                    for (bsym, ext_e) in if_let_extractors {
                        prefix_lets.push((
                            StmtView::Let {
                                name: bsym,
                                mutable: true,
                                ty: if_let_bind_ty,
                                init: ext_e,
                            },
                            kw.span,
                        ));
                    }
                    prefix_lets.extend(then_items);
                    then_items = prefix_lets;
                }
                let then_len = then_items.len() as u16;
                let mut else_len = 0u16;
                let mut end_pos = then_span.end;
                if self.peek().kind == TokenKind::KwElse {
                    self.advance();
                    let (else_items, else_span) = if self.peek().kind == TokenKind::KwIf {
                        let mut nested = Vec::new();
                        self.parse_stmt_into(&mut nested);
                        let sp_end = nested.last().map(|x| x.1.end).unwrap_or(then_span.end);
                        (nested, Span::new(kw.span.start, sp_end))
                    } else {
                        self.parse_stmt_vec()
                    };
                    else_len = else_items.len() as u16;
                    end_pos = else_span.end;
                    then_items.extend(else_items);
                }
                let (then_start, _) = self.table.pod.push_stmts(&then_items);
                out.push((
                    StmtView::IfStmt {
                        cond,
                        then_start,
                        then_len,
                        else_len,
                    },
                    Span::new(kw.span.start, end_pos),
                ));
            }
            TokenKind::KwLet => {
                let kw = self.advance();
                let mut mutable = false;
                if self.peek().kind == TokenKind::KwMut {
                    mutable = true;
                    self.advance();
                }
                let name_tok = self.expect(TokenKind::Ident, "variable name");
                let name = self.intern_tok(name_tok);
                let mut ty = TypeId::UNKNOWN;
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    ty = self.parse_type();
                }
                self.expect(TokenKind::Eq, "`=`");

                // Expand `let [mut] v = vec![...];` directly into `Vec::new()` + `Vec::push(...)`
                if self.peek().kind == TokenKind::Ident
                    && self.peek().lexeme(self.source) == "vec"
                    && self.peek_n(1).kind == TokenKind::Bang
                    && self.peek_n(2).kind == TokenKind::LBracket
                {
                    let m_tok = self.advance();
                    self.advance();
                    self.advance();
                    let new_callee = self.table.symbols.intern("Vec::new");
                    let init_call = self.table.pod.push_expr(
                        ExprView::Call { callee: new_callee, list_start: 0, arg_count: 0 },
                        m_tok.span,
                    );
                    let mut elems = Vec::new();
                    let mut repeat_spec: Option<(ExprId, ExprId)> = None;
                    if self.peek().kind != TokenKind::RBracket {
                        let first = self.parse_expr(0);
                        if self.peek().kind == TokenKind::Semi {
                            self.advance();
                            repeat_spec = Some((first, self.parse_expr(0)));
                        } else {
                            elems.push(first);
                            while self.peek().kind == TokenKind::Comma {
                                self.advance();
                                if self.peek().kind == TokenKind::RBracket {
                                    break;
                                }
                                elems.push(self.parse_expr(0));
                            }
                        }
                    }
                    self.expect(TokenKind::RBracket, "`]`");
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    let elem_ty = match ty.classify() {
                        TypeKind::Vec(e) => e,
                        _ => repeat_spec
                            .map(|(v, _)| self.infer_expr_type_hint(v))
                            .or_else(|| elems.first().map(|&v| self.infer_expr_type_hint(v)))
                            .unwrap_or(TypeId::I32),
                    };
                    self.vec_vars.insert(name, elem_ty);
                    let vec_ty = TypeId::vec_of(elem_ty);
                    let full_sp = Span::new(kw.span.start, semi.span.end);
                    out.push((StmtView::Let { name, mutable, ty: vec_ty, init: init_call }, full_sp));
                    if let Some((val_e, cnt_e)) = repeat_spec {
                        let (i_s, c_s, e_s) = (self.fresh_synth_sym("vr_i"), self.fresh_synth_sym("vr_c"), self.fresh_synth_sym("vr_e"));
                        let z = self.table.pod.push_expr(ExprView::IntLit(0), m_tok.span);
                        let push_st = emit_vec_push_stmt(&mut self.table, name, val_e, m_tok.span);
                        emit_for_range_loop(&mut self.table, i_s, c_s, e_s, z, cnt_e, false, vec![push_st], m_tok.span, full_sp, out);
                    } else {
                        for el in elems {
                            out.push(emit_vec_push_stmt(&mut self.table, name, el, m_tok.span));
                        }
                    }
                    return;
                }

                if self.peek().kind == TokenKind::KwMove {
                    self.advance();
                    let src_tok = self.expect(TokenKind::Ident, "moved variable");
                    let source = self.intern_tok(src_tok);
                    if let Some(&sidx) = self.local_structs.get(&source) {
                        self.local_structs.insert(name, sidx);
                    }
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::Move { source, dest: name }, Span::new(kw.span.start, semi.span.end)));
                    return;
                }

                let init = self.parse_expr(0);

                // Standard Rust non-`Copy` struct move semantics: `let p2 = p1;`
                if let Some((ExprView::Var(src_sym), _)) = self.table.pod.expr_node(init) {
                    if let Some(&sidx) = self.local_structs.get(&src_sym) {
                        self.local_structs.insert(name, sidx);
                        if !self.table.structs.get(sidx).map(|d| d.is_copy).unwrap_or(false) {
                            let semi = self.expect(TokenKind::Semi, "`;`");
                            out.push((StmtView::Move { source: src_sym, dest: name }, Span::new(kw.span.start, semi.span.end)));
                            return;
                        }
                    }
                }

                if let TypeKind::Struct(sidx) = ty.classify() {
                    self.local_structs.insert(name, sidx);
                } else if let Some(sidx) = self.infer_expr_struct_idx(init) {
                    self.local_structs.insert(name, sidx);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::struct_type(sidx as u32);
                    }
                }
                if matches!(ty.classify(), TypeKind::Vec(_)) || self.is_vec_expr(init) {
                    let elem_ty = match ty.classify() {
                        TypeKind::Vec(e) => e,
                        _ => TypeId::I32,
                    };
                    self.vec_vars.insert(name, elem_ty);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::vec_of(elem_ty);
                    }
                }
                if ty == TypeId::STRING || self.is_string_expr(init) {
                    self.string_vars.insert(name);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::STRING;
                    }
                }
                if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                    self.table.pod.expr_node(init)
                {
                    if self.table.symbols.resolve(callee) == "String::as_bytes" && arg_count >= 1 {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some((ExprView::Var(str_sym), _)) = self.table.pod.expr_node(recv) {
                            self.bytes_alias_str.insert(name, str_sym);
                        }
                    }
                }
                if self.is_result_expr(init)
                    || matches!(ty.classify(), TypeKind::Enum(eidx) if self.table.enums.get(eidx).map(|e| self.table.symbols.resolve(e.name) == "Result").unwrap_or(false))
                {
                    self.result_vars.insert(name);
                }
                if ty == TypeId::BYTES
                    || ty == TypeId::STR
                    || matches!(
                        self.table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. })
                    )
                {
                    self.slice_vars.insert(name);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::BYTES;
                    }
                }
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Let { name, mutable, ty, init }, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwBreak => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Break, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwContinue => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Continue, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwReturn => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::Semi {
                    let semi = self.advance();
                    let zero = self.table.pod.push_expr(ExprView::IntLit(0), kw.span);
                    out.push((
                        StmtView::Return(zero),
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }
                let val = self.parse_expr(0);
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, semi.span.end),
                ));
            }
            TokenKind::Star => {
                let st = self.advance();
                let ptr_tok = self.expect(TokenKind::Ident, "pointer variable");
                let target = self.intern_tok(ptr_tok);
                let assign_op = self.advance();
                let rhs = self.parse_expr(0);
                let value = match assign_op.kind {
                    TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                        let ptr_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                        let deref_lhs = self.table.pod.push_expr(ExprView::Deref(ptr_var), ptr_tok.span);
                        let bop = match assign_op.kind {
                            TokenKind::PlusEq => BinaryOp::Add,
                            TokenKind::MinusEq => BinaryOp::Sub,
                            _ => BinaryOp::Mul,
                        };
                        self.table.pod.push_expr(
                            ExprView::Binary {
                                op: bop,
                                lhs: deref_lhs,
                                rhs,
                            },
                            Span::new(st.span.start, self.span_of(rhs).end),
                        )
                    }
                    _ => rhs,
                };
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::DerefAssign { target, value },
                    Span::new(st.span.start, semi.span.end),
                ));
            }
            TokenKind::Ident => {
                if self.peek_n(1).kind == TokenKind::Bang && self.peek().lexeme(self.source) == "assert_eq" {
                    let kw = self.advance();
                    self.advance();
                    self.expect(TokenKind::LParen, "`(`");
                    let lhs = self.parse_expr(0);
                    self.expect(TokenKind::Comma, "`,`");
                    let rhs = self.parse_expr(0);
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                            self.advance();
                        }
                    }
                    self.expect(TokenKind::RParen, "`)`");
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push(build_assert_eq_stmt(
                        &mut self.table,
                        lhs,
                        rhs,
                        kw.span,
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }

                let next_k = self.peek_n(1).kind;
                if matches!(
                    next_k,
                    TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                ) {
                    let t_tok = self.advance();
                    let target = self.intern_tok(t_tok);
                    let op_tok = self.advance();
                    let rhs = self.parse_expr(0);
                    let value = self.fold_compound_rhs(op_tok.kind, ExprView::Var(target), t_tok.span, rhs);
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::Assign { target, value }, Span::new(t_tok.span.start, semi.span.end)));
                    return;
                }

                if self.peek_n(1).kind == TokenKind::Dot
                    && self.peek_n(2).kind == TokenKind::Ident
                    && matches!(
                        self.peek_n(3).kind,
                        TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                    )
                {
                    let b_tok = self.advance();
                    let base = self.intern_tok(b_tok);
                    self.advance();
                    let f_tok = self.advance();
                    let field = self.intern_tok(f_tok);
                    let op_tok = self.advance();
                    let rhs = self.parse_expr(0);
                    let value = if op_tok.kind == TokenKind::Eq {
                        rhs
                    } else {
                        let base_expr = self.table.pod.push_expr(ExprView::Var(base), b_tok.span);
                        self.fold_compound_rhs(
                            op_tok.kind,
                            ExprView::FieldAccess { base: base_expr, field },
                            Span::new(b_tok.span.start, f_tok.span.end),
                            rhs,
                        )
                    };
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::FieldAssign { base, field, value }, Span::new(b_tok.span.start, semi.span.end)));
                    return;
                }

                if self.peek_n(1).kind == TokenKind::LBracket {
                    let saved = self.cursor;
                    let b_tok = self.advance();
                    let base = self.intern_tok(b_tok);
                    self.advance();
                    let index = self.parse_expr(0);
                    if self.peek().kind == TokenKind::RBracket
                        && matches!(
                            self.peek_n(1).kind,
                            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                        )
                    {
                        self.advance();
                        let op_tok = self.advance();
                        let rhs = self.parse_expr(0);
                        let value = if op_tok.kind == TokenKind::Eq {
                            rhs
                        } else {
                            self.fold_compound_rhs(op_tok.kind, ExprView::ArrayIndex { base, index }, b_tok.span, rhs)
                        };
                        let semi = self.expect(TokenKind::Semi, "`;`");
                        out.push((StmtView::IndexAssign { base, index, value }, Span::new(b_tok.span.start, semi.span.end)));
                        return;
                    }
                    self.cursor = saved;
                }

                self.parse_tail_or_expr_stmt(out);
            }
            _ => {
                self.parse_tail_or_expr_stmt(out);
            }
        }
    }

    fn fold_compound_rhs(
        &mut self,
        op_kind: TokenKind,
        lhs_view: ExprView,
        lhs_span: Span,
        rhs: ExprId,
    ) -> ExprId {
        let bop = match op_kind {
            TokenKind::PlusEq => BinaryOp::Add,
            TokenKind::MinusEq => BinaryOp::Sub,
            TokenKind::StarEq => BinaryOp::Mul,
            _ => return rhs,
        };
        let lhs_id = self.table.pod.push_expr(lhs_view, lhs_span);
        let sp = Span::new(lhs_span.start, self.span_of(rhs).end);
        self.table
            .pod
            .push_expr(ExprView::Binary { op: bop, lhs: lhs_id, rhs }, sp)
    }

    fn parse_tail_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let expr = self.parse_expr(0);
        let sp = self.span_of(expr);
        if self.peek().kind == TokenKind::Semi {
            let semi = self.advance();
            if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                self.table.pod.expr_node(expr)
            {
                if self.table.symbols.resolve(callee) == "process_exit" && arg_count >= 1 {
                    let code_expr = self.table.pod.expr_list(list_start, arg_count)[0];
                    out.push((StmtView::Return(code_expr), Span::new(sp.start, semi.span.end)));
                    return;
                }
            }
            out.push((StmtView::Expr(expr), Span::new(sp.start, semi.span.end)));
        } else if self.current_return_ty == TypeId::UNIT {
            out.push((StmtView::Expr(expr), sp));
        } else {
            out.push((StmtView::Return(expr), sp));
        }
    }

    fn parse_expr(&mut self, min_prec: u8) -> ExprId {
        let mut lhs = self.parse_postfix();
        loop {
            let cur = self.peek();
            if cur.kind == TokenKind::PipePipe && 1 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(2);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(raw_rhs).end);
                lhs = build_short_circuit_expr(&mut self.table, true, lhs, raw_rhs, cur.span, sp);
                continue;
            }
            if cur.kind == TokenKind::AmpAmp && 2 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(3);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(raw_rhs).end);
                lhs = build_short_circuit_expr(&mut self.table, false, lhs, raw_rhs, cur.span, sp);
                continue;
            }
            let Some((op, prec)) = token_binop_prec(cur.kind) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(prec + 1);
            let sp = Span::new(self.span_of(lhs).start, self.span_of(rhs).end);
            lhs = self.table.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp);
        }
        lhs
    }

    fn is_slice_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. }) => true,
            Some(ExprView::Var(sym)) => self.slice_vars.contains(&sym),
            _ => false,
        }
    }

    fn parse_postfix(&mut self) -> ExprId {
        let mut expr = self.parse_prefix();
        loop {
            match self.peek().kind {
                TokenKind::Question => {
                    let q_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, q_tok.span.end);
                    expr = self.table.pod.push_expr(ExprView::Try(expr), sp);
                }
                TokenKind::KwAs => {
                    self.advance();
                    let ty_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, ty_tok.span.end);
                    if ty_tok.lexeme(self.source) == "u8" {
                        let mask = self.table.pod.push_expr(ExprView::IntLit(0xFF), ty_tok.span);
                        expr = self
                            .table
                            .pod
                            .push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: expr, rhs: mask }, sp);
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let f_tok = self.expect(TokenKind::Ident, "field or method name");
                    let mname = f_tok.lexeme(self.source);
                    if self.peek().kind == TokenKind::LParen {
                        let (args, rp_end) = self.parse_paren_args();
                        let sp = Span::new(self.span_of(expr).start, rp_end);

                        if mname == "len" && args.is_empty() && self.is_slice_expr(expr) {
                            expr = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
                            continue;
                        }
                        if mname == "is_empty" && args.is_empty() && self.is_slice_expr(expr) {
                            let slen = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
                            let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                            expr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z }, sp);
                            continue;
                        }
                        if mname == "as_bytes" && args.is_empty() {
                            if self.is_string_expr(expr) {
                                expr = self.push_recv_call("String::as_bytes", expr, &[], sp);
                            }
                            continue;
                        }

                        if self.is_string_expr(expr)
                            && matches!(mname, "push_str" | "push" | "len" | "is_empty" | "clear")
                        {
                            if mname == "is_empty" {
                                let slen = self.push_recv_call("String::len", expr, &[], sp);
                                let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                expr = self.table.pod.push_expr(
                                    ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z },
                                    sp,
                                );
                                continue;
                            }
                            let mapped = if mname == "push" {
                                "String::push_byte".to_string()
                            } else {
                                format!("String::{}", mname)
                            };
                            expr = self.push_recv_call(&mapped, expr, &args, sp);
                            continue;
                        }

                        if args.is_empty() && matches!(mname, "len" | "is_empty") {
                            if let Some((ExprView::Var(bs), _)) = self.table.pod.expr_node(expr) {
                                if let Some(&str_sym) = self.bytes_alias_str.get(&bs) {
                                    let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                                    let slen = self.push_recv_call("String::len", s_var, &[], sp);
                                    if mname == "is_empty" {
                                        let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                        expr = self.table.pod.push_expr(
                                            ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z },
                                            sp,
                                        );
                                    } else {
                                        expr = slen;
                                    }
                                    continue;
                                }
                            }
                        }

                        if self.is_vec_expr(expr) && matches!(mname, "push" | "pop" | "len" | "is_empty" | "clear") {
                            if mname == "pop" {
                                let _ = ensure_builtin_enum(&mut self.table, "Option");
                            }
                            if mname == "is_empty" {
                                let vlen = self.push_recv_call("Vec::len", expr, &[], sp);
                                let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                expr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: vlen, rhs: z }, sp);
                                continue;
                            }
                            expr = self.push_recv_call(&format!("Vec::{}", mname), expr, &args, sp);
                            continue;
                        }

                        if matches!(mname, "is_some" | "is_none" | "is_ok" | "is_err" | "unwrap" | "unwrap_or") {
                            let is_res = self.is_result_expr(expr);
                            let bind_sym = self.fresh_synth_sym("adt_v");
                            if let Some(sugared) = lower_adt_method_sugar(&mut self.table, expr, mname, args.first().copied(), is_res, sp, bind_sym) {
                                expr = sugared;
                                continue;
                            }
                        }

                        let struct_prefix = self
                            .infer_expr_struct_idx(expr)
                            .and_then(|sidx| self.table.structs.get(sidx))
                            .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                            .or_else(|| {
                                let suffix = format!("::{}", mname);
                                self.table.functions.iter().find_map(|f| self.table.symbols.resolve(f.name).strip_suffix(&suffix).map(|s| s.to_string()))
                            })
                            .unwrap_or_else(|| "Self".to_string());

                        expr = self.push_recv_call(&format!("{}::{}", struct_prefix, mname), expr, &args, sp);
                    } else {
                        let field = self.intern_tok(f_tok);
                        let sp = Span::new(self.span_of(expr).start, f_tok.span.end);
                        expr = self.table.pod.push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                    }
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr(0);
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    let sp = Span::new(self.span_of(expr).start, rb.span.end);
                    match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                        Some(ExprView::Call { callee, list_start, arg_count })
                            if self.table.symbols.resolve(callee) == "String::as_bytes"
                                && arg_count >= 1 =>
                        {
                            let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                            expr = self.push_recv_call("String::byte_at", recv, &[index], sp);
                        }
                        Some(ExprView::Var(bs)) if self.bytes_alias_str.contains_key(&bs) => {
                            let str_sym = self.bytes_alias_str[&bs];
                            let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                            expr = self.push_recv_call("String::byte_at", s_var, &[index], sp);
                        }
                        Some(ExprView::Var(sym)) if !self.slice_vars.contains(&sym) => {
                            expr = self.table.pod.push_expr(ExprView::ArrayIndex { base: sym, index }, sp);
                        }
                        _ => {
                            expr = self.table.pod.push_expr(ExprView::SliceIndex { base: expr, index }, sp);
                        }
                    }
                }
                _ => break,
            }
        }
        expr
    }

    fn parse_match_expr(&mut self, kw_tok: Token) -> ExprId {
        let scrutinee = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let mut arms = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let pat_start = self.peek().span.start;
            let mut enum_name = SymbolId::NONE;
            let mut variant_name = SymbolId::NONE;
            let mut is_wildcard = false;
            let mut bindings = [SymbolId::NONE; 2];
            let mut binding_count = 0u8;

            match self.peek().kind {
                TokenKind::Ident if self.peek().lexeme(self.source) == "_" => {
                    self.advance();
                    is_wildcard = true;
                }
                TokenKind::IntLit(v) => {
                    self.advance();
                    variant_name = self.table.symbols.intern(&v.to_string());
                }
                TokenKind::Minus => {
                    self.advance();
                    if let TokenKind::IntLit(v) = self.peek().kind {
                        self.advance();
                        variant_name = self.table.symbols.intern(&(-v).to_string());
                    }
                }
                TokenKind::Ident => {
                    let (en, vn, bds, cnt) = self.parse_enum_pattern();
                    enum_name = en;
                    variant_name = vn;
                    bindings = bds;
                    binding_count = cnt;
                }
                _ => {
                    self.advance();
                    is_wildcard = true;
                }
            }

            self.expect(TokenKind::FatArrow, "`=>`");
            let body = if self.peek().kind == TokenKind::LBrace {
                self.advance();
                let inner = self.parse_expr(0);
                self.expect(TokenKind::RBrace, "`}`");
                inner
            } else {
                self.parse_expr(0)
            };
            let arm_end = self.span_of(body).end;
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }

            arms.push(MatchArm {
                enum_name,
                variant_name,
                is_wildcard,
                bindings,
                binding_count,
                body,
                span: Span::new(pat_start, arm_end),
            });
        }

        let rb = self.expect(TokenKind::RBrace, "`}`");
        let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
        self.table.pod.push_expr(
            ExprView::Match { scrutinee, arm_start, arm_count },
            Span::new(kw_tok.span.start, rb.span.end),
        )
    }

    fn parse_prefix(&mut self) -> ExprId {
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit(v) => self.table.pod.push_expr(ExprView::IntLit(v), tok.span),
            TokenKind::KwTrue => self.table.pod.push_expr(ExprView::BoolLit(true), tok.span),
            TokenKind::KwFalse => self.table.pod.push_expr(ExprView::BoolLit(false), tok.span),
            TokenKind::StrLit => {
                let sym = self.table.symbols.intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::StrLit(sym), tok.span)
            }
            TokenKind::ByteStrLit => {
                let sym = self.table.symbols.intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::ByteStrLit(sym), tok.span)
            }
            TokenKind::KwMatch => self.parse_match_expr(tok),
            TokenKind::LBracket => {
                if self.peek().kind == TokenKind::RBracket {
                    let rb = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::ArrayLit { list_start: 0, list_len: 0 },
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
                let first = self.parse_expr(0);
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    let n_tok = self.advance();
                    let count = match n_tok.kind {
                        TokenKind::IntLit(n) if n > 0 => n as usize,
                        TokenKind::Ident => {
                            let s = self.intern_tok(n_tok);
                            self.const_values.get(&s).copied().unwrap_or(1).max(1) as usize
                        }
                        _ => 1,
                    };
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    let items = vec![first; count];
                    let (list_start, list_len) = self.table.pod.push_expr_list(&items);
                    return self.table.pod.push_expr(
                        ExprView::ArrayLit { list_start, list_len },
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
                let mut items = vec![first];
                while self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == TokenKind::RBracket {
                        break;
                    }
                    items.push(self.parse_expr(0));
                }
                let rb = self.expect(TokenKind::RBracket, "`]`");
                let (list_start, list_len) = self.table.pod.push_expr_list(&items);
                self.table.pod.push_expr(
                    ExprView::ArrayLit { list_start, list_len },
                    Span::new(tok.span.start, rb.span.end),
                )
            }
            TokenKind::Bang => {
                let rhs = self.parse_postfix();
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: rhs, rhs: zero }, sp)
            }
            TokenKind::Minus => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let rhs = self.parse_postfix();
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: zero, rhs }, sp)
            }
            TokenKind::Amp => {
                let kind = if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                    BorrowKind::Mutable
                } else {
                    BorrowKind::Shared
                };
                let t_tok = self.expect(TokenKind::Ident, "borrowed target");
                let target = self.intern_tok(t_tok);
                if self.peek().kind == TokenKind::Dot {
                    self.advance();
                    let f_tok = self.expect(TokenKind::Ident, "struct field");
                    let field = self.intern_tok(f_tok);
                    self.table.pod.push_expr(
                        ExprView::BorrowField { kind, base: target, field },
                        Span::new(tok.span.start, f_tok.span.end),
                    )
                } else if self.peek().kind == TokenKind::LBracket {
                    self.advance();
                    let base_var = self.table.pod.push_expr(ExprView::Var(target), t_tok.span);
                    if self.peek().kind == TokenKind::DotDot {
                        self.advance();
                        let start = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                        let end = if self.peek().kind == TokenKind::RBracket {
                            self.table.pod.push_expr(ExprView::SliceLen(base_var), tok.span)
                        } else {
                            self.parse_expr(0)
                        };
                        let rb = self.expect(TokenKind::RBracket, "`]`");
                        return self.table.pod.push_expr(
                            ExprView::SubSlice { base: base_var, start, end },
                            Span::new(tok.span.start, rb.span.end),
                        );
                    }
                    let first = self.parse_expr(0);
                    if self.peek().kind == TokenKind::DotDot {
                        self.advance();
                        let end = if self.peek().kind == TokenKind::RBracket {
                            self.table.pod.push_expr(ExprView::SliceLen(base_var), tok.span)
                        } else {
                            self.parse_expr(0)
                        };
                        let rb = self.expect(TokenKind::RBracket, "`]`");
                        return self.table.pod.push_expr(
                            ExprView::SubSlice { base: base_var, start: first, end },
                            Span::new(tok.span.start, rb.span.end),
                        );
                    }
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    build_elem_borrow_expr(&mut self.table, kind, target, first, Span::new(tok.span.start, rb.span.end))
                } else {
                    self.table.pod.push_expr(
                        ExprView::Borrow { kind, target },
                        Span::new(tok.span.start, t_tok.span.end),
                    )
                }
            }
            TokenKind::Star => {
                let inner = self.parse_postfix();
                let sp = Span::new(tok.span.start, self.span_of(inner).end);
                self.table.pod.push_expr(ExprView::Deref(inner), sp)
            }
            TokenKind::LParen => {
                if self.peek().kind == TokenKind::RParen {
                    let rp = self.advance();
                    return self.table.pod.push_expr(ExprView::IntLit(0), Span::new(tok.span.start, rp.span.end));
                }
                let inner = self.parse_expr(0);
                self.expect(TokenKind::RParen, "`)`");
                inner
            }
            TokenKind::KwIf => self.parse_if_expr(tok),
            TokenKind::Ident => {
                let raw_ident = tok.lexeme(self.source);
                let resolved_ident: String = if raw_ident == "Self" {
                    self.current_impl
                        .as_ref()
                        .map(|(_, _, n)| n.clone())
                        .unwrap_or_else(|| "Self".to_string())
                } else {
                    raw_ident.to_string()
                };
                if (resolved_ident == "Option" || resolved_ident == "Result")
                    && self.peek().kind == TokenKind::ColonColon
                {
                    let _ = ensure_builtin_enum(&mut self.table, &resolved_ident);
                }
                let sym = self.table.symbols.intern(&resolved_ident);

                if self.peek().kind == TokenKind::ColonColon {
                    let mut segs = vec![resolved_ident];
                    let mut last_end = tok.span.end;
                    while self.peek().kind == TokenKind::ColonColon {
                        self.advance();
                        let sub_tok = self.expect(TokenKind::Ident, "path segment");
                        last_end = sub_tok.span.end;
                        segs.push(sub_tok.lexeme(self.source).to_string());
                    }

                    if segs.len() == 2 && self.lookup_enum(sym).is_some() {
                        let sub_sym = self.table.symbols.intern(&segs[1]);
                        let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                            self.parse_paren_args()
                        } else {
                            (Vec::new(), last_end)
                        };
                        let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                        return self.table.pod.push_expr(
                            ExprView::EnumInit { enum_name: sym, variant: sub_sym, list_start, payload_len: len.min(255) as u8 },
                            Span::new(tok.span.start, end_p),
                        );
                    }

                    if matches!(segs.first().map(|s| s.as_str()), Some("crate" | "self")) && segs.len() > 1 {
                        segs.remove(0);
                    }
                    let joined = normalize_std_path(&segs.join("::"), &self.std_fn_aliases);
                    let qual_sym = self.table.symbols.intern(&joined);
                    if self.peek().kind == TokenKind::LParen {
                        let (args, end_p) = self.parse_paren_args();
                        let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                        return self.table.pod.push_expr(
                            ExprView::Call { callee: qual_sym, list_start, arg_count },
                            Span::new(tok.span.start, end_p),
                        );
                    }
                    return self.table.pod.push_expr(ExprView::Var(qual_sym), Span::new(tok.span.start, last_end));
                }

                // Unqualified Rust Prelude constructors (`Some(v)`, `None`, `Ok(v)`, `Err(e)`)
                if let Some((e_str, v_str, takes_payload)) = resolve_prelude_variant(&resolved_ident) {
                    let _ = ensure_builtin_enum(&mut self.table, e_str);
                    let enum_sym = self.table.symbols.intern(e_str);
                    let var_sym = self.table.symbols.intern(v_str);
                    let (payloads, end_pos) = if takes_payload && self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), tok.span.end)
                    };
                    let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                    return self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: enum_sym, variant: var_sym, list_start, payload_len: len.min(255) as u8 },
                        Span::new(tok.span.start, end_pos),
                    );
                }

                if self.peek().kind == TokenKind::LParen {
                    let norm_callee = normalize_std_path(&resolved_ident, &self.std_fn_aliases);
                    let callee_sym = self.table.symbols.intern(&norm_callee);
                    let (args, end_p) = self.parse_paren_args();
                    let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                    return self.table.pod.push_expr(
                        ExprView::Call { callee: callee_sym, list_start, arg_count },
                        Span::new(tok.span.start, end_p),
                    );
                }

                if self.peek().kind == TokenKind::LBrace {
                    if let Some((_, def)) = self.lookup_struct(sym) {
                        let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                        self.advance();
                        let mut provided = Vec::new();
                        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                            let f_tok = self.expect(TokenKind::Ident, "field initializer");
                            let f_sym = self.intern_tok(f_tok);
                            let val = if self.peek().kind == TokenKind::Colon {
                                self.advance();
                                self.parse_expr(0)
                            } else {
                                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
                            };
                            provided.push((f_sym, val));
                            if self.peek().kind == TokenKind::Comma {
                                self.advance();
                            }
                        }
                        let rb = self.expect(TokenKind::RBrace, "`}`");
                        return build_ordered_struct_init(&mut self.table, sym, &expected, &provided, tok.span, Span::new(tok.span.start, rb.span.end));
                    }
                }

                if let Some(&cval) = self.const_values.get(&sym) {
                    return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
                }
                self.table.pod.push_expr(ExprView::Var(sym), tok.span)
            }
            _ => self.table.pod.push_expr(ExprView::IntLit(0), tok.span),
        }
    }

    fn push_recv_call(&mut self, callee: &str, recv: ExprId, args: &[ExprId], sp: Span) -> ExprId {
        let callee_sym = self.table.symbols.intern(callee);
        let mut full = Vec::with_capacity(1 + args.len());
        full.push(recv);
        full.extend_from_slice(args);
        let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
        self.table.pod.push_expr(ExprView::Call { callee: callee_sym, list_start, arg_count }, sp)
    }

    fn parse_paren_args(&mut self) -> (Vec<ExprId>, u32) {
        self.advance();
        let mut args = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            args.push(self.parse_expr(0));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        (args, rp.span.end)
    }

    fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
        let cond = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let then_expr = self.parse_expr(0);
        let rb_then = self.expect(TokenKind::RBrace, "`}`");
        let mut else_expr = ExprId::NONE;
        let mut has_else = false;
        let mut end_pos = rb_then.span.end;
        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                let next_kw = self.advance();
                else_expr = self.parse_if_expr(next_kw);
                has_else = true;
                end_pos = self.span_of(else_expr).end;
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                else_expr = self.parse_expr(0);
                has_else = true;
                end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
            }
        }
        self.table.pod.push_expr(
            ExprView::If { cond, then_expr, else_expr, has_else },
            Span::new(kw_tok.span.start, end_pos),
        )
    }

    pub(super) fn type_slots(&self, ty: TypeId) -> u32 {
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::ArrayI32(alen) => (alen as u32).max(1),
            TypeKind::Vec(_) => 4,
            TypeKind::Primitive(_) if ty == TypeId::STRING => 4,
            TypeKind::Primitive(_) => 1,
        }
    }

    pub(super) fn skip_angle_args(&mut self) {
        if self.peek().kind == TokenKind::Lt {
            self.advance();
            let mut depth = 1usize;
            while !self.is_eof() && depth > 0 {
                match self.advance().kind {
                    TokenKind::Lt => depth += 1,
                    TokenKind::Gt => depth -= 1,
                    TokenKind::Shr => depth = depth.saturating_sub(2),
                    _ => {}
                }
            }
        }
    }

    pub(super) fn parse_type(&mut self) -> TypeId {
        if self.peek().kind == TokenKind::LParen && self.peek_n(1).kind == TokenKind::RParen {
            self.advance();
            self.advance();
            return TypeId::UNIT;
        }
        if self.peek().kind == TokenKind::Amp {
            self.advance();
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
                let inner = self.parse_type();
                if matches!(
                    inner.classify(),
                    TypeKind::Vec(_) | TypeKind::Struct(_) | TypeKind::Enum(_)
                ) || inner == TypeId::STRING
                {
                    return inner;
                }
                return TypeId::MUT_REF_I32;
            }
            if self.peek().kind == TokenKind::LBracket {
                self.advance();
                let elem_tok = self.advance();
                let is_u8 = elem_tok.lexeme(self.source) == "u8";
                self.expect(TokenKind::RBracket, "`]`");
                if is_u8 {
                    return TypeId::BYTES;
                }
                return TypeId::REF_I32;
            }
            if self.peek().kind == TokenKind::Ident && self.peek().lexeme(self.source) == "str" {
                self.advance();
                return TypeId::STR;
            }
            let inner = self.parse_type();
            if matches!(
                inner.classify(),
                TypeKind::Vec(_) | TypeKind::Struct(_) | TypeKind::Enum(_)
            ) || inner == TypeId::STRING
            {
                return inner;
            }
            return TypeId::REF_I32;
        }
        if self.peek().kind == TokenKind::LBracket {
            self.advance();
            let _ = self.parse_type();
            self.expect(TokenKind::Semi, "`;`");
            let len_tok = self.advance();
            let len = match len_tok.kind {
                TokenKind::IntLit(n) if n > 0 => n as u32,
                TokenKind::Ident => {
                    let s = self.intern_tok(len_tok);
                    self.const_values.get(&s).copied().unwrap_or(1).max(1) as u32
                }
                _ => 1,
            };
            self.expect(TokenKind::RBracket, "`]`");
            return TypeId::array_i32(len);
        }
        let tok = self.advance();
        let raw_ty = tok.lexeme(self.source);
        if raw_ty == "Vec" {
            let elem_ty = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let inner = self.parse_type();
                if self.peek().kind == TokenKind::Gt {
                    self.advance();
                } else {
                    while !self.is_eof() && self.peek().kind != TokenKind::Gt {
                        self.advance();
                    }
                    if self.peek().kind == TokenKind::Gt {
                        self.advance();
                    }
                }
                inner
            } else {
                TypeId::I32
            };
            return TypeId::vec_of(elem_ty);
        }
        self.skip_angle_args();
        match raw_ty {
            "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "isize" | "usize" | "char" => {
                TypeId::I32
            }
            "i64" | "u64" => TypeId::I64,
            "bool" => TypeId::BOOL,
            "str" => TypeId::STR,
            "String" => TypeId::STRING,
            "Option" => {
                let idx = ensure_builtin_enum(&mut self.table, "Option");
                TypeId::enum_type(idx as u32)
            }
            "Result" => {
                let idx = ensure_builtin_enum(&mut self.table, "Result");
                TypeId::enum_type(idx as u32)
            }
            "T" => TypeId::GENERIC_T,
            "()" => TypeId::UNIT,
            "Self" => {
                if let Some((sidx, _, _)) = &self.current_impl {
                    TypeId::struct_type(*sidx as u32)
                } else {
                    TypeId::UNIT
                }
            }
            other => {
                let sym = self.table.symbols.intern(other);
                if let Some((i, _)) = self.lookup_struct(sym) {
                    return TypeId::struct_type(i as u32);
                }
                if let Some((i, _)) = self.lookup_enum(sym) {
                    return TypeId::enum_type(i as u32);
                }
                TypeId::UNIT
            }
        }
    }

    pub(super) fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let lb = self.expect(TokenKind::LBrace, "`{`");
        let mut items = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.parse_stmt_into(&mut items);
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (items, Span::new(lb.span.start, rb.span.end))
    }
}
