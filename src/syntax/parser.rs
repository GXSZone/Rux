//! # DP2 `syntax::parser` — Standard Rust (`.rs`) Recursive-Descent & Pratt Parser Emitting 16B POD Nodes
//!
//! Parses standard Rust modules (`mod`, `use`, `pub`, `const`, `#[derive(Copy)]`), `struct` & `impl` blocks
//! (`Self`, `&self`, `&mut self`), tagged `enum` & `match`, zero-overhead `println!` / `print!` formatting,
//! `for i in a..b` / `loop` / `while` / `break` / `continue`, `as` casts, and automatic non-`Copy` moves.

use crate::core::pod_ast::{
    AstTable, ConstDef, EnumDef, EnumVariantDef, ExprView, FunctionDef, ImportDecl, MatchArm,
    StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::macros::{emit_formatted_prints, eval_const_expr, unescape_rust_str};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

pub struct PodParser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    cursor: usize,
    table: AstTable,
    errors: Vec<ParseError>,
    const_values: HashMap<SymbolId, i32>,
    std_fn_aliases: HashMap<String, &'static str>,
    current_impl: Option<(usize, SymbolId, String)>,
    current_return_ty: TypeId,
    slice_vars: HashSet<SymbolId>,
    local_structs: HashMap<SymbolId, usize>,
    synth_counter: u32,
}

impl<'a> PodParser<'a> {
    pub fn parse_module(source: &'a str) -> Result<AstTable, Vec<ParseError>> {
        let tokens = SwarLexer::tokenize(source);
        let mut p = Self {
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
            local_structs: HashMap::new(),
            synth_counter: 0,
        };

        let mut pending_derive_copy = false;
        while !p.is_eof() {
            if p.peek().kind == TokenKind::Hash {
                if p.parse_attribute_has_copy() {
                    pending_derive_copy = true;
                }
                continue;
            }
            p.skip_visibility();
            if p.is_eof() {
                break;
            }

            let derive_copy = std::mem::replace(&mut pending_derive_copy, false);
            match p.peek().kind {
                TokenKind::KwMod => p.parse_mod_decl(),
                TokenKind::KwUse => p.parse_use_decl(),
                TokenKind::KwConst => p.parse_const_decl(),
                TokenKind::KwStruct => p.parse_struct(derive_copy),
                TokenKind::KwEnum => p.parse_enum(),
                TokenKind::KwImpl => p.parse_impl_block(),
                TokenKind::KwFn => p.parse_function(),
                _ => {
                    let tok = p.advance();
                    p.errors.push(ParseError {
                        message: format!(
                            "Expected Rust item (`fn`, `struct`, `impl`, `enum`, `const`, `mod`, `use`), found `{}`",
                            tok.lexeme(source)
                        ),
                        span: tok.span,
                    });
                }
            }
        }

        if p.errors.is_empty() {
            Ok(p.table)
        } else {
            Err(p.errors)
        }
    }

    fn skip_visibility(&mut self) {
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
    fn parse_attribute_has_copy(&mut self) -> bool {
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

    fn parse_mod_decl(&mut self) {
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

    fn parse_use_decl(&mut self) {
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

    fn parse_const_decl(&mut self) {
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
    fn peek(&self) -> Token {
        self.tokens
            .get(self.cursor)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    fn peek_n(&self, n: usize) -> Token {
        self.tokens
            .get(self.cursor + n)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    fn advance(&mut self) -> Token {
        let t = self.peek();
        if self.cursor + 1 < self.tokens.len() {
            self.cursor += 1;
        }
        t
    }

    #[inline(always)]
    fn is_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    fn expect(&mut self, expected: TokenKind, desc: &str) -> Token {
        let tok = self.peek();
        if tok.kind == expected {
            self.advance()
        } else {
            self.errors.push(ParseError {
                message: format!("Expected {}, found `{}`", desc, tok.lexeme(self.source)),
                span: tok.span,
            });
            self.advance()
        }
    }

    #[inline]
    fn intern_tok(&mut self, tok: Token) -> SymbolId {
        self.table.symbols.intern(tok.lexeme(self.source))
    }

    fn fresh_synth_sym(&mut self, prefix: &str) -> SymbolId {
        let id = self.synth_counter;
        self.synth_counter += 1;
        self.table.symbols.intern(&format!("__{}_{}", prefix, id))
    }

    #[inline(always)]
    fn span_of(&self, expr: ExprId) -> Span {
        self.table
            .pod
            .expr_node(expr)
            .map(|(_, sp)| sp)
            .unwrap_or_default()
    }

    fn lookup_struct(&self, sym: SymbolId) -> Option<(usize, &StructDef)> {
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == sym)
    }

    fn lookup_enum(&self, sym: SymbolId) -> Option<(usize, &EnumDef)> {
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == sym)
    }

    fn type_slots(&self, ty: TypeId) -> u32 {
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|def| def.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|def| def.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::ArrayI32(alen) => (alen as u32).max(1),
            TypeKind::Primitive(_) => 1,
        }
    }

    fn parse_struct(&mut self, is_copy: bool) {
        let kw = self.expect(TokenKind::KwStruct, "`struct`");
        let name_tok = self.expect(TokenKind::Ident, "struct name");
        let name = self.intern_tok(name_tok);
        self.expect(TokenKind::LBrace, "`{`");

        let mut fields = Vec::new();
        let mut cur_slot = 0u32;
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_has_copy();
                continue;
            }
            self.skip_visibility();
            let f_tok = self.expect(TokenKind::Ident, "field name");
            let f_sym = self.intern_tok(f_tok);
            self.expect(TokenKind::Colon, "`:`");
            let f_ty = self.parse_type();
            let slots = self.type_slots(f_ty);
            fields.push(StructFieldDef {
                name: f_sym,
                ty: f_ty,
                offset_bytes: cur_slot * 4,
                slot_index: cur_slot,
                span: f_tok.span,
            });
            cur_slot += slots;
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        let total_slots = cur_slot.max(1);
        self.table.structs.push(StructDef {
            name,
            name_span: name_tok.span,
            fields,
            size_bytes: total_slots * 4,
            align_bytes: 4,
            total_slots,
            is_copy,
            span: Span::new(kw.span.start, rb.span.end),
        });
    }

    fn parse_impl_block(&mut self) {
        let _kw = self.expect(TokenKind::KwImpl, "`impl`");
        let ty_tok = self.expect(TokenKind::Ident, "implemented struct name");
        let ty_name = ty_tok.lexeme(self.source).to_string();
        let ty_sym = self.table.symbols.intern(&ty_name);
        let sidx = self.lookup_struct(ty_sym).map(|(i, _)| i).unwrap_or(0);
        self.expect(TokenKind::LBrace, "`{`");

        self.current_impl = Some((sidx, ty_sym, ty_name));
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_has_copy();
                continue;
            }
            self.skip_visibility();
            if self.peek().kind == TokenKind::KwFn {
                self.parse_function();
            } else if self.peek().kind == TokenKind::KwConst {
                self.parse_const_decl();
            } else {
                self.advance();
            }
        }
        self.expect(TokenKind::RBrace, "`}`");
        self.current_impl = None;
    }

    fn parse_enum(&mut self) {
        let kw = self.expect(TokenKind::KwEnum, "`enum`");
        let name_tok = self.expect(TokenKind::Ident, "enum name");
        let name = self.intern_tok(name_tok);
        self.expect(TokenKind::LBrace, "`{`");

        let mut variants = Vec::new();
        let mut max_payload_slots = 0u32;
        let mut discr = 0i32;

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let v_tok = self.expect(TokenKind::Ident, "enum variant");
            let v_sym = self.intern_tok(v_tok);
            let mut payload_types = Vec::new();
            let mut v_end = v_tok.span.end;

            if self.peek().kind == TokenKind::LParen {
                self.advance();
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    payload_types.push(self.parse_type());
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    }
                }
                v_end = self.expect(TokenKind::RParen, "`)`").span.end;
            } else if self.peek().kind == TokenKind::Eq {
                self.advance();
                let d_tok = self.advance();
                if let TokenKind::IntLit(v) = d_tok.kind {
                    discr = v;
                    v_end = d_tok.span.end;
                }
            }

            let p_slots: u32 = payload_types.iter().map(|&t| self.type_slots(t)).sum();
            if p_slots > max_payload_slots {
                max_payload_slots = p_slots;
            }
            variants.push(EnumVariantDef {
                name: v_sym,
                name_span: v_tok.span,
                discriminant: discr,
                payload_types,
                span: Span::new(v_tok.span.start, v_end),
            });
            discr += 1;

            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.table.enums.push(EnumDef {
            name,
            name_span: name_tok.span,
            variants,
            max_payload_slots,
            total_slots: 1 + max_payload_slots,
            span: Span::new(kw.span.start, rb.span.end),
        });
    }

    fn parse_type(&mut self) -> TypeId {
        if self.peek().kind == TokenKind::LParen && self.peek_n(1).kind == TokenKind::RParen {
            self.advance();
            self.advance();
            return TypeId::UNIT;
        }
        if self.peek().kind == TokenKind::Amp {
            self.advance();
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
                let _ = self.parse_type();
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
            let inner_tok = self.advance();
            if inner_tok.lexeme(self.source) == "str" {
                return TypeId::STR;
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
        match tok.lexeme(self.source) {
            "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "isize" | "usize" | "char" => TypeId::I32,
            "i64" | "u64" => TypeId::I64,
            "bool" => TypeId::BOOL,
            "str" => TypeId::STR,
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

    fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let lb = self.expect(TokenKind::LBrace, "`{`");
        let mut items = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.parse_stmt_into(&mut items);
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (items, Span::new(lb.span.start, rb.span.end))
    }

    fn parse_function(&mut self) {
        self.slice_vars.clear();
        self.local_structs.clear();
        let fn_tok = self.expect(TokenKind::KwFn, "`fn`");
        let name_tok = self.expect(TokenKind::Ident, "function name");
        let raw_fn_name = name_tok.lexeme(self.source);
        let name = if let Some((_, _, ref impl_name)) = self.current_impl {
            self.table
                .symbols
                .intern(&format!("{}::{}", impl_name, raw_fn_name))
        } else {
            self.intern_tok(name_tok)
        };

        let mut is_generic = false;
        if self.peek().kind == TokenKind::Lt {
            is_generic = true;
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::Gt {
                self.advance();
            }
            self.expect(TokenKind::Gt, "`>`");
        }

        self.expect(TokenKind::LParen, "`(`");
        let mut params = Vec::new();
        let mut receiver_struct = None;
        let mut receiver_borrow = None;

        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            // Detect Rust method receivers: `&self`, `&mut self`, `mut self`, `self`
            if let Some((sidx, _, _)) = self.current_impl {
                if self.peek().kind == TokenKind::Amp {
                    if self.peek_n(1).kind == TokenKind::KwMut
                        && self.peek_n(2).lexeme(self.source) == "self"
                    {
                        self.advance();
                        self.advance();
                        let self_tok = self.advance();
                        let self_sym = self.intern_tok(self_tok);
                        receiver_struct = Some(sidx);
                        receiver_borrow = Some(BorrowKind::Mutable);
                        self.local_structs.insert(self_sym, sidx);
                        params.push((self_sym, TypeId::struct_type(sidx as u32)));
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        }
                        continue;
                    }
                    if self.peek_n(1).lexeme(self.source) == "self" {
                        self.advance();
                        let self_tok = self.advance();
                        let self_sym = self.intern_tok(self_tok);
                        receiver_struct = Some(sidx);
                        receiver_borrow = Some(BorrowKind::Shared);
                        self.local_structs.insert(self_sym, sidx);
                        params.push((self_sym, TypeId::struct_type(sidx as u32)));
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        }
                        continue;
                    }
                } else if self.peek().lexeme(self.source) == "self"
                    || (self.peek().kind == TokenKind::KwMut
                        && self.peek_n(1).lexeme(self.source) == "self")
                {
                    if self.peek().kind == TokenKind::KwMut {
                        self.advance();
                    }
                    let self_tok = self.advance();
                    let self_sym = self.intern_tok(self_tok);
                    receiver_struct = Some(sidx);
                    self.local_structs.insert(self_sym, sidx);
                    params.push((self_sym, TypeId::struct_type(sidx as u32)));
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    }
                    continue;
                }
            }

            if self.peek().kind == TokenKind::KwMut {
                self.advance();
            }
            let p_tok = self.expect(TokenKind::Ident, "parameter");
            let p_sym = self.intern_tok(p_tok);
            self.expect(TokenKind::Colon, "`:`");
            let p_ty = self.parse_type();
            if p_ty == TypeId::GENERIC_T {
                is_generic = true;
            }
            if p_ty == TypeId::BYTES || p_ty == TypeId::STR {
                self.slice_vars.insert(p_sym);
            }
            if let TypeKind::Struct(sidx) = p_ty.classify() {
                self.local_structs.insert(p_sym, sidx);
            }
            params.push((p_sym, p_ty));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen, "`)`");

        let mut return_ty = TypeId::UNIT;
        if self.peek().kind == TokenKind::Arrow {
            self.advance();
            return_ty = self.parse_type();
        }
        self.current_return_ty = return_ty;

        let (items, blk_span) = self.parse_stmt_vec();
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&items);

        self.table.functions.push(FunctionDef {
            name,
            name_span: name_tok.span,
            params,
            return_ty,
            is_generic,
            receiver_struct,
            receiver_borrow,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: Span::new(fn_tok.span.start, blk_span.end),
        });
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

    fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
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
                // Desugar `for i in start..end { body }` (and `..=`) with pre-incremented cursor
                // so `continue;` and `break;` inside `body` behave identically to `rustc`.
                let kw = self.advance();
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let var_tok = self.expect(TokenKind::Ident, "loop variable");
                let var_sym = self.intern_tok(var_tok);
                self.expect(TokenKind::KwIn, "`in`");
                let start_expr = self.parse_expr(0);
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
                out.push((
                    StmtView::Let {
                        name: cur_sym,
                        mutable: true,
                        ty: TypeId::I32,
                        init: start_expr,
                    },
                    var_tok.span,
                ));
                out.push((
                    StmtView::Let {
                        name: end_sym,
                        mutable: false,
                        ty: TypeId::I32,
                        init: end_expr,
                    },
                    var_tok.span,
                ));

                let cur_var_cond = self.table.pod.push_expr(ExprView::Var(cur_sym), var_tok.span);
                let end_var_cond = self.table.pod.push_expr(ExprView::Var(end_sym), var_tok.span);
                let cond = self.table.pod.push_expr(
                    ExprView::Binary {
                        op: if inclusive { BinaryOp::Le } else { BinaryOp::Lt },
                        lhs: cur_var_cond,
                        rhs: end_var_cond,
                    },
                    var_tok.span,
                );

                let (user_body, blk_span) = self.parse_stmt_vec();
                let mut loop_stmts = Vec::with_capacity(user_body.len() + 2);
                let cur_var_bind = self.table.pod.push_expr(ExprView::Var(cur_sym), var_tok.span);
                loop_stmts.push((
                    StmtView::Let {
                        name: var_sym,
                        mutable: true,
                        ty: TypeId::I32,
                        init: cur_var_bind,
                    },
                    var_tok.span,
                ));
                let cur_var_inc = self.table.pod.push_expr(ExprView::Var(cur_sym), var_tok.span);
                let one = self.table.pod.push_expr(ExprView::IntLit(1), var_tok.span);
                let inc_expr = self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Add,
                        lhs: cur_var_inc,
                        rhs: one,
                    },
                    var_tok.span,
                );
                loop_stmts.push((
                    StmtView::Assign {
                        target: cur_sym,
                        value: inc_expr,
                    },
                    var_tok.span,
                ));
                loop_stmts.extend(user_body);

                let (body_start, body_len) = self.table.pod.push_stmts(&loop_stmts);
                out.push((
                    StmtView::While {
                        cond,
                        body_start,
                        body_len,
                    },
                    Span::new(kw.span.start, blk_span.end),
                ));
            }
            TokenKind::KwWhile => {
                let kw = self.advance();
                let cond = self.parse_expr(0);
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
            TokenKind::KwIf => {
                let kw = self.advance();
                let cond = self.parse_expr(0);
                let (mut then_items, then_span) = self.parse_stmt_vec();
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
                if self.peek().kind == TokenKind::KwMove {
                    self.advance();
                    let src_tok = self.expect(TokenKind::Ident, "moved variable");
                    let source = self.intern_tok(src_tok);
                    if let Some(&sidx) = self.local_structs.get(&source) {
                        self.local_structs.insert(name, sidx);
                    }
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((
                        StmtView::Move { source, dest: name },
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }

                let init = self.parse_expr(0);

                // Standard Rust non-`Copy` struct move semantics: `let p2 = p1;`
                if let Some((ExprView::Var(src_sym), _)) = self.table.pod.expr_node(init) {
                    if let Some(&sidx) = self.local_structs.get(&src_sym) {
                        self.local_structs.insert(name, sidx);
                        let is_copy = self
                            .table
                            .structs
                            .get(sidx)
                            .map(|d| d.is_copy)
                            .unwrap_or(false);
                        if !is_copy {
                            let semi = self.expect(TokenKind::Semi, "`;`");
                            out.push((
                                StmtView::Move {
                                    source: src_sym,
                                    dest: name,
                                },
                                Span::new(kw.span.start, semi.span.end),
                            ));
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

                if ty == TypeId::BYTES
                    || ty == TypeId::STR
                    || matches!(
                        self.table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_))
                    )
                {
                    self.slice_vars.insert(name);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::BYTES;
                    }
                }
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::Let {
                        name,
                        mutable,
                        ty,
                        init,
                    },
                    Span::new(kw.span.start, semi.span.end),
                ));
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
                // Macro invocation with `Ident!` (e.g., `assert_eq!(a, b);` or custom `eprintln!`)
                if self.peek_n(1).kind == TokenKind::Bang && self.peek().lexeme(self.source) == "assert_eq" {
                    let kw = self.advance();
                    self.advance(); // `!`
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
                    // Lower `assert_eq!(lhs, rhs)` into `if lhs != rhs { return 101; }`
                    let cond = self.table.pod.push_expr(
                        ExprView::Binary {
                            op: BinaryOp::Ne,
                            lhs,
                            rhs,
                        },
                        kw.span,
                    );
                    let err_code = self.table.pod.push_expr(ExprView::IntLit(101), kw.span);
                    let (t_start, _) = self
                        .table
                        .pod
                        .push_stmts(&[(StmtView::Return(err_code), kw.span)]);
                    out.push((
                        StmtView::IfStmt {
                            cond,
                            then_start: t_start,
                            then_len: 1,
                            else_len: 0,
                        },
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
                    let value = self.fold_compound_rhs(
                        op_tok.kind,
                        ExprView::Var(target),
                        t_tok.span,
                        rhs,
                    );
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((
                        StmtView::Assign { target, value },
                        Span::new(t_tok.span.start, semi.span.end),
                    ));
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
                    self.advance(); // `.`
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
                            ExprView::FieldAccess {
                                base: base_expr,
                                field,
                            },
                            Span::new(b_tok.span.start, f_tok.span.end),
                            rhs,
                        )
                    };
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((
                        StmtView::FieldAssign { base, field, value },
                        Span::new(b_tok.span.start, semi.span.end),
                    ));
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
                            self.fold_compound_rhs(
                                op_tok.kind,
                                ExprView::ArrayIndex { base, index },
                                b_tok.span,
                                rhs,
                            )
                        };
                        let semi = self.expect(TokenKind::Semi, "`;`");
                        out.push((
                            StmtView::IndexAssign { base, index, value },
                            Span::new(b_tok.span.start, semi.span.end),
                        ));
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
            // Recognize `std::process::exit(code);`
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

    fn ensure_bool_expr(&mut self, expr: ExprId) -> ExprId {
        match self.table.pod.expr_node(expr) {
            Some((
                ExprView::BoolLit(_)
                | ExprView::If { .. }
                | ExprView::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    ..
                },
                _,
            )) => expr,
            Some((_, sp)) => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Ne,
                        lhs: expr,
                        rhs: zero,
                    },
                    sp,
                )
            }
            None => expr,
        }
    }

    fn parse_expr(&mut self, min_prec: u8) -> ExprId {
        let mut lhs = self.parse_postfix();
        loop {
            let cur = self.peek();
            if cur.kind == TokenKind::PipePipe && 1 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(2);
                let rhs = self.ensure_bool_expr(raw_rhs);
                let one = self.table.pod.push_expr(ExprView::IntLit(1), cur.span);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(rhs).end);
                lhs = self.table.pod.push_expr(
                    ExprView::If {
                        cond: lhs,
                        then_expr: one,
                        else_expr: rhs,
                        has_else: true,
                    },
                    sp,
                );
                continue;
            }
            if cur.kind == TokenKind::AmpAmp && 2 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(3);
                let rhs = self.ensure_bool_expr(raw_rhs);
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), cur.span);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(rhs).end);
                lhs = self.table.pod.push_expr(
                    ExprView::If {
                        cond: lhs,
                        then_expr: rhs,
                        else_expr: zero,
                        has_else: true,
                    },
                    sp,
                );
                continue;
            }
            let Some((op, prec)) = self.peek_binop() else {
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

    fn peek_binop(&self) -> Option<(BinaryOp, u8)> {
        match self.peek().kind {
            TokenKind::Pipe => Some((BinaryOp::BitOr, 3)),
            TokenKind::Caret => Some((BinaryOp::BitXor, 4)),
            TokenKind::Amp => Some((BinaryOp::BitAnd, 5)),
            TokenKind::EqEq => Some((BinaryOp::Eq, 6)),
            TokenKind::BangEq => Some((BinaryOp::Ne, 6)),
            TokenKind::Lt => Some((BinaryOp::Lt, 7)),
            TokenKind::LtEq => Some((BinaryOp::Le, 7)),
            TokenKind::Gt => Some((BinaryOp::Gt, 7)),
            TokenKind::GtEq => Some((BinaryOp::Ge, 7)),
            TokenKind::Shl => Some((BinaryOp::Shl, 8)),
            TokenKind::Shr => Some((BinaryOp::Shr, 8)),
            TokenKind::Plus => Some((BinaryOp::Add, 9)),
            TokenKind::Minus => Some((BinaryOp::Sub, 9)),
            TokenKind::Star => Some((BinaryOp::Mul, 10)),
            TokenKind::Slash => Some((BinaryOp::Div, 10)),
            TokenKind::Percent => Some((BinaryOp::Rem, 10)),
            _ => None,
        }
    }

    fn is_slice_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_)) => true,
            Some(ExprView::Var(sym)) => self.slice_vars.contains(&sym),
            _ => false,
        }
    }

    fn parse_postfix(&mut self) -> ExprId {
        let mut expr = self.parse_prefix();
        loop {
            match self.peek().kind {
                TokenKind::KwAs => {
                    self.advance();
                    let ty_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, ty_tok.span.end);
                    if ty_tok.lexeme(self.source) == "u8" {
                        let mask = self.table.pod.push_expr(ExprView::IntLit(0xFF), ty_tok.span);
                        expr = self.table.pod.push_expr(
                            ExprView::Binary {
                                op: BinaryOp::BitAnd,
                                lhs: expr,
                                rhs: mask,
                            },
                            sp,
                        );
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let f_tok = self.expect(TokenKind::Ident, "field or method name");
                    let mname = f_tok.lexeme(self.source);
                    if self.peek().kind == TokenKind::LParen {
                        self.advance();
                        let mut args = Vec::new();
                        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                            args.push(self.parse_expr(0));
                            if self.peek().kind == TokenKind::Comma {
                                self.advance();
                            }
                        }
                        let rp = self.expect(TokenKind::RParen, "`)`");
                        let sp = Span::new(self.span_of(expr).start, rp.span.end);

                        if mname == "len" && args.is_empty() && self.is_slice_expr(expr) {
                            expr = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
                            continue;
                        }
                        if mname == "as_bytes" && args.is_empty() {
                            continue;
                        }

                        // Resolve `receiver.method(a, b)` -> `StructName::method(receiver, a, b)`
                        let struct_prefix = self
                            .infer_expr_struct_idx(expr)
                            .and_then(|sidx| self.table.structs.get(sidx))
                            .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                            .or_else(|| {
                                let suffix = format!("::{}", mname);
                                self.table.functions.iter().find_map(|f| {
                                    let fname = self.table.symbols.resolve(f.name);
                                    fname.strip_suffix(&suffix).map(|s| s.to_string())
                                })
                            })
                            .unwrap_or_else(|| "Self".to_string());

                        let callee_sym = self
                            .table
                            .symbols
                            .intern(&format!("{}::{}", struct_prefix, mname));
                        let mut full_args = Vec::with_capacity(1 + args.len());
                        full_args.push(expr);
                        full_args.extend(args);
                        let (list_start, arg_count) = self.table.pod.push_expr_list(&full_args);
                        expr = self.table.pod.push_expr(
                            ExprView::Call {
                                callee: callee_sym,
                                list_start,
                                arg_count,
                            },
                            sp,
                        );
                    } else {
                        let field = self.intern_tok(f_tok);
                        let sp = Span::new(self.span_of(expr).start, f_tok.span.end);
                        expr = self
                            .table
                            .pod
                            .push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                    }
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr(0);
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    let sp = Span::new(self.span_of(expr).start, rb.span.end);
                    match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                        Some(ExprView::Var(sym)) if !self.slice_vars.contains(&sym) => {
                            expr = self
                                .table
                                .pod
                                .push_expr(ExprView::ArrayIndex { base: sym, index }, sp);
                        }
                        _ => {
                            expr = self
                                .table
                                .pod
                                .push_expr(ExprView::SliceIndex { base: expr, index }, sp);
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

            let p_tok = self.advance();
            match p_tok.kind {
                TokenKind::Ident if p_tok.lexeme(self.source) == "_" => {
                    is_wildcard = true;
                }
                TokenKind::IntLit(v) => {
                    variant_name = self.table.symbols.intern(&v.to_string());
                }
                TokenKind::Minus => {
                    if let TokenKind::IntLit(v) = self.peek().kind {
                        self.advance();
                        variant_name = self.table.symbols.intern(&(-v).to_string());
                    }
                }
                TokenKind::Ident => {
                    let first_sym = self.intern_tok(p_tok);
                    if self.peek().kind == TokenKind::ColonColon {
                        self.advance();
                        let v_tok = self.expect(TokenKind::Ident, "enum variant");
                        enum_name = first_sym;
                        variant_name = self.intern_tok(v_tok);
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
                    } else {
                        variant_name = first_sym;
                    }
                }
                _ => {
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
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            },
            Span::new(kw_tok.span.start, rb.span.end),
        )
    }

    fn normalize_std_callee(&self, path: &str) -> String {
        match path {
            "std::fs::write" | "fs::write" => "fs_write".to_string(),
            "std::fs::metadata_len" | "fs::metadata_len" => "fs_size".to_string(),
            "std::process::exit" | "process::exit" => "process_exit".to_string(),
            other => self
                .std_fn_aliases
                .get(other)
                .map(|&s| s.to_string())
                .unwrap_or_else(|| other.to_string()),
        }
    }

    fn parse_prefix(&mut self) -> ExprId {
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit(v) => self.table.pod.push_expr(ExprView::IntLit(v), tok.span),
            TokenKind::KwTrue => self.table.pod.push_expr(ExprView::BoolLit(true), tok.span),
            TokenKind::KwFalse => self.table.pod.push_expr(ExprView::BoolLit(false), tok.span),
            TokenKind::StrLit => {
                let text = unescape_rust_str(tok.lexeme(self.source));
                let sym = self.table.symbols.intern(&text);
                self.table.pod.push_expr(ExprView::StrLit(sym), tok.span)
            }
            TokenKind::ByteStrLit => {
                let text = unescape_rust_str(tok.lexeme(self.source));
                let sym = self.table.symbols.intern(&text);
                self.table.pod.push_expr(ExprView::ByteStrLit(sym), tok.span)
            }
            TokenKind::KwMatch => self.parse_match_expr(tok),
            TokenKind::LBracket => {
                if self.peek().kind == TokenKind::RBracket {
                    let rb = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::ArrayLit {
                            list_start: 0,
                            list_len: 0,
                        },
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
                        ExprView::ArrayLit {
                            list_start,
                            list_len,
                        },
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
                    ExprView::ArrayLit {
                        list_start,
                        list_len,
                    },
                    Span::new(tok.span.start, rb.span.end),
                )
            }
            TokenKind::Bang => {
                let rhs = self.parse_prefix();
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Eq,
                        lhs: rhs,
                        rhs: zero,
                    },
                    sp,
                )
            }
            TokenKind::Minus => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let rhs = self.parse_prefix();
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Sub,
                        lhs: zero,
                        rhs,
                    },
                    sp,
                )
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
                        ExprView::BorrowField {
                            kind,
                            base: target,
                            field,
                        },
                        Span::new(tok.span.start, f_tok.span.end),
                    )
                } else {
                    self.table.pod.push_expr(
                        ExprView::Borrow { kind, target },
                        Span::new(tok.span.start, t_tok.span.end),
                    )
                }
            }
            TokenKind::Star => {
                let inner = self.parse_prefix();
                let sp = Span::new(tok.span.start, self.span_of(inner).end);
                self.table.pod.push_expr(ExprView::Deref(inner), sp)
            }
            TokenKind::LParen => {
                if self.peek().kind == TokenKind::RParen {
                    let rp = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::IntLit(0),
                        Span::new(tok.span.start, rp.span.end),
                    );
                }
                let inner = self.parse_expr(0);
                self.expect(TokenKind::RParen, "`)`");
                inner
            }
            TokenKind::KwIf => {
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
                        let nested_kw = self.advance();
                        else_expr = self.parse_nested_if_expr(nested_kw);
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
                    ExprView::If {
                        cond,
                        then_expr,
                        else_expr,
                        has_else,
                    },
                    Span::new(tok.span.start, end_pos),
                )
            }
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
                let sym = self.table.symbols.intern(&resolved_ident);

                // Multi-segment path: `Enum::Variant(...)`, `Type::assoc_fn(...)`, `std::fs::write(...)`, `mod::fn(...)`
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
                        let mut payloads = Vec::new();
                        if self.peek().kind == TokenKind::LParen {
                            self.advance();
                            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                                payloads.push(self.parse_expr(0));
                                if self.peek().kind == TokenKind::Comma {
                                    self.advance();
                                }
                            }
                            last_end = self.expect(TokenKind::RParen, "`)`").span.end;
                        }
                        let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                        return self.table.pod.push_expr(
                            ExprView::EnumInit {
                                enum_name: sym,
                                variant: sub_sym,
                                list_start,
                                payload_len: len.min(255) as u8,
                            },
                            Span::new(tok.span.start, last_end),
                        );
                    }

                    if matches!(segs.first().map(|s| s.as_str()), Some("crate" | "self"))
                        && segs.len() > 1
                    {
                        segs.remove(0);
                    }
                    let joined = self.normalize_std_callee(&segs.join("::"));
                    let qual_sym = self.table.symbols.intern(&joined);
                    if self.peek().kind == TokenKind::LParen {
                        self.advance();
                        let mut args = Vec::new();
                        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                            args.push(self.parse_expr(0));
                            if self.peek().kind == TokenKind::Comma {
                                self.advance();
                            }
                        }
                        let rp = self.expect(TokenKind::RParen, "`)`");
                        let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                        return self.table.pod.push_expr(
                            ExprView::Call {
                                callee: qual_sym,
                                list_start,
                                arg_count,
                            },
                            Span::new(tok.span.start, rp.span.end),
                        );
                    }
                    return self.table.pod.push_expr(
                        ExprView::Var(qual_sym),
                        Span::new(tok.span.start, last_end),
                    );
                }

                if self.peek().kind == TokenKind::LParen {
                    let norm_callee = self.normalize_std_callee(&resolved_ident);
                    let callee_sym = self.table.symbols.intern(&norm_callee);
                    self.advance();
                    let mut args = Vec::new();
                    while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                        args.push(self.parse_expr(0));
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        }
                    }
                    let rp = self.expect(TokenKind::RParen, "`)`");
                    let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                    return self.table.pod.push_expr(
                        ExprView::Call {
                            callee: callee_sym,
                            list_start,
                            arg_count,
                        },
                        Span::new(tok.span.start, rp.span.end),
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
                        let mut ordered = Vec::with_capacity(expected.len());
                        for ef in expected {
                            if let Some(&(_, eid)) = provided.iter().find(|(k, _)| *k == ef) {
                                ordered.push(eid);
                            } else {
                                ordered.push(self.table.pod.push_expr(ExprView::IntLit(0), tok.span));
                            }
                        }
                        let (list_start, list_len) = self.table.pod.push_expr_list(&ordered);
                        return self.table.pod.push_expr(
                            ExprView::StructInit {
                                struct_name: sym,
                                list_start,
                                list_len,
                            },
                            Span::new(tok.span.start, rb.span.end),
                        );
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

    fn parse_nested_if_expr(&mut self, kw_tok: Token) -> ExprId {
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
                else_expr = self.parse_nested_if_expr(next_kw);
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
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            },
            Span::new(kw_tok.span.start, end_pos),
        )
    }
}
