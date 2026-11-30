//! Top-level Rust item, type, and generic declaration parsers for `PodParser`.

use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, FunctionDef, StructDef, StructFieldDef, TraitDef,
    TraitImplDef,
};
use crate::core::{BorrowKind, Span, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::parser::{ParseError, PodParser};

impl<'a> PodParser<'a> {
    /// Parses a complete `.rs` source module into a 16B-indexed `AstTable`.
    pub fn parse_module(source: &'a str) -> Result<AstTable, Vec<ParseError>> {
        let tokens = SwarLexer::tokenize(source);
        let mut p = Self::new(source, tokens);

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
                TokenKind::KwTrait => p.parse_trait_decl(),
                TokenKind::KwStruct => p.parse_struct(derive_copy),
                TokenKind::KwEnum => p.parse_enum(),
                TokenKind::KwImpl => p.parse_impl_block(),
                TokenKind::KwFn => p.parse_function(),
                _ => {
                    let tok = p.advance();
                    p.errors.push(ParseError {
                        message: format!(
                            "Expected Rust item (`fn`, `struct`, `trait`, `impl`, `enum`, `const`, `mod`, `use`), found `{}`",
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

    fn parse_struct(&mut self, is_copy: bool) {
        let kw = self.expect(TokenKind::KwStruct, "`struct`");
        let name_tok = self.expect(TokenKind::Ident, "struct name");
        let name = self.intern_tok(name_tok);
        self.skip_angle_args();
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

    fn parse_trait_decl(&mut self) {
        let kw = self.expect(TokenKind::KwTrait, "`trait`");
        let name_tok = self.expect(TokenKind::Ident, "trait name");
        let name = self.intern_tok(name_tok);
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut required_methods = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.skip_visibility();
            if self.peek().kind == TokenKind::KwFn {
                self.advance();
                let m_tok = self.expect(TokenKind::Ident, "trait method name");
                let m_sym = self.intern_tok(m_tok);
                while !self.is_eof()
                    && !matches!(
                        self.peek().kind,
                        TokenKind::Semi | TokenKind::LBrace | TokenKind::RBrace
                    )
                {
                    self.advance();
                }
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    required_methods.push(m_sym);
                } else if self.peek().kind == TokenKind::LBrace {
                    let _ = self.parse_stmt_vec();
                }
            } else {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.table.traits.push(TraitDef {
            name,
            name_span: name_tok.span,
            required_methods,
            span: Span::new(kw.span.start, rb.span.end),
        });
    }

    fn parse_impl_block(&mut self) {
        let kw = self.expect(TokenKind::KwImpl, "`impl`");
        self.skip_angle_args();
        let first_tok = self.expect(TokenKind::Ident, "type or trait name");
        self.skip_angle_args();

        let (trait_sym, ty_name, ty_sym) = if self.peek().kind == TokenKind::KwFor {
            self.advance();
            let st_tok = self.expect(TokenKind::Ident, "target struct name");
            self.skip_angle_args();
            let sname = st_tok.lexeme(self.source).to_string();
            let ssym = self.table.symbols.intern(&sname);
            (Some(self.intern_tok(first_tok)), sname, ssym)
        } else {
            let sname = first_tok.lexeme(self.source).to_string();
            let ssym = self.table.symbols.intern(&sname);
            (None, sname, ssym)
        };

        let sidx = self.lookup_struct(ty_sym).map(|(i, _)| i).unwrap_or(0);
        while !self.is_eof() && self.peek().lexeme(self.source) == "where" {
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
        }
        self.expect(TokenKind::LBrace, "`{`");

        let mut implemented_methods = Vec::new();
        self.current_impl = Some((sidx, ty_sym, ty_name));
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_has_copy();
                continue;
            }
            self.skip_visibility();
            if self.peek().kind == TokenKind::KwFn {
                let m_tok = self.peek_n(1);
                if m_tok.kind == TokenKind::Ident {
                    implemented_methods.push(self.intern_tok(m_tok));
                }
                self.parse_function();
            } else if self.peek().kind == TokenKind::KwConst {
                self.parse_const_decl();
            } else {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.current_impl = None;

        if let Some(tr_name) = trait_sym {
            self.table.trait_impls.push(TraitImplDef {
                trait_name: tr_name,
                struct_name: ty_sym,
                implemented_methods,
                span: Span::new(kw.span.start, rb.span.end),
            });
        }
    }

    fn parse_enum(&mut self) {
        let kw = self.expect(TokenKind::KwEnum, "`enum`");
        let name_tok = self.expect(TokenKind::Ident, "enum name");
        let name = self.intern_tok(name_tok);
        self.skip_angle_args();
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

    fn parse_function(&mut self) {
        self.slice_vars.clear();
        self.vec_vars.clear();
        self.string_vars.clear();
        self.bytes_alias_str.clear();
        self.result_vars.clear();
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
            if let Some((sidx, _, _)) = self.current_impl {
                let self_match = if self.peek().kind == TokenKind::Amp {
                    if self.peek_n(1).kind == TokenKind::KwMut
                        && self.peek_n(2).lexeme(self.source) == "self"
                    {
                        Some((2usize, Some(BorrowKind::Mutable)))
                    } else if self.peek_n(1).lexeme(self.source) == "self" {
                        Some((1usize, Some(BorrowKind::Shared)))
                    } else {
                        None
                    }
                } else if self.peek().lexeme(self.source) == "self" {
                    Some((0usize, None))
                } else if self.peek().kind == TokenKind::KwMut
                    && self.peek_n(1).lexeme(self.source) == "self"
                {
                    Some((1usize, None))
                } else {
                    None
                };
                if let Some((skip_cnt, bkind)) = self_match {
                    for _ in 0..skip_cnt {
                        self.advance();
                    }
                    let self_tok = self.advance();
                    let self_sym = self.intern_tok(self_tok);
                    receiver_struct = Some(sidx);
                    receiver_borrow = bkind;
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
            } else if let TypeKind::Vec(elem_ty) = p_ty.classify() {
                self.vec_vars.insert(p_sym, elem_ty);
            } else if p_ty == TypeId::STRING {
                self.string_vars.insert(p_sym);
            } else if let TypeKind::Enum(eidx) = p_ty.classify() {
                if self
                    .table
                    .enums
                    .get(eidx)
                    .map(|e| self.table.symbols.resolve(e.name) == "Result")
                    .unwrap_or(false)
                {
                    self.result_vars.insert(p_sym);
                }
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
        while !self.is_eof() && self.peek().lexeme(self.source) == "where" {
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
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
}
