//! Rust type signature parsing, pattern decomposition, and on-demand generic monomorphization.
//!
//! Boundary invariant: depends strictly one-way on `state`, `generics`, `sugar`, and `lexer`.

use crate::core::{SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{build_monomorphized_source, mangle_generic_name};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, resolve_prelude_variant};

impl<'a> PodParser<'a> {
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
            TypeKind::Map(_, _) => 6,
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

    fn consume_gt_token(&mut self) {
        if self.pending_close_gt {
            self.pending_close_gt = false;
            return;
        }
        if self.peek().kind == TokenKind::Shr {
            self.advance();
            self.pending_close_gt = true;
            return;
        }
        if self.peek().kind == TokenKind::Gt {
            self.advance();
            return;
        }
        while !self.is_eof() && !matches!(self.peek().kind, TokenKind::Gt | TokenKind::Shr) {
            self.advance();
        }
        if self.peek().kind == TokenKind::Shr {
            self.advance();
            self.pending_close_gt = true;
        } else if self.peek().kind == TokenKind::Gt {
            self.advance();
        }
    }

    pub(super) fn parse_angle_type_args(&mut self) -> Vec<String> {
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return args;
        }
        self.advance(); // `<`
        let mut cur = String::new();
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            let tok = self.peek();
            match tok.kind {
                TokenKind::Lt => {
                    self.advance();
                    depth += 1;
                    cur.push('<');
                }
                TokenKind::Gt => {
                    self.advance();
                    depth -= 1;
                    if depth == 0 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        break;
                    }
                    cur.push('>');
                }
                TokenKind::Shr => {
                    self.advance();
                    if depth == 1 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        self.pending_close_gt = true;
                        break;
                    }
                    depth -= 2;
                    cur.push_str(">>");
                    if depth == 0 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        break;
                    }
                }
                TokenKind::Comma if depth == 1 => {
                    self.advance();
                    let t = cur.trim().to_string();
                    if !t.is_empty() {
                        args.push(t);
                    }
                    cur.clear();
                }
                _ => {
                    self.advance();
                    if !cur.is_empty() && tok.kind == TokenKind::Ident {
                        cur.push(' ');
                    }
                    cur.push_str(tok.lexeme(self.source));
                }
            }
        }
        args
    }

    pub(super) fn ensure_monomorphized(
        &mut self,
        tmpl_name: &str,
        type_args: &[String],
    ) -> Option<String> {
        let tmpl = self.generic_templates.get(tmpl_name)?.clone();
        let mangled = mangle_generic_name(tmpl_name, type_args);
        if self.monomorphized_types.contains(&mangled) {
            return Some(mangled);
        }
        self.monomorphized_types.insert(mangled.clone());
        let mono_src = build_monomorphized_source(&tmpl, type_args, &mangled);
        let tokens = SwarLexer::tokenize(&mono_src);
        let hook = self.parse_mono_items;
        let mut sub = PodParser::new(&mono_src, tokens, hook);
        sub.table = std::mem::take(&mut self.table);
        sub.const_values = self.const_values.clone();
        sub.generic_templates = self.generic_templates.clone();
        sub.monomorphized_types = self.monomorphized_types.clone();

        (hook)(&mut sub);

        self.table = sub.table;
        self.monomorphized_types = sub.monomorphized_types;
        self.errors.extend(sub.errors);
        Some(mangled)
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
                    TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) | TypeKind::Enum(_)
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
                TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) | TypeKind::Enum(_)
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
                self.consume_gt_token();
                inner
            } else {
                TypeId::I32
            };
            return TypeId::vec_of(elem_ty);
        }
        if raw_ty == "HashMap" {
            let (k_ty, v_ty) = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let k = self.parse_type();
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                let v = self.parse_type();
                self.consume_gt_token();
                (k, v)
            } else {
                (TypeId::I32, TypeId::I32)
            };
            return TypeId::map_of(k_ty, v_ty);
        }
        if self.generic_templates.contains_key(raw_ty) && self.peek().kind == TokenKind::Lt {
            let targs = self.parse_angle_type_args();
            if let Some(mangled) = self.ensure_monomorphized(raw_ty, &targs) {
                let sym = self.table.symbols.intern(&mangled);
                if let Some((i, _)) = self.lookup_struct(sym) {
                    return TypeId::struct_type(i as u32);
                }
                if let Some((i, _)) = self.lookup_enum(sym) {
                    return TypeId::enum_type(i as u32);
                }
            }
            return TypeId::UNIT;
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

    pub(super) fn parse_enum_pattern(&mut self) -> (SymbolId, SymbolId, [SymbolId; 2], u8) {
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
                if matches!(self.peek().kind, TokenKind::KwMut | TokenKind::Amp) {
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
}
