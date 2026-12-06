//! Forward item pre-scan helpers (`struct` shells, `fn` and concrete `impl` signatures).

use crate::core::TypeId;
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;

impl<'a> PodParser<'a> {
    /// Skips an angle-bracket parameter list if and only if it contains only lifetimes (`<'a, 'b>`).
    fn skip_lifetime_only_angles(&mut self) -> bool {
        if self.peek().kind != TokenKind::Lt {
            return true;
        }
        let saved = self.cursor;
        self.advance();
        let mut depth = 1usize;
        let mut has_non_lifetime = false;
        while !self.is_eof() && depth > 0 {
            let k = self.peek().kind;
            match k {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => depth -= 1,
                TokenKind::Shr => {
                    if depth >= 2 {
                        depth -= 2;
                    } else {
                        depth = 0;
                    }
                }
                TokenKind::Lifetime | TokenKind::Comma | TokenKind::Colon | TokenKind::Plus => {}
                _ => has_non_lifetime = true,
            }
            self.advance();
        }
        if has_non_lifetime {
            self.cursor = saved;
            false
        } else {
            true
        }
    }

    /// Parses one parameter type inside a forward `fn` header after `(`, advancing to `,` or `)`.
    fn prescan_one_param_ty(&mut self, skip_self: &mut bool) -> Option<TypeId> {
        let mut is_self = false;
        if self.peek().kind == TokenKind::Amp {
            let mut look = 1usize;
            if self.peek_n(look).kind == TokenKind::Lifetime {
                look += 1;
            }
            if self.peek_n(look).kind == TokenKind::KwMut {
                look += 1;
            }
            if self.peek_n(look).kind == TokenKind::Ident && self.peek_n_lex(look) == "self" {
                is_self = true;
            }
        } else if (self.peek().kind == TokenKind::Ident && self.peek_lex() == "self")
            || (self.peek().kind == TokenKind::KwMut
                && self.peek_n(1).kind == TokenKind::Ident
                && self.peek_n_lex(1) == "self")
        {
            is_self = true;
        }
        let mut pdepth = 0usize;
        let mut bdepth = 0usize;
        let mut adepth = 0usize;
        let mut found_colon = false;
        while !self.is_eof() {
            let k = self.peek().kind;
            if pdepth == 0 && bdepth == 0 && adepth == 0 && matches!(k, TokenKind::Comma | TokenKind::RParen) {
                break;
            }
            if pdepth == 0 && bdepth == 0 && adepth == 0 && k == TokenKind::Colon && !is_self {
                self.advance();
                found_colon = true;
                break;
            }
            match k {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth = pdepth.saturating_sub(1),
                TokenKind::LBracket => bdepth += 1,
                TokenKind::RBracket => bdepth = bdepth.saturating_sub(1),
                TokenKind::Lt => adepth += 1,
                TokenKind::Gt => adepth = adepth.saturating_sub(1),
                _ => {}
            }
            self.advance();
        }
        let parsed = if found_colon {
            Some((self.parse_type_hook)(self))
        } else {
            None
        };
        while !self.is_eof() {
            let k = self.peek().kind;
            if pdepth == 0 && bdepth == 0 && adepth == 0 && matches!(k, TokenKind::Comma | TokenKind::RParen) {
                break;
            }
            match k {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth = pdepth.saturating_sub(1),
                TokenKind::LBracket => bdepth += 1,
                TokenKind::RBracket => bdepth = bdepth.saturating_sub(1),
                TokenKind::Lt => adepth += 1,
                TokenKind::Gt => adepth = adepth.saturating_sub(1),
                _ => {}
            }
            self.advance();
        }
        if is_self {
            *skip_self = true;
            None
        } else {
            Some(parsed.unwrap_or(TypeId::UNKNOWN))
        }
    }

    /// Parses `fn name(...) -> RetTy` after `fn` is peeked and records its param/return types.
    fn prescan_fn_sig_after_kw(&mut self, impl_prefix: Option<&str>) {
        if self.peek().kind != TokenKind::KwFn || !Self::is_ident_like(self.peek_n(1).kind) {
            return;
        }
        self.advance();
        let (_, nidx) = self.advance_idx();
        let raw = self.lex_at(nidx).to_string();
        if !self.skip_lifetime_only_angles() {
            return;
        }
        if self.peek().kind != TokenKind::LParen {
            return;
        }
        self.advance();
        let mut param_tys = Vec::new();
        let mut has_self = false;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if let Some(pty) = self.prescan_one_param_ty(&mut has_self) {
                param_tys.push(pty);
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        if self.peek().kind == TokenKind::RParen {
            self.advance();
        }
        let qual = if let Some(pfx) = impl_prefix {
            format!("{}::{}", pfx, raw)
        } else if let Some(ref ctx) = self.current_impl {
            format!("{}::{}", ctx.target_name, raw)
        } else {
            self.qualify_in_mod(&raw)
        };
        let sym = self.table.symbols.intern(&qual);
        if !param_tys.is_empty() {
            self.precollected_fn_params.insert(sym, param_tys);
        }
        if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let ret_ty = (self.parse_type_hook)(self);
            if ret_ty != TypeId::UNKNOWN && ret_ty != TypeId::UNIT {
                self.precollected_fn_sigs.insert(sym, ret_ty);
            }
        }
    }

    /// Pre-registers an empty forward `struct` shell when non-generic, enabling forward field/init typing.
    fn prescan_forward_struct(&mut self) {
        self.advance();
        if !Self::is_ident_like(self.peek().kind) {
            return;
        }
        let (name_tok, name_idx) = self.advance_idx();
        if !self.skip_lifetime_only_angles() {
            return;
        }
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        let sidx = if let Some(pos) = self.table.structs.iter().position(|s| s.name == name) {
            pos
        } else {
            let pos = self.table.structs.len();
            self.table.structs.push(crate::core::pod_ast::StructDef {
                name,
                name_span: name_tok.span,
                fields: Vec::new(),
                size_bytes: 0,
                align_bytes: 1,
                total_slots: 0,
                is_copy: false,
                span: name_tok.span,
            });
            pos
        };
        if !self.mod_stack.is_empty() {
            self.mod_local_structs.insert(raw_name, sidx);
        }
        if self.peek().kind == TokenKind::LBrace {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                while self.peek().kind == TokenKind::Hash {
                    let _ = self.parse_attribute_flags();
                }
                self.skip_visibility();
                if self.peek().kind == TokenKind::RBrace {
                    break;
                }
                if Self::is_ident_like(self.peek().kind) && self.peek_n(1).kind == TokenKind::Colon {
                    let (_, fidx) = self.advance_idx();
                    let fsym = self.intern_at(fidx);
                    self.advance();
                    let fty = (self.parse_type_hook)(self);
                    if fty != TypeId::UNKNOWN {
                        self.precollected_struct_fields.insert((sidx, fsym), fty);
                    }
                }
                let mut depth = 0usize;
                while !self.is_eof() {
                    let k = self.peek().kind;
                    if depth == 0 && matches!(k, TokenKind::Comma | TokenKind::RBrace) {
                        if k == TokenKind::Comma {
                            self.advance();
                        }
                        break;
                    }
                    match k {
                        TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace | TokenKind::Lt => depth += 1,
                        TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace | TokenKind::Gt => depth = depth.saturating_sub(1),
                        _ => {}
                    }
                    self.advance();
                }
            }
            if self.peek().kind == TokenKind::RBrace {
                self.advance();
            }
        }
    }

    /// Pre-collects method signatures inside an inherent `impl Type { ... }` block.
    fn prescan_concrete_impl(&mut self) {
        self.advance();
        if !self.skip_lifetime_only_angles() || !Self::is_ident_like(self.peek().kind) {
            return;
        }
        let mut segs = Vec::new();
        let (_, first_i) = self.advance_idx();
        segs.push(self.lex_at(first_i).to_string());
        while self.peek().kind == TokenKind::ColonColon && Self::is_ident_like(self.peek_n(1).kind) {
            self.advance();
            let (_, si) = self.advance_idx();
            segs.push(self.lex_at(si).to_string());
        }
        if !self.skip_lifetime_only_angles() || self.peek().kind != TokenKind::LBrace {
            return;
        }
        self.advance();
        let raw_type = segs.join("::");
        let qual_type = if segs.len() == 1 {
            if let Some(&sidx) = self.mod_local_structs.get(&raw_type) {
                self.table.symbols.resolve(self.table.structs[sidx].name).to_string()
            } else {
                self.qualify_in_mod(&raw_type)
            }
        } else {
            raw_type
        };
        let mut cfg_disabled = false;
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                cfg_disabled |= self.parse_attribute_flags().cfg_disabled;
                continue;
            }
            if cfg_disabled {
                cfg_disabled = false;
                self.skip_prescan_item();
                continue;
            }
            self.skip_visibility();
            if self.is_eof() || self.peek().kind == TokenKind::RBrace {
                break;
            }
            while matches!(self.peek().kind, TokenKind::KwConst | TokenKind::KwUnsafe)
                || (self.peek().kind == TokenKind::Ident && matches!(self.peek_lex(), "async" | "extern"))
            {
                if self.peek().kind == TokenKind::KwConst && !self.is_const_fn_start() {
                    break;
                }
                if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
                    self.advance();
                    if self.peek().kind == TokenKind::StrLit {
                        self.advance();
                    }
                    continue;
                }
                self.advance();
            }
            if self.peek().kind == TokenKind::KwFn && Self::is_ident_like(self.peek_n(1).kind) {
                self.prescan_fn_sig_after_kw(Some(&qual_type));
            }
            self.skip_prescan_item();
        }
        if self.peek().kind == TokenKind::RBrace {
            self.advance();
        }
    }

    /// Pre-collects function, forward struct, and inherent `impl` method signatures in the current scope.
    pub(in crate::syntax) fn precollect_fn_sigs_in_scope(&mut self, stop_on_rbrace: bool) {
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let mut cfg_disabled = false;
        while !self.is_eof() {
            if stop_on_rbrace && self.peek().kind == TokenKind::RBrace {
                break;
            }
            if self.peek().kind == TokenKind::Hash {
                cfg_disabled |= self.parse_attribute_flags().cfg_disabled;
                continue;
            }
            if cfg_disabled {
                cfg_disabled = false;
                self.skip_prescan_item();
                continue;
            }
            self.skip_visibility();
            if self.is_eof() || (stop_on_rbrace && self.peek().kind == TokenKind::RBrace) {
                break;
            }
            while matches!(self.peek().kind, TokenKind::KwConst | TokenKind::KwUnsafe)
                || (self.peek().kind == TokenKind::Ident && matches!(self.peek_lex(), "async" | "extern"))
            {
                if self.peek().kind == TokenKind::KwConst && !self.is_const_fn_start() {
                    break;
                }
                if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
                    self.advance();
                    if self.peek().kind == TokenKind::StrLit {
                        self.advance();
                    }
                    continue;
                }
                self.advance();
            }
            if self.peek().kind == TokenKind::KwStruct && Self::is_ident_like(self.peek_n(1).kind) {
                self.prescan_forward_struct();
                self.skip_prescan_item();
                continue;
            }
            if self.peek().kind == TokenKind::KwImpl && self.current_impl.is_none() {
                self.prescan_concrete_impl();
                if self.peek().kind != TokenKind::RBrace {
                    continue;
                }
            }
            if self.peek().kind == TokenKind::KwFn && Self::is_ident_like(self.peek_n(1).kind) {
                self.prescan_fn_sig_after_kw(None);
            }
            self.skip_prescan_item();
        }
        self.errors.truncate(saved_err_len);
        self.cursor = saved_cursor;
    }
}
