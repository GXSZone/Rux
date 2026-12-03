//! Trait, impl block, and generic template item parsers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `stmt`, `parser`, `ty`, `state`, and `lexer`.

use crate::core::cold_meta::{InlineHint, LangItem};
use crate::core::pod_ast::{FnAttrFlags, FunctionDef, StmtView, TraitDef, TraitImplDef};
use crate::core::{BorrowKind, Span, TypeId, TypeKind};
use crate::syntax::generics::snapshot_body_tokens;
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{GenericFnTemplate, GenericImplTemplate, ParsedAttrFlags, PodParser};

impl<'a> PodParser<'a> {
    pub(super) fn parse_generic_param_names(&mut self) -> Vec<String> {
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return params;
        }
        self.advance();
        let mut depth = 1usize;
        let mut expect_param = true;
        while !self.is_eof() && depth > 0 {
            let (tok, tok_idx) = self.advance_idx();
            match tok.kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => depth -= 1,
                TokenKind::Shr => depth = depth.saturating_sub(2),
                TokenKind::Comma if depth == 1 => expect_param = true,
                TokenKind::Colon if depth == 1 => expect_param = false,
                TokenKind::Ident if depth == 1 && expect_param => {
                    params.push(self.lex_at(tok_idx).to_string());
                    expect_param = false;
                }
                _ => {}
            }
        }
        params
    }

    pub(super) fn precollect_generic_fn_templates(&mut self, stop_on_rbrace: bool) {
        let saved = self.cursor;
        let mut pending_attrs = ParsedAttrFlags::default();
        while !self.is_eof() {
            if stop_on_rbrace && self.peek().kind == TokenKind::RBrace {
                break;
            }
            if self.peek().kind == TokenKind::Hash {
                let attr_span = self.peek().span;
                let flags = self.parse_attribute_flags();
                pending_attrs.merge_from(flags, &mut self.errors, attr_span);
                continue;
            }
            self.skip_visibility();
            if self.is_eof() || (stop_on_rbrace && self.peek().kind == TokenKind::RBrace) {
                break;
            }
            let attrs = std::mem::take(&mut pending_attrs);
            if attrs.cfg_disabled {
                self.skip_prescan_item();
                continue;
            }
            let mut fn_off = 0usize;
            if self.peek().kind == TokenKind::KwUnsafe {
                fn_off += 1;
            }
            if self.peek_n(fn_off).kind == TokenKind::Ident && self.peek_n_lex(fn_off) == "extern" {
                fn_off += 1;
                if self.peek_n(fn_off).kind == TokenKind::StrLit {
                    fn_off += 1;
                }
            }
            if self.peek_n(fn_off).kind == TokenKind::KwFn
                && self.peek_n(fn_off + 1).kind == TokenKind::Ident
                && self.peek_n(fn_off + 2).kind == TokenKind::Lt
            {
                self.capture_generic_fn_template(attrs);
                continue;
            }
            self.skip_prescan_item();
        }
        self.cursor = saved;
    }

    pub(super) fn skip_prescan_item(&mut self) {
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

    pub(super) fn collect_param_type_tokens(&mut self) -> Vec<Vec<(bool, String)>> {
        let mut out = Vec::new();
        if self.peek().kind != TokenKind::LParen {
            return out;
        }
        self.advance();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            let mut param_toks: Vec<(bool, String)> = Vec::new();
            let mut angle = 0usize;
            let mut paren = 0usize;
            let mut brack = 0usize;
            let mut colon_idx: Option<usize> = None;
            while !self.is_eof() {
                let tk = self.peek();
                if angle == 0 && paren == 0 && brack == 0 {
                    if tk.kind == TokenKind::RParen || tk.kind == TokenKind::Comma {
                        break;
                    }
                    if tk.kind == TokenKind::Colon && colon_idx.is_none() {
                        colon_idx = Some(param_toks.len());
                    }
                }
                let lx = self.peek_lex().to_string();
                if matches!(tk.kind, TokenKind::IntLit(_))
                    && lx.starts_with('\'')
                    && !lx.ends_with('\'')
                {
                    let mut merged = lx;
                    let mut last_end = tk.span.end;
                    self.advance();
                    while !self.is_eof() {
                        let nxt = self.peek();
                        if nxt.span.start != last_end {
                            break;
                        }
                        let nlx = self.peek_lex();
                        if nlx.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                            merged.push_str(nlx);
                            last_end = nxt.span.end;
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    param_toks.push((false, merged));
                    continue;
                }
                match tk.kind {
                    TokenKind::Lt => angle += 1,
                    TokenKind::Gt => angle = angle.saturating_sub(1),
                    TokenKind::Shr => angle = angle.saturating_sub(2),
                    TokenKind::LParen => paren += 1,
                    TokenKind::RParen => paren = paren.saturating_sub(1),
                    TokenKind::LBracket => brack += 1,
                    TokenKind::RBracket => brack = brack.saturating_sub(1),
                    _ => {}
                }
                self.advance();
                param_toks.push((tk.kind == TokenKind::Ident && !lx.starts_with('\''), lx));
            }
            if let Some(ci) = colon_idx {
                out.push(param_toks[(ci + 1)..].to_vec());
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        if self.peek().kind == TokenKind::RParen {
            self.advance();
        }
        out
    }

    pub(super) fn capture_generic_fn_template(&mut self, attrs: ParsedAttrFlags) {
        let is_cfg_test = attrs.is_cfg_test || self.in_cfg_test_mod;
        let mut is_unsafe = false;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
            self.advance();
            if self.peek().kind == TokenKind::StrLit {
                self.advance();
            }
        }
        let fn_start = self.cursor;
        if self.peek().kind != TokenKind::KwFn {
            return;
        }
        self.advance();
        if self.peek().kind != TokenKind::Ident {
            return;
        }
        let (_, name_idx) = self.advance_idx();
        let raw_name = self.lex_at(name_idx).to_string();
        let type_params = self.parse_generic_param_names();
        let param_type_tokens = self.collect_param_type_tokens();
        let mut brack = 0usize;
        let mut paren = 0usize;
        while !self.is_eof() {
            let k = self.peek().kind;
            if brack == 0 && paren == 0 && matches!(k, TokenKind::LBrace | TokenKind::Semi) {
                break;
            }
            match k {
                TokenKind::LBracket => brack += 1,
                TokenKind::RBracket => brack = brack.saturating_sub(1),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                _ => {}
            }
            self.advance();
        }
        if self.peek().kind != TokenKind::LBrace {
            if self.peek().kind == TokenKind::Semi {
                self.advance();
            }
            return;
        }
        self.advance();
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            match self.advance().kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => depth -= 1,
                _ => {}
            }
        }
        let fn_end = self.cursor.saturating_sub(1);
        let fn_tokens = snapshot_body_tokens(
            self.source,
            &self.tokens,
            self.token_lexemes.as_deref(),
            fn_start,
            fn_end,
        );
        let impl_struct = self
            .current_impl
            .as_ref()
            .map(|(sidx, _, sname)| (*sidx, sname.clone()));
        let mod_prefix = if impl_struct.is_none() && !self.mod_stack.is_empty() {
            Some(self.mod_stack.join("::"))
        } else {
            None
        };
        let tmpl_key = if let Some((_, ref sname)) = impl_struct {
            format!("{}::{}", sname, raw_name)
        } else if let Some(ref mp) = mod_prefix {
            let qual = format!("{}::{}", mp, raw_name);
            self.mod_local_fns.insert(raw_name.clone(), qual.clone());
            qual
        } else {
            raw_name.clone()
        };
        self.generic_fn_templates.insert(
            tmpl_key,
            GenericFnTemplate {
                name: raw_name,
                mod_prefix,
                impl_struct,
                is_cfg_test,
                is_unsafe,
                inline_hint: attrs.inline_hint,
                is_cold: attrs.is_cold,
                is_intrinsic: attrs.is_intrinsic,
                type_params,
                param_type_tokens,
                fn_tokens,
            },
        );
    }

    pub(super) fn capture_body_tokens(&mut self) -> Vec<(bool, String)> {
        let start = self.cursor;
        self.expect(TokenKind::LBrace, "`{`");
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            match self.advance().kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => depth -= 1,
                _ => {}
            }
        }
        let end = self.cursor.saturating_sub(1);
        snapshot_body_tokens(
            self.source,
            &self.tokens,
            self.token_lexemes.as_deref(),
            start,
            end,
        )
    }

    pub(super) fn parse_top_impl(&mut self) {
        if self.peek_n(1).kind == TokenKind::Lt {
            let saved = self.cursor;
            self.advance(); // `impl`
            let impl_type_params = self.parse_generic_param_names();
            let (_, first_idx) = self.expect_idx(TokenKind::Ident, "type or trait name");
            let mut target_name = self.lex_at(first_idx).to_string();
            let mut trait_prefix = None;
            self.skip_angle_args();
            if self.peek().kind == TokenKind::KwFor {
                trait_prefix = Some(target_name);
                self.advance();
                let (_, st_idx) = self.expect_idx(TokenKind::Ident, "target struct name");
                target_name = self.lex_at(st_idx).to_string();
                self.skip_angle_args();
            }
            if self.generic_templates.contains_key(&target_name) {
                while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                    self.advance();
                }
                let body_tokens = self.capture_body_tokens();
                if let Some(tmpl) = self.generic_templates.get_mut(&target_name) {
                    tmpl.impl_blocks.push(GenericImplTemplate {
                        trait_prefix,
                        impl_type_params,
                        body_tokens,
                    });
                }
                return;
            }
            self.cursor = saved;
        }
        self.parse_concrete_impl_block();
    }

    pub(super) fn parse_trait_decl(&mut self, lang_item: Option<LangItem>) {
        let kw = self.expect(TokenKind::KwTrait, "`trait`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "trait name");
        let name = self.intern_at(name_idx);
        if let Some(lang) = lang_item {
            self.table.cold.set_lang_item(lang, name);
        }
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut required_methods = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.skip_visibility();
            if self.peek().kind == TokenKind::KwFn {
                self.advance();
                let (_, m_idx) = self.expect_idx(TokenKind::Ident, "trait method name");
                let m_sym = self.intern_at(m_idx);
                let mut brack = 0usize;
                let mut paren = 0usize;
                while !self.is_eof() {
                    let k = self.peek().kind;
                    if brack == 0
                        && paren == 0
                        && matches!(k, TokenKind::Semi | TokenKind::LBrace | TokenKind::RBrace)
                    {
                        break;
                    }
                    match k {
                        TokenKind::LBracket => brack += 1,
                        TokenKind::RBracket => brack = brack.saturating_sub(1),
                        TokenKind::LParen => paren += 1,
                        TokenKind::RParen => paren = paren.saturating_sub(1),
                        _ => {}
                    }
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

    pub(super) fn parse_concrete_impl_block(&mut self) {
        let kw = self.expect(TokenKind::KwImpl, "`impl`");
        self.skip_angle_args();
        let (_, first_idx) = self.expect_idx(TokenKind::Ident, "type or trait name");
        let first_raw = self.lex_at(first_idx).to_string();
        let first_resolved = if self.generic_templates.contains_key(&first_raw)
            && self.peek().kind == TokenKind::Lt
        {
            let targs = self.parse_angle_type_args();
            self.ensure_monomorphized(&first_raw, &targs)
                .unwrap_or(first_raw)
        } else {
            self.skip_angle_args();
            first_raw
        };
        let (trait_sym, raw_ty_name) = if self.peek().kind == TokenKind::KwFor {
            self.advance();
            let (_, st_idx) = self.expect_idx(TokenKind::Ident, "target struct name");
            let st_raw = self.lex_at(st_idx).to_string();
            let sname = if self.generic_templates.contains_key(&st_raw)
                && self.peek().kind == TokenKind::Lt
            {
                let targs = self.parse_angle_type_args();
                self.ensure_monomorphized(&st_raw, &targs).unwrap_or(st_raw)
            } else {
                self.skip_angle_args();
                st_raw
            };
            (Some(self.intern_at(first_idx)), sname)
        } else {
            (None, first_resolved)
        };
        let found_struct = self
            .lookup_struct_by_name(&raw_ty_name)
            .map(|(i, sd)| (i, sd.name, self.table.symbols.resolve(sd.name).to_string()));
        let (sidx, ty_sym, ty_name) = match found_struct {
            Some((i, sym, name_str)) => (i, sym, name_str),
            None => {
                let ssym = self.table.symbols.intern(&raw_ty_name);
                (0, ssym, raw_ty_name)
            }
        };
        let struct_exists = self.lookup_struct(ty_sym).is_some();
        while !self.is_eof() && self.peek_lex() == "where" {
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
        }
        self.expect(TokenKind::LBrace, "`{`");
        let mut implemented_methods = Vec::new();
        self.current_impl = Some((sidx, ty_sym, ty_name));
        let mut pending_attrs = ParsedAttrFlags::default();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let attr_span = self.peek().span;
                let flags = self.parse_attribute_flags();
                pending_attrs.merge_from(flags, &mut self.errors, attr_span);
                continue;
            }
            self.skip_visibility();
            if pending_attrs.cfg_disabled {
                pending_attrs = ParsedAttrFlags::default();
                self.skip_prescan_item();
                continue;
            }
            if matches!(self.peek().kind, TokenKind::KwFn | TokenKind::KwUnsafe) {
                let m_off = if self.peek().kind == TokenKind::KwUnsafe { 2 } else { 1 };
                let m_tok = self.peek_n(m_off);
                if Self::is_ident_like(m_tok.kind) {
                    implemented_methods.push(self.intern_at(self.cursor + m_off));
                }
                let fn_attrs = std::mem::take(&mut pending_attrs);
                self.parse_function(fn_attrs);
            } else if self.peek().kind == TokenKind::KwConst {
                pending_attrs = ParsedAttrFlags::default();
                self.parse_const_decl();
            } else {
                pending_attrs = ParsedAttrFlags::default();
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.current_impl = None;
        if let Some(tr_name) = trait_sym {
            if self.table.symbols.resolve(tr_name) == "Drop" && struct_exists {
                self.table.set_struct_has_drop(sidx, true);
                if let Some(sdef) = self.table.structs.get_mut(sidx) {
                    sdef.is_copy = false;
                }
            }
            self.table.trait_impls.push(TraitImplDef {
                trait_name: tr_name,
                struct_name: ty_sym,
                implemented_methods,
                span: Span::new(kw.span.start, rb.span.end),
            });
        }
    }

    pub(super) fn parse_function(&mut self, attrs: ParsedAttrFlags) {
        self.slice_vars.clear();
        self.str_vars.clear();
        self.array_vars.clear();
        self.vec_vars.clear();
        self.untyped_vec_vars.clear();
        self.untyped_vec_links.clear();
        self.inferred_let_vars.clear();
        self.map_vars.clear();
        self.string_vars.clear();
        self.bytes_alias_str.clear();
        self.result_vars.clear();
        self.local_structs.clear();
        self.local_enums.clear();
        self.local_unions.clear();
        self.ref_params.clear();
        self.ref_param_kinds.clear();
        self.closure_vars.clear();
        self.last_closure_expr = None;
        self.scoped_scalars.clear();
        self.scalar_var_types.clear();
        self.pending_stmts.clear();
        self.active_generic_params.clear();
        self.current_fn_name = None;
        self.current_fn_params.clear();
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        self.expected_atomic_ty = None;
        self.expected_ptr_ty = None;
        self.expected_transmute_ty = None;
        let mut is_unsafe = false;
        let mut fn_start_span = self.peek().span;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
            if !is_unsafe {
                fn_start_span = self.peek().span;
            }
            self.advance();
            if self.peek().kind == TokenKind::StrLit {
                self.advance();
            }
        }
        if self.peek().kind == TokenKind::KwFn
            && self.peek_n(1).kind == TokenKind::Ident
            && self.peek_n(2).kind == TokenKind::Lt
        {
            let raw_fn = self.peek_n_lex(1).to_string();
            let tmpl_key = if let Some((_, _, ref impl_name)) = self.current_impl {
                format!("{}::{}", impl_name, raw_fn)
            } else if !self.mod_stack.is_empty() {
                self.qualify_in_mod(&raw_fn)
            } else {
                raw_fn
            };
            if !self.generic_fn_templates.contains_key(&tmpl_key) {
                let saved = self.cursor;
                self.capture_generic_fn_template(attrs);
                if let Some(tmpl) = self.generic_fn_templates.get_mut(&tmpl_key) {
                    tmpl.is_unsafe |= is_unsafe;
                }
                self.cursor = saved;
            }
        }
        let fn_tok = self.expect(TokenKind::KwFn, "`fn`");
        let start_pos = if is_unsafe { fn_start_span.start } else { fn_tok.span.start };
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "function name");
        let name = if let Some((_, _, ref impl_name)) = self.current_impl {
            let full = format!("{}::{}", impl_name, self.lex_at(name_idx));
            self.table.symbols.intern(&full)
        } else if !self.mod_stack.is_empty() {
            let raw_fn_name = self.lex_at(name_idx).to_string();
            let qual = self.qualify_in_mod(&raw_fn_name);
            self.mod_local_fns.insert(raw_fn_name, qual.clone());
            self.table.symbols.intern(&qual)
        } else {
            self.intern_at(name_idx)
        };
        let mut is_generic = false;
        if self.peek().kind == TokenKind::Lt {
            is_generic = true;
            for tp in self.parse_generic_param_names() {
                self.active_generic_params.insert(tp);
            }
        }
        self.expect(TokenKind::LParen, "`(`");
        let mut params = Vec::new();
        let mut param_borrows: Vec<Option<BorrowKind>> = Vec::new();
        let mut param_muts: Vec<bool> = Vec::new();
        let mut receiver_struct = None;
        let mut receiver_borrow = None;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if let Some((sidx, _, _)) = self.current_impl {
                let self_match = if self.peek().kind == TokenKind::Amp {
                    if self.peek_n(1).kind == TokenKind::KwMut && self.peek_n_lex(2) == "self" {
                        Some((2usize, Some(BorrowKind::Mutable), true))
                    } else if self.peek_n_lex(1) == "self" {
                        Some((1usize, Some(BorrowKind::Shared), false))
                    } else {
                        None
                    }
                } else if self.peek_lex() == "self" {
                    Some((0usize, None, false))
                } else if self.peek().kind == TokenKind::KwMut && self.peek_n_lex(1) == "self" {
                    Some((1usize, None, true))
                } else {
                    None
                };
                if let Some((skip_cnt, bkind, is_mut_recv)) = self_match {
                    for _ in 0..skip_cnt {
                        self.advance();
                    }
                    let (_, self_idx) = self.advance_idx();
                    let self_sym = self.intern_at(self_idx);
                    receiver_struct = Some(sidx);
                    receiver_borrow = bkind;
                    if let Some(bk) = bkind {
                        self.ref_params.insert(self_sym);
                        self.ref_param_kinds.insert(self_sym, bk);
                    }
                    self.local_structs.insert(self_sym, sidx);
                    params.push((self_sym, TypeId::struct_type(sidx as u32)));
                    param_borrows.push(bkind);
                    param_muts.push(is_mut_recv);
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    }
                    continue;
                }
            }
            let mut is_mut_binding = false;
            if self.peek().kind == TokenKind::KwMut {
                is_mut_binding = true;
                self.advance();
            }
            let (_, p_idx) = self.expect_idx(TokenKind::Ident, "parameter");
            let p_sym = self.intern_at(p_idx);
            self.expect(TokenKind::Colon, "`:`");
            let (p_ty, p_borrow) = self.parse_type_with_borrow();
            if let Some(bk) = p_borrow {
                self.ref_params.insert(p_sym);
                self.ref_param_kinds.insert(p_sym, bk);
            } else if let Some(bk) = p_ty.borrow_kind() {
                self.ref_param_kinds.insert(p_sym, bk);
                if p_ty.is_explicit_ref() {
                    self.ref_params.insert(p_sym);
                }
            }
            if p_ty == TypeId::GENERIC_T {
                is_generic = true;
            }
            let base_p_ty = p_ty.strip_ref();
            if base_p_ty == TypeId::STR {
                self.str_vars.insert(p_sym);
                self.slice_vars.insert(p_sym);
            } else if base_p_ty == TypeId::BYTES {
                self.slice_vars.insert(p_sym);
            } else if let TypeKind::ArrayI32(arr_len) = p_ty.classify() {
                self.array_vars.insert(p_sym, arr_len as u32);
            } else if let TypeKind::Vec(elem_ty) = p_ty.classify() {
                self.vec_vars.insert(p_sym, elem_ty);
            } else if let TypeKind::Map(k_ty, v_ty) = p_ty.classify() {
                self.map_vars.insert(p_sym, (k_ty, v_ty));
            } else if base_p_ty == TypeId::STRING {
                self.string_vars.insert(p_sym);
            } else if let TypeKind::Enum(eidx) = p_ty.classify() {
                self.local_enums.insert(p_sym, eidx);
                if self
                    .table
                    .enums
                    .get(eidx)
                    .map(|e| {
                        let en = self.table.symbols.resolve(e.name);
                        en == "Result" || en.starts_with("__Result_")
                    })
                    .unwrap_or(false)
                {
                    self.result_vars.insert(p_sym);
                }
            } else if let TypeKind::Struct(sidx) = p_ty.classify() {
                self.local_structs.insert(p_sym, sidx);
            } else if let TypeKind::Union(uidx) = p_ty.classify() {
                self.local_unions.insert(p_sym, uidx);
            } else {
                self.scoped_scalars.insert(p_sym);
                if p_ty != TypeId::UNKNOWN {
                    self.scalar_var_types.insert(p_sym, p_ty);
                }
            }
            params.push((p_sym, p_ty));
            param_borrows.push(p_borrow);
            param_muts.push(p_borrow == Some(BorrowKind::Mutable) || is_mut_binding);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen, "`)`");
        let mut return_ty = TypeId::UNIT;
        let mut return_borrow = None;
        if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let (rty, rbor) = self.parse_type_with_borrow();
            return_ty = rty;
            return_borrow = rbor;
        }
        while !self.is_eof() && self.peek_lex() == "where" {
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
        }
        self.current_return_ty = return_ty;
        self.current_fn_name = Some(name);
        self.current_fn_params = params.clone();
        let (mut items, blk_span) = self.parse_stmt_vec();
        if return_ty == TypeId::F32 {
            if let Some((StmtView::Expr(e) | StmtView::Return(e), _)) = items.last_mut() {
                let retyped = self.retype_unsuffixed_float_to_f32(*e);
                *e = retyped;
            }
        } else if Self::is_64bit_int_ty(return_ty) {
            if let Some((StmtView::Expr(e) | StmtView::Return(e), _)) = items.last_mut() {
                let retyped = self.retype_unsuffixed_int_to_64(*e, return_ty);
                *e = retyped;
            }
        }
        self.current_fn_name = None;
        self.current_fn_params.clear();
        self.active_generic_params.clear();
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&items);
        let fn_idx = self.table.functions.len();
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
            span: Span::new(start_pos, blk_span.end),
        });
        if is_unsafe {
            self.table.cold.set_fn_unsafe(fn_idx, true);
        }
        if let Some(lang) = attrs.lang_item {
            self.table.cold.set_lang_item(lang, name);
        }
        if attrs.inline_hint != InlineHint::None {
            self.table.cold.set_fn_inline_hint(fn_idx, attrs.inline_hint);
        }
        if attrs.is_cold {
            self.table.cold.set_fn_cold(fn_idx, true);
        }
        if attrs.is_intrinsic {
            self.table.cold.set_fn_intrinsic(fn_idx, true);
        }
        self.table.set_fn_attrs(
            fn_idx,
            FnAttrFlags {
                is_test: attrs.is_test,
                is_cfg_test: attrs.is_cfg_test || self.in_cfg_test_mod,
            },
        );
        self.table.set_fn_param_borrows(fn_idx, param_borrows);
        self.table.set_fn_param_muts(fn_idx, param_muts);
        self.table.set_fn_ret_borrow(fn_idx, return_borrow);
    }
}
