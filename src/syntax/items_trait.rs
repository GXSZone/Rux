//! Trait, impl block, and generic template item parsers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `stmt`, `parser`, `ty`, `state`, and `lexer`.

use crate::core::cold_meta::{FnColdAttr, CrateAttrOp, TraitExtEntry, ColdEntryUpdate};
use crate::core::cold_meta::{
    FnTraitBoundsMeta, GenericParamKind, InlineHint, LangItem, TraitDefExt, TraitImplExt,
};
use crate::core::pod_ast::{FnAttrFlags, FunctionDef, StmtView, TraitDef, TraitImplDef};
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::snapshot_body_tokens;
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{
    GenericFnTemplate, GenericImplTemplate, ImplTargetContext, ParsedAttrFlags, PodParser,
    TraitImplDefaultCandidate, TraitTemplateEntry,
};
use std::collections::{HashMap, HashSet};

impl<'a> PodParser<'a> {
    pub(super) fn parse_generic_param_names(&mut self) -> Vec<String> {
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return params;
        }
        self.advance();
        let mut depth = 1usize;
        let mut paren = 0usize;
        let mut expect_param = true;
        while !self.is_eof() && depth > 0 {
            if depth == 1 && paren == 0 && self.try_parse_lifetime_sym().is_some() {
                expect_param = false;
                continue;
            }
            let (tok, tok_idx) = self.advance_idx();
            match tok.kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => depth -= 1,
                TokenKind::Shr => depth = depth.saturating_sub(2),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                TokenKind::Comma if depth == 1 && paren == 0 => expect_param = true,
                TokenKind::Colon if depth == 1 && paren == 0 => expect_param = false,
                TokenKind::Ident if depth == 1 && paren == 0 && expect_param => {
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
            .and_then(|c| c.struct_idx.map(|sidx| (sidx, c.target_name.clone())));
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

    fn has_top_level_for_before_brace(&self) -> bool {
        let mut idx = self.cursor;
        let mut angle = 0usize;
        let mut paren = 0usize;
        let mut brack = 0usize;
        while idx < self.tokens.len() {
            let tok = self.tokens[idx];
            match tok.kind {
                TokenKind::Eof | TokenKind::LBrace => break,
                TokenKind::Lt => angle += 1,
                TokenKind::Gt => angle = angle.saturating_sub(1),
                TokenKind::Shr => angle = angle.saturating_sub(2),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                TokenKind::LBracket => brack += 1,
                TokenKind::RBracket => brack = brack.saturating_sub(1),
                TokenKind::KwFor if angle == 0 && paren == 0 && brack == 0 => return true,
                TokenKind::Ident
                    if angle == 0
                        && paren == 0
                        && brack == 0
                        && self.lex_at(idx) == "where" =>
                {
                    break;
                }
                _ => {}
            }
            idx += 1;
        }
        false
    }

    pub(super) fn parse_top_impl(&mut self) {
        let saved = self.cursor;
        if self.peek().kind == TokenKind::KwUnsafe {
            self.advance();
        }
        if self.peek_n(1).kind == TokenKind::Lt {
            self.advance(); // `impl`
            let impl_type_params = self.parse_generic_param_names();
            if self.peek().kind == TokenKind::Bang {
                self.advance();
            }
            if Self::is_ident_like(self.peek().kind) {
                let (_, first_idx) = self.advance_idx();
                let mut target_name = self.lex_at(first_idx).to_string();
                let mut trait_prefix = None;
                self.skip_angle_args();
                if self.peek().kind == TokenKind::KwFor {
                    trait_prefix = Some(target_name);
                    self.advance();
                    if Self::is_ident_like(self.peek().kind) {
                        let (_, st_idx) = self.advance_idx();
                        target_name = self.lex_at(st_idx).to_string();
                        self.skip_angle_args();
                    } else {
                        target_name = String::new();
                    }
                }
                if self.generic_templates.contains_key(&target_name) {
                    while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                        self.advance();
                    }
                    let body_tokens = self.capture_body_tokens();
                    let is_trait_impl = trait_prefix.is_some();
                    if let Some(tmpl) = self.generic_templates.get_mut(&target_name) {
                        tmpl.impl_blocks.push(GenericImplTemplate {
                            trait_prefix,
                            impl_type_params,
                            body_tokens,
                        });
                    }
                    if !is_trait_impl {
                        return;
                    }
                }
            }
        }
        self.cursor = saved;
        self.parse_concrete_impl_block();
    }

    pub(super) fn parse_trait_decl(&mut self, lang_item: Option<LangItem>) {
        let mut is_unsafe = false;
        let mut is_auto = false;
        let start_pos = self.peek().span.start;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "auto" {
            is_auto = true;
            self.advance();
        }
        let _kw = self.expect(TokenKind::KwTrait, "`trait`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "trait name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        if let Some(lang) = lang_item {
            self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, name));
        }

        let saved_active = self.active_generic_params.clone();
        let saved_trait_ctx = self.current_trait_ctx.replace((name, qual_name.clone()));

        let generic_params = self.parse_generic_params_spec();
        let trait_type_params: Vec<String> = generic_params
            .iter()
            .filter(|p| p.kind == GenericParamKind::Type)
            .map(|p| self.table.symbols.resolve(p.name).to_string())
            .collect();
        let super_traits = if self.peek().kind == TokenKind::Colon {
            self.advance();
            self.parse_trait_bound_list().0
        } else {
            Vec::new()
        };
        let where_clauses = self.parse_where_clauses();

        self.expect(TokenKind::LBrace, "`{`");
        let mut required_methods = Vec::new();
        let mut assoc_types = Vec::new();
        let mut methods = Vec::new();
        let mut assoc_default_srcs = HashMap::new();
        let mut default_methods = HashMap::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_flags();
                continue;
            }
            self.skip_visibility();
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "type" {
                assoc_types.push(self.parse_trait_assoc_type_item(&mut assoc_default_srcs));
            } else if matches!(self.peek().kind, TokenKind::KwFn | TokenKind::KwUnsafe) {
                methods.push(self.parse_trait_method_item(
                    &trait_type_params,
                    &mut required_methods,
                    &mut default_methods,
                ));
            } else if self.peek().kind != TokenKind::RBrace {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.active_generic_params = saved_active;
        self.current_trait_ctx = saved_trait_ctx;

        self.trait_templates.insert(
            qual_name,
            TraitTemplateEntry {
                assoc_default_srcs,
                default_methods,
            },
        );
        let span = Span::new(start_pos, rb.span.end);
        let trait_idx = self.table.traits.len() as u32;
        self.table.traits.push(TraitDef {
            name,
            name_span: name_tok.span,
            required_methods,
            span,
        });
        self.table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
            trait_idx,
            name,
            generic_params,
            super_traits,
            where_clauses,
            assoc_types,
            methods,
            is_unsafe,
            is_auto,
            span,
        }));
    }

    pub(super) fn parse_concrete_impl_block(&mut self) {
        let mut is_unsafe = false;
        let start_pos = self.peek().span.start;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        let _kw = self.expect(TokenKind::KwImpl, "`impl`");
        let saved_active = self.active_generic_params.clone();
        let generic_params = self.parse_generic_params_spec();
        let has_type_generic_params = generic_params
            .iter()
            .any(|g| g.kind == crate::core::cold_meta::GenericParamKind::Type);

        let is_negative = if self.peek().kind == TokenKind::Bang {
            self.advance();
            true
        } else {
            false
        };

        let is_trait_impl = is_negative || self.has_top_level_for_before_brace();
        let mut trait_sym = None;
        let mut trait_name_str = None;
        let mut trait_args = Vec::new();
        let mut trait_arg_srcs = Vec::new();

        if is_trait_impl {
            let (_, first_idx) = self.expect_idx(TokenKind::Ident, "trait name");
            let mut segs = vec![self.lex_at(first_idx).to_string()];
            while self.peek().kind == TokenKind::ColonColon
                && Self::is_ident_like(self.peek_n(1).kind)
            {
                self.advance();
                let (_, seg_idx) = self.advance_idx();
                segs.push(self.lex_at(seg_idx).to_string());
            }
            let resolved = self.resolve_module_path(&segs);
            let joined = if resolved.is_empty() {
                segs.join("::")
            } else {
                resolved.join("::")
            };
            let aliased = self
                .use_aliases
                .get(&joined)
                .cloned()
                .unwrap_or(joined);
            let short = aliased
                .rsplit_once("::")
                .map(|(_, s)| s.to_string())
                .unwrap_or_else(|| aliased.clone());
            let matched_name = self
                .table
                .traits
                .iter()
                .find(|t| {
                    let tn = self.table.symbols.resolve(t.name);
                    tn == aliased || tn == short
                })
                .map(|t| self.table.symbols.resolve(t.name).to_string())
                .unwrap_or(short);
            trait_sym = Some(self.table.symbols.intern(&matched_name));
            trait_name_str = Some(matched_name);
            if self.peek().kind == TokenKind::Lt {
                trait_arg_srcs = self
                    .parse_angle_type_args()
                    .into_iter()
                    .filter(|s| !s.trim_start().starts_with('\''))
                    .collect();
                trait_args = trait_arg_srcs
                    .iter()
                    .map(|s| self.parse_type_from_str(s))
                    .collect();
            }
            self.expect(TokenKind::KwFor, "`for`");
        }

        let target = self.parse_impl_target_type(has_type_generic_params);
        let where_clauses = self.parse_where_clauses();
        let struct_exists = target
            .struct_idx
            .is_some_and(|i| i < self.table.structs.len());

        self.expect(TokenKind::LBrace, "`{`");
        let mut implemented_methods = Vec::new();
        let mut overridden_methods = HashSet::new();
        let mut assoc_types = Vec::new();
        let mut assoc_type_srcs = HashMap::new();
        let fn_start_idx = self.table.functions.len();

        self.current_impl = Some(ImplTargetContext {
            struct_idx: target.struct_idx,
            target_ty: target.target_ty,
            target_name: target.target_prefix.clone(),
            trait_name: trait_name_str.clone(),
            assoc_type_srcs: HashMap::new(),
            assoc_type_params: HashMap::new(),
        });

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
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "type" {
                pending_attrs = ParsedAttrFlags::default();
                assoc_types.push(self.parse_impl_assoc_type_item(&mut assoc_type_srcs));
            } else if matches!(self.peek().kind, TokenKind::KwFn | TokenKind::KwUnsafe) {
                let m_off = if self.peek().kind == TokenKind::KwUnsafe { 2 } else { 1 };
                let m_tok = self.peek_n(m_off);
                if Self::is_ident_like(m_tok.kind) {
                    let m_str = self.lex_at(self.cursor + m_off).to_string();
                    implemented_methods.push(self.table.symbols.intern(&m_str));
                    overridden_methods.insert(m_str);
                }
                let fn_attrs = std::mem::take(&mut pending_attrs);
                if target.is_concrete {
                    self.parse_function(fn_attrs);
                } else {
                    self.skip_prescan_item();
                }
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
        self.active_generic_params = saved_active;

        if let Some(tr_sym) = trait_sym {
            let span = Span::new(start_pos, rb.span.end);
            if self.table.symbols.resolve(tr_sym) == "Drop"
                && struct_exists
                && !is_negative
            {
                if let Some(sidx) = target.struct_idx {
                    self.table.set_struct_has_drop(sidx, true);
                    let derived_copy_span = self
                        .table
                        .structs
                        .get_mut(sidx)
                        .and_then(|sdef| {
                            if sdef.is_copy {
                                sdef.is_copy = false;
                                Some(sdef.span)
                            } else {
                                None
                            }
                        });
                    if let Some(copy_span) = derived_copy_span {
                        let copy_sym = self.table.symbols.intern("Copy");
                        let copy_idx = self.table.trait_impls.len() as u32;
                        self.table.trait_impls.push(TraitImplDef {
                            trait_name: copy_sym,
                            struct_name: target.target_sym,
                            implemented_methods: Vec::new(),
                            span: copy_span,
                        });
                        self.table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
                            impl_idx: copy_idx,
                            trait_name: copy_sym,
                            trait_args: Vec::new(),
                            target_ty: target.target_ty,
                            target_name: target.target_sym,
                            generic_params: Vec::new(),
                            where_clauses: Vec::new(),
                            assoc_types: Vec::new(),
                            is_negative: false,
                            is_unsafe: false,
                            span: copy_span,
                        }));
                    }
                }
            }
            let impl_idx = self.table.trait_impls.len() as u32;
            self.table.trait_impls.push(TraitImplDef {
                trait_name: tr_sym,
                struct_name: target.target_sym,
                implemented_methods,
                span,
            });
            self.table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
                impl_idx,
                trait_name: tr_sym,
                trait_args,
                target_ty: target.target_ty,
                target_name: target.target_sym,
                generic_params,
                where_clauses,
                assoc_types,
                is_negative,
                is_unsafe,
                span,
            }));
            if target.is_concrete && !is_negative {
                if let Some(tr_str) = trait_name_str {
                    let t_prefix = target.target_prefix.clone();
                    let default_names: Vec<String> = self
                        .trait_templates
                        .get(&tr_str)
                        .or_else(|| tr_str.rsplit_once("::").and_then(|(_, s)| self.trait_templates.get(s)))
                        .map(|te| {
                            te.default_methods
                                .keys()
                                .filter(|m| !overridden_methods.contains(*m))
                                .cloned()
                                .collect()
                        })
                        .unwrap_or_default();
                    self.trait_impl_candidates.push(TraitImplDefaultCandidate {
                        trait_name: tr_str,
                        target_src: target.target_src,
                        target_prefix: target.target_prefix,
                        target_ty: target.target_ty,
                        trait_type_args: trait_arg_srcs,
                        assoc_type_srcs,
                        overridden_methods,
                    });
                    if !default_names.is_empty() && fn_start_idx < self.table.functions.len() {
                        let fn_end_idx = self.table.functions.len();
                        let mut to_synth = Vec::new();
                        for f in &self.table.functions[fn_start_idx..fn_end_idx] {
                            for off in 0..f.stmt_len as usize {
                                if let Some((stmt, _)) = self.table.pod.stmt_node(crate::core::StmtId(f.stmt_start + off as u32)) {
                                    self.collect_called_methods_in_stmt(stmt, &t_prefix, &default_names, &mut to_synth);
                                }
                            }
                        }
                        for mname in to_synth {
                            let _ = self.ensure_trait_default_method_monomorphized(&t_prefix, &mname);
                        }
                    }
                }
            }
        }
    }

    fn register_param_var_in_scope(&mut self, p_sym: SymbolId, p_ty: TypeId) {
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
            if let Some(&(cidx, _, ref fn_name)) = self.closure_env_by_struct.get(&sidx) {
                self.closure_vars.insert(
                    p_sym,
                    crate::syntax::state::ClosureBinding {
                        fn_name: fn_name.clone(),
                        env_struct_idx: Some(sidx),
                        closure_idx: cidx,
                        fn_ptr_adapter: None,
                    },
                );
            }
        } else if let TypeKind::Union(uidx) = p_ty.classify() {
            self.local_unions.insert(p_sym, uidx);
        } else {
            if p_ty.is_fn_ptr() {
                self.fn_ptr_vars.insert(p_sym, p_ty);
            } else {
                self.scoped_scalars.insert(p_sym);
            }
            if p_ty != TypeId::UNKNOWN {
                self.scalar_var_types.insert(p_sym, p_ty);
            }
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
        self.fn_ptr_vars.clear();
        self.tuple_lit_types.clear();
        self.expected_fn_sig = None;
        self.pending_stmts.clear();
        let saved_active_generics = self.active_generic_params.clone();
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
            let tmpl_key = if let Some(ref ctx) = self.current_impl {
                format!("{}::{}", ctx.target_name, raw_fn)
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
        let name = if let Some(ref ctx) = self.current_impl {
            let full = format!("{}::{}", ctx.target_name, self.lex_at(name_idx));
            self.table.symbols.intern(&full)
        } else if !self.mod_stack.is_empty() {
            let raw_fn_name = self.lex_at(name_idx).to_string();
            let qual = self.qualify_in_mod(&raw_fn_name);
            self.mod_local_fns.insert(raw_fn_name, qual.clone());
            self.table.symbols.intern(&qual)
        } else {
            self.intern_at(name_idx)
        };
        let fn_gen_params = self.parse_generic_params_spec();
        let mut is_generic = !fn_gen_params.is_empty();
        self.expect(TokenKind::LParen, "`(`");
        let mut params = Vec::new();
        let mut param_borrows: Vec<Option<BorrowKind>> = Vec::new();
        let mut param_muts: Vec<bool> = Vec::new();
        let mut receiver_struct = None;
        let mut receiver_borrow = None;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if let Some((impl_sidx, impl_ty)) = self
                .current_impl
                .as_ref()
                .map(|c| (c.struct_idx, c.target_ty))
            {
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
                    receiver_struct = impl_sidx;
                    receiver_borrow = bkind;
                    if let Some(bk) = bkind {
                        self.ref_params.insert(self_sym);
                        self.ref_param_kinds.insert(self_sym, bk);
                    }
                    self.register_param_var_in_scope(self_sym, impl_ty);
                    params.push((self_sym, impl_ty));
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
            self.register_param_var_in_scope(p_sym, p_ty);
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
            let prev_ret_pos = self.in_return_type_pos;
            self.in_return_type_pos = true;
            let (rty, rbor) = self.parse_type_with_borrow();
            self.in_return_type_pos = prev_ret_pos;
            return_ty = rty;
            return_borrow = rbor;
        }
        let fn_where_clauses = self.parse_where_clauses();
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
        } else if let Some(bidx) = return_ty.impl_trait_idx() {
            if let Some(inferred_ty) = self.infer_rpit_concrete_ty(&items) {
                self.table.cold.update_entry(ColdEntryUpdate::ImplTraitResolved { bound_idx: bidx, resolved_ty: inferred_ty });
            }
        }
        self.current_fn_name = None;
        self.current_fn_params.clear();
        self.active_generic_params = saved_active_generics;
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&items);
        let fn_idx = self.table.functions.len();
        let fn_span = Span::new(start_pos, blk_span.end);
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
            span: fn_span,
        });
        if !fn_gen_params.is_empty() || !fn_where_clauses.is_empty() {
            self.table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
                fn_idx: fn_idx as u32,
                generic_params: fn_gen_params,
                where_clauses: fn_where_clauses,
                span: fn_span,
            }));
        }
        if is_unsafe {
            self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
        }
        if let Some(lang) = attrs.lang_item {
            self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, name));
        }
        if attrs.inline_hint != InlineHint::None {
            self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Inline(attrs.inline_hint));
        }
        if attrs.is_cold {
            self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Cold(true));
        }
        if attrs.is_intrinsic {
            self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Intrinsic(true));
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
