//! Trait, impl block, and generic template item parsers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `stmt`, `parser`, `ty`, `state`, and `lexer`.

use crate::core::cold_meta::{FnColdAttr, CrateAttrOp, TraitExtEntry, ColdEntryUpdate};
use crate::core::cold_meta::{
    FnTraitBoundsMeta, GenericParamKind, InlineHint, LangItem, TraitDefExt, TraitImplExt,
};
use crate::core::pod_ast::{FnAttrFlags, FunctionDef, StmtView, TraitDef, TraitImplDef};
use crate::core::{BorrowKind, Span, TypeId};
use crate::syntax::generics::snapshot_body_tokens;
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{
    GenericImplTemplate, ImplTargetContext, ParsedAttrFlags, PodParser, TraitImplDefaultCandidate,
    TraitTemplateEntry,
};
use std::collections::{HashMap, HashSet};

impl<'a> PodParser<'a> {
    /// Returns `true` when the `fn` signature at `fn_off` requires a generic template
    /// (explicit type parameters or `impl IntoIterator` parameters).
    fn fn_sig_needs_generic_template(&mut self, fn_off: usize) -> bool {
        if self.peek_n(fn_off).kind != TokenKind::KwFn
            || self.peek_n(fn_off + 1).kind != TokenKind::Ident
        {
            return false;
        }
        let saved = self.cursor;
        for _ in 0..=(fn_off + 1) {
            self.advance();
        }
        let mut needs = !self.parse_generic_param_names().is_empty();
        if !needs && self.peek().kind == TokenKind::LParen {
            self.advance();
            let (mut paren, mut angle, mut brack) = (1usize, 0usize, 0usize);
            while !self.is_eof() && paren > 0 {
                if paren == 1 && angle == 0 && brack == 0 && self.peek().kind == TokenKind::KwImpl {
                    let mut off = 1usize;
                    while self.peek_n(off).kind == TokenKind::Ident
                        && self.peek_n(off + 1).kind == TokenKind::ColonColon
                    {
                        off += 2;
                    }
                    if self.peek_n(off).kind == TokenKind::Ident
                        && matches!(self.peek_n_lex(off), "IntoIterator" | "Into")
                    {
                        needs = true;
                        break;
                    }
                }
                match self.advance().kind {
                    TokenKind::LParen => paren += 1,
                    TokenKind::RParen => paren = paren.saturating_sub(1),
                    TokenKind::Lt => angle += 1,
                    TokenKind::Gt => angle = angle.saturating_sub(1),
                    TokenKind::Shr => angle = angle.saturating_sub(2),
                    TokenKind::LBracket => brack += 1,
                    TokenKind::RBracket => brack = brack.saturating_sub(1),
                    _ => {}
                }
            }
        }
        self.cursor = saved;
        needs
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
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "async" {
                fn_off += 1;
            }
            if self.peek_n(fn_off).kind == TokenKind::KwConst {
                fn_off += 1;
            }
            if self.peek_n(fn_off).kind == TokenKind::KwUnsafe {
                fn_off += 1;
            }
            if self.peek_n(fn_off).kind == TokenKind::Ident && self.peek_n_lex(fn_off) == "extern" {
                fn_off += 1;
                if self.peek_n(fn_off).kind == TokenKind::StrLit {
                    fn_off += 1;
                }
            }
            if self.fn_sig_needs_generic_template(fn_off) {
                self.capture_generic_fn_template(attrs);
                continue;
            }
            self.skip_prescan_item();
        }
        self.cursor = saved;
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
                let resolved_target = if self.generic_templates.contains_key(&target_name) {
                    Some(target_name)
                } else {
                    let qual = self.qualify_in_mod(&target_name);
                    if self.generic_templates.contains_key(&qual) {
                        Some(qual)
                    } else {
                        None
                    }
                };
                if !impl_type_params.is_empty() {
                    if let Some(tmpl_key) = resolved_target {
                        while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                            self.advance();
                        }
                        let body_tokens = self.capture_body_tokens();
                        let is_trait_impl = trait_prefix.is_some();
                        if let Some(tmpl) = self.generic_templates.get_mut(&tmpl_key) {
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
            } else if matches!(self.peek().kind, TokenKind::KwFn | TokenKind::KwUnsafe)
                || self.is_const_fn_start()
            {
                if self.peek().kind == TokenKind::KwConst {
                    self.advance();
                }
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
            trait_name_str = Some(matched_name.clone());
            if matched_name == "Future" || matched_name.ends_with("::Future") {
                self.ensure_future_trait();
            }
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
            trait_args: trait_args.clone(),
            assoc_type_srcs: HashMap::new(),
            assoc_type_params: HashMap::new(),
        });
        if target.is_concrete {
            self.precollect_fn_sigs_in_scope(true);
        }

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
            } else if self.peek().kind == TokenKind::Ident
                && self.peek_lex() == "async"
                && (self.peek_n(1).kind == TokenKind::KwFn
                    || (self.peek_n(1).kind == TokenKind::KwUnsafe
                        && self.peek_n(2).kind == TokenKind::KwFn))
            {
                let m_off = if self.peek_n(1).kind == TokenKind::KwUnsafe { 3 } else { 2 };
                let m_tok = self.peek_n(m_off);
                if Self::is_ident_like(m_tok.kind) {
                    let m_str = self.lex_at(self.cursor + m_off).to_string();
                    implemented_methods.push(self.table.symbols.intern(&m_str));
                    overridden_methods.insert(m_str);
                }
                let fn_attrs = std::mem::take(&mut pending_attrs);
                if target.is_concrete {
                    self.parse_async_function(fn_attrs);
                } else {
                    self.skip_prescan_item();
                }
            } else if matches!(self.peek().kind, TokenKind::KwFn | TokenKind::KwUnsafe)
                || (self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern")
            {
                let mut m_off = 0usize;
                if self.peek_n(m_off).kind == TokenKind::KwUnsafe {
                    m_off += 1;
                }
                if self.peek_n(m_off).kind == TokenKind::Ident && self.peek_n_lex(m_off) == "extern" {
                    m_off += 1;
                    if self.peek_n(m_off).kind == TokenKind::StrLit {
                        m_off += 1;
                    }
                }
                m_off += 1; // `fn`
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
                if self.is_const_fn_start() {
                    let mut m_off = 1usize;
                    if self.peek_n(m_off).kind == TokenKind::KwUnsafe {
                        m_off += 1;
                    }
                    if self.peek_n(m_off).kind == TokenKind::Ident
                        && self.peek_n_lex(m_off) == "extern"
                    {
                        m_off += 1;
                        if self.peek_n(m_off).kind == TokenKind::StrLit {
                            m_off += 1;
                        }
                    }
                    m_off += 1; // `fn`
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
                } else {
                    pending_attrs = ParsedAttrFlags::default();
                    self.parse_const_decl();
                }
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

    pub(super) fn parse_function(&mut self, attrs: ParsedAttrFlags) {
        self.clear_fn_local_scopes();
        let saved_active_generics = self.active_generic_params.clone();
        self.active_generic_params.clear();
        let mut is_const = false;
        let mut is_unsafe = false;
        let mut fn_start_span = self.peek().span;
        if self.peek().kind == TokenKind::KwConst {
            is_const = true;
            self.advance();
        }
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        let mut fn_abi = crate::core::ext_meta::ExternAbi::Rust;
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
            if !is_const && !is_unsafe {
                fn_start_span = self.peek().span;
            }
            fn_abi = self
                .parse_optional_extern_abi_hook
                .map_or(crate::core::ext_meta::ExternAbi::Rust, |f| f(self));
        }
        if self.fn_sig_needs_generic_template(0) {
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
                self.capture_generic_fn_template(attrs.clone());
                if let Some(tmpl) = self.generic_fn_templates.get_mut(&tmpl_key) {
                    tmpl.is_unsafe |= is_unsafe;
                }
                self.cursor = saved;
            }
        }
        let fn_tok = self.expect(TokenKind::KwFn, "`fn`");
        let start_pos = if is_const || is_unsafe { fn_start_span.start } else { fn_tok.span.start };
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
        let mut is_generic = fn_gen_params
            .iter()
            .any(|p| p.kind == GenericParamKind::Type);
        self.expect(TokenKind::LParen, "`(`");
        let mut params = Vec::new();
        let mut param_borrows: Vec<Option<BorrowKind>> = Vec::new();
        let mut param_muts: Vec<bool> = Vec::new();
        let mut receiver_struct = None;
        let mut receiver_borrow = None;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.try_parse_impl_self_param(&mut params, &mut param_borrows, &mut param_muts) {
                receiver_struct = self.current_impl.as_ref().and_then(|c| c.struct_idx);
                receiver_borrow = param_borrows.last().copied().flatten();
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            let mut is_mut_binding = false;
            if self.peek().kind == TokenKind::KwMut {
                is_mut_binding = true;
                self.advance();
            }
            let (_, p_idx) = self.expect_idx(TokenKind::Ident, "parameter");
            let p_sym = self.intern_at(p_idx);
            if params.is_empty() && self.table.symbols.resolve(p_sym) == "self" {
                receiver_struct = self.current_impl.as_ref().and_then(|c| c.struct_idx);
            }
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
        if let Some(f) = self.record_fn_export_meta_hook {
            f(self, fn_idx, fn_abi, &attrs);
        }
        if attrs.proc_macro_kind.is_some() {
            self.register_proc_macro_fn(&attrs, name, fn_idx, fn_span);
        }
    }
}
