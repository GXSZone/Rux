//! Top-level Rust module driver, declaration parsers (`mod`, `use`, `struct`, `enum`,
//! `trait`, `impl`, `fn`), and generic `struct`/`enum`/`impl` collector.
//!
//! Boundary invariant: depends strictly one-way on `stmt`, `expr`, `parser`, `types`, `state`,
//! `generics`, and `lexer` (zero cyclic imports).

use crate::core::cold_meta::{InlineHint, LangItem};
use crate::core::layout::{FieldLayoutInput, ReprKind, ReprSpec, ReprTarget};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, FnAttrFlags, FunctionDef, ImportDecl, StmtView,
    StructFieldDef, TraitDef, TraitImplDef,
};
use crate::core::{BorrowKind, Span, TypeId, TypeKind};
use crate::syntax::generics::{
    snapshot_body_tokens, GenericFnTemplate, GenericImplTemplate, GenericTemplate,
};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::parser::layout::ParsedStructField;
use crate::syntax::state::{ParseError, ParsedAttrFlags, PodParser};

impl<'a> PodParser<'a> {
    /// Parses a complete `.rs` source module into a 16B-indexed `AstTable`.
    pub fn parse_module(source: &'a str) -> Result<AstTable, Vec<ParseError>> {
        let mut p = match crate::syntax::macro_exp::expand_source_tokens_scoped(source) {
            Ok(Some((tokens, lexemes))) => Self::new(
                source,
                tokens,
                Self::parse_mono_slice_items,
                Self::parse_stmt_block_hook,
                Self::parse_expr_dispatch_hook,
            )
            .with_token_lexemes(lexemes),
            Ok(None) => {
                let tokens = SwarLexer::tokenize(source);
                Self::new(
                    source,
                    tokens,
                    Self::parse_mono_slice_items,
                    Self::parse_stmt_block_hook,
                    Self::parse_expr_dispatch_hook,
                )
            }
            Err(err) => {
                return Err(vec![ParseError {
                    message: err.message().to_string(),
                    span: err.span(),
                }]);
            }
        };
        p.parse_item_sequence(false);
        if p.errors.is_empty() {
            Ok(p.table)
        } else {
            Err(p.errors)
        }
    }

    fn parse_item_sequence(&mut self, stop_on_rbrace: bool) {
        self.precollect_generic_fn_templates(stop_on_rbrace);
        let mut pending_attrs = ParsedAttrFlags::default();
        while !self.is_eof() {
            if stop_on_rbrace && self.peek().kind == TokenKind::RBrace {
                break;
            }
            if self.peek().kind == TokenKind::Semi {
                self.advance();
                continue;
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
            match self.peek().kind {
                TokenKind::KwMod => self.parse_mod_decl(attrs),
                TokenKind::KwUse => self.parse_use_decl(),
                TokenKind::KwConst => self.parse_const_decl(),
                TokenKind::KwTrait => self.parse_trait_decl(attrs.lang_item),
                TokenKind::KwStruct => self.parse_top_struct(attrs),
                TokenKind::KwUnion => self.parse_concrete_union(attrs.repr, attrs.lang_item),
                TokenKind::KwEnum => self.parse_top_enum(attrs),
                TokenKind::KwImpl => self.parse_top_impl(),
                TokenKind::KwFn | TokenKind::KwUnsafe => self.parse_function(attrs),
                TokenKind::Ident if self.peek_lex() == "extern" => self.parse_function(attrs),
                _ => {
                    let (tok, tok_idx) = self.advance_idx();
                    let found = self.lex_at(tok_idx).to_string();
                    self.errors.push(ParseError {
                        message: format!(
                            "Expected Rust item (`fn`, `struct`, `trait`, `impl`, `enum`, `const`, `mod`, `use`), found `{}`",
                            found
                        ),
                        span: tok.span,
                    });
                }
            }
        }
    }

    fn parse_mod_decl(&mut self, attrs: ParsedAttrFlags) {
        let kw = self.expect(TokenKind::KwMod, "`mod`");
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "module name");
        let raw_name = self.lex_at(name_idx).to_string();
        if self.peek().kind == TokenKind::LBrace {
            self.advance();
            let prev_cfg_test = self.in_cfg_test_mod;
            let prev_fns = self.mod_local_fns.clone();
            let prev_structs = self.mod_local_structs.clone();
            let prev_enums = self.mod_local_enums.clone();
            let prev_unions = self.mod_local_unions.clone();
            let prev_aliases = self.use_aliases.clone();
            let prev_consts = self.const_values.clone();
            let prev_consts64 = self.const_int64_values.clone();

            self.mod_stack.push(raw_name);
            let full_mod = self.mod_stack.join("::");
            self.inline_mods.insert(full_mod);
            self.in_cfg_test_mod = prev_cfg_test || attrs.is_cfg_test;

            self.parse_item_sequence(true);
            self.expect(TokenKind::RBrace, "`}`");

            self.mod_stack.pop();
            self.in_cfg_test_mod = prev_cfg_test;
            self.mod_local_fns = prev_fns;
            self.mod_local_structs = prev_structs;
            self.mod_local_enums = prev_enums;
            self.mod_local_unions = prev_unions;
            self.use_aliases = prev_aliases;
            self.const_values = prev_consts;
            self.const_int64_values = prev_consts64;
            return;
        }
        let module_name = self.table.symbols.intern(&raw_name);
        let semi = self.expect(TokenKind::Semi, "`;`");
        self.table.imports.push(ImportDecl {
            module_name,
            item_name: None,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    fn register_std_use(&mut self, joined: &str, alias: Option<&str>) {
        let joined = joined.strip_suffix("::self").unwrap_or(joined);
        let mapped: Option<&'static str> = match joined {
            "std::fs::write" => Some("fs_write"),
            "std::process::exit" => Some("process_exit"),
            "std::fs::read_to_string" => Some("__rux_fs_read_to_string"),
            "std::fs::read" => Some("__rux_fs_read"),
            "std::env::args" => Some("__rux_env_args"),
            _ => None,
        };
        if let Some(target) = mapped {
            let key = alias
                .map(|a| a.to_string())
                .unwrap_or_else(|| joined.rsplit("::").next().unwrap_or(joined).to_string());
            self.std_fn_aliases.insert(key, target);
        } else if let Some(al) = alias {
            self.use_aliases.insert(al.to_string(), joined.to_string());
        } else if joined.starts_with("core::sync::atomic::")
            || joined.starts_with("std::sync::atomic::")
            || joined.starts_with("core::intrinsics::")
            || joined.starts_with("std::intrinsics::")
            || joined.starts_with("core::mem::")
            || joined.starts_with("std::mem::")
            || joined.starts_with("core::ptr::")
            || joined.starts_with("std::ptr::")
            || joined.starts_with("core::hint::")
            || joined.starts_with("std::hint::")
            || matches!(
                joined,
                "core::sync::atomic"
                    | "std::sync::atomic"
                    | "core::intrinsics"
                    | "std::intrinsics"
                    | "core::mem"
                    | "std::mem"
                    | "core::ptr"
                    | "std::ptr"
                    | "core::hint"
                    | "std::hint"
                    | "core::arch::asm"
                    | "std::arch::asm"
                    | "core::arch"
                    | "std::arch"
            )
        {
            if let Some(short) = joined.rsplit("::").next() {
                self.use_aliases
                    .insert(short.to_string(), joined.to_string());
            }
        }
    }

    fn record_resolved_use(
        &mut self,
        resolved: &[String],
        is_glob: bool,
        alias: Option<String>,
        span: Span,
    ) {
        if resolved.is_empty() {
            return;
        }
        if matches!(resolved[0].as_str(), "std" | "core") {
            let joined = resolved.join("::");
            self.register_std_use(&joined, alias.as_deref());
            return;
        }

        let full_path = resolved.join("::");
        let local_name = alias
            .clone()
            .unwrap_or_else(|| resolved.last().cloned().unwrap_or_default());
        if !is_glob && !local_name.is_empty() {
            self.use_aliases
                .insert(local_name.clone(), full_path.clone());
            if let Some((sidx, _)) = self.lookup_struct_by_name(&full_path) {
                self.mod_local_structs.insert(local_name.clone(), sidx);
            }
            if let Some((eidx, _)) = self.lookup_enum_by_name(&full_path) {
                self.mod_local_enums.insert(local_name.clone(), eidx);
            }
            if let Some((uidx, _)) = self.lookup_union_by_name(&full_path) {
                self.mod_local_unions.insert(local_name.clone(), uidx);
            }
        }

        let is_inline = self.inline_mods.contains(&resolved[0])
            || (resolved.len() > 1 && self.inline_mods.contains(&resolved[..resolved.len() - 1].join("::")));
        if is_inline {
            return;
        }

        let mod_str = if is_glob || resolved.len() < 2 {
            full_path.clone()
        } else {
            resolved[..resolved.len() - 1].join("::")
        };
        let module_name = self.table.symbols.intern(&mod_str);
        let item_name = if is_glob || resolved.len() < 2 {
            None
        } else {
            Some(self.table.symbols.intern(resolved.last().unwrap()))
        };
        self.table.imports.push(ImportDecl {
            module_name,
            item_name,
            span,
        });
        if let Some(al) = alias {
            if !is_glob && resolved.len() >= 2 && al != *resolved.last().unwrap() {
                let alias_sym = self.table.symbols.intern(&al);
                self.table.imports.push(ImportDecl {
                    module_name,
                    item_name: Some(alias_sym),
                    span,
                });
            }
        }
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
                || matches!(self.peek_lex(), "crate" | "self" | "super")
            {
                let (_, seg_idx) = self.advance_idx();
                segments.push(self.lex_at(seg_idx).to_string());
            } else if tok.kind == TokenKind::LBrace {
                self.advance();
                let prefix_segs = self.resolve_module_path(&segments);
                while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        continue;
                    }
                    if self.peek().kind == TokenKind::Ident || self.peek().kind == TokenKind::KwMod {
                        let mut item_segs = prefix_segs.clone();
                        let (first_it, first_idx) = self.advance_idx();
                        let mut it_span = first_it.span;
                        item_segs.push(self.lex_at(first_idx).to_string());
                        while self.peek().kind == TokenKind::ColonColon {
                            self.advance();
                            if self.peek().kind == TokenKind::Star {
                                self.advance();
                                break;
                            }
                            let (next_seg, next_idx) =
                                self.expect_idx(TokenKind::Ident, "import path segment");
                            it_span = Span::new(it_span.start, next_seg.span.end);
                            item_segs.push(self.lex_at(next_idx).to_string());
                        }
                        let alias = if self.peek().kind == TokenKind::KwAs {
                            self.advance();
                            let (al_tok, al_idx) =
                                self.expect_idx(TokenKind::Ident, "import alias");
                            it_span = Span::new(it_span.start, al_tok.span.end);
                            Some(self.lex_at(al_idx).to_string())
                        } else {
                            None
                        };
                        self.record_resolved_use(&item_segs, false, alias, it_span);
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

        let alias = if self.peek().kind == TokenKind::KwAs {
            self.advance();
            let (_, al_idx) = self.expect_idx(TokenKind::Ident, "import alias");
            Some(self.lex_at(al_idx).to_string())
        } else {
            None
        };
        let semi = self.expect(TokenKind::Semi, "`;`");
        let resolved = self.resolve_module_path(&segments);
        self.record_resolved_use(
            &resolved,
            is_glob,
            alias,
            Span::new(kw.span.start, semi.span.end),
        );
    }

    fn parse_generic_param_names(&mut self) -> Vec<String> {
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

    fn precollect_generic_fn_templates(&mut self, stop_on_rbrace: bool) {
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

    fn skip_prescan_item(&mut self) {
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

    fn collect_param_type_tokens(&mut self) -> Vec<Vec<(bool, String)>> {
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

    fn capture_generic_fn_template(&mut self, attrs: ParsedAttrFlags) {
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

    fn capture_body_tokens(&mut self) -> Vec<(bool, String)> {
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

    fn parse_top_struct(&mut self, attrs: ParsedAttrFlags) {
        if self.peek_n(2).kind == TokenKind::Lt {
            let _kw = self.expect(TokenKind::KwStruct, "`struct`");
            let (_, name_idx) = self.expect_idx(TokenKind::Ident, "struct name");
            let name = self.lex_at(name_idx).to_string();
            if let Some(lang) = attrs.lang_item {
                let sym = self.table.symbols.intern(&self.qualify_in_mod(&name));
                self.table.cold.set_lang_item(lang, sym);
            }
            let type_params = self.parse_generic_param_names();
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
            let body_tokens = self.capture_body_tokens();
            self.generic_templates.insert(
                name.clone(),
                GenericTemplate {
                    name,
                    is_copy: attrs.derive_copy,
                    is_enum: false,
                    type_params,
                    body_tokens,
                    impl_blocks: Vec::new(),
                },
            );
            return;
        }
        self.parse_concrete_struct(attrs.derive_copy, attrs.repr, attrs.lang_item);
    }

    fn parse_top_enum(&mut self, attrs: ParsedAttrFlags) {
        if self.peek_n(2).kind == TokenKind::Lt {
            let _kw = self.expect(TokenKind::KwEnum, "`enum`");
            let (_, name_idx) = self.expect_idx(TokenKind::Ident, "enum name");
            let name = self.lex_at(name_idx).to_string();
            if let Some(lang) = attrs.lang_item {
                let sym = self.table.symbols.intern(&self.qualify_in_mod(&name));
                self.table.cold.set_lang_item(lang, sym);
            }
            let type_params = self.parse_generic_param_names();
            while !self.is_eof() && self.peek().kind != TokenKind::LBrace {
                self.advance();
            }
            let body_tokens = self.capture_body_tokens();
            self.generic_templates.insert(
                name.clone(),
                GenericTemplate {
                    name,
                    is_copy: true,
                    is_enum: true,
                    type_params,
                    body_tokens,
                    impl_blocks: Vec::new(),
                },
            );
            return;
        }
        self.parse_concrete_enum(attrs.repr, attrs.lang_item);
    }

    fn parse_top_impl(&mut self) {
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

    fn parse_stmt_block_hook(sub: &mut PodParser<'_>) -> (Vec<(crate::core::pod_ast::StmtView, Span)>, Span) {
        sub.parse_stmt_vec()
    }

    fn parse_expr_dispatch_hook(sub: &mut PodParser<'_>, min_prec: u8) -> crate::core::ExprId {
        sub.parse_expr(min_prec)
    }

    fn parse_mono_slice_items(sub: &mut PodParser<'_>) {
        let mut pending_attrs = ParsedAttrFlags::default();
        while !sub.is_eof() {
            if sub.peek().kind == TokenKind::Semi {
                sub.advance();
                continue;
            }
            if sub.peek().kind == TokenKind::Hash {
                let attr_span = sub.peek().span;
                let flags = sub.parse_attribute_flags();
                pending_attrs.merge_from(flags, &mut sub.errors, attr_span);
                continue;
            }
            let attrs = std::mem::take(&mut pending_attrs);
            if attrs.cfg_disabled {
                sub.skip_prescan_item();
                continue;
            }
            match sub.peek().kind {
                TokenKind::KwStruct => {
                    sub.parse_concrete_struct(attrs.derive_copy, attrs.repr, attrs.lang_item)
                }
                TokenKind::KwUnion => sub.parse_concrete_union(attrs.repr, attrs.lang_item),
                TokenKind::KwEnum => sub.parse_concrete_enum(attrs.repr, attrs.lang_item),
                TokenKind::KwImpl => sub.parse_concrete_impl_block(),
                TokenKind::KwFn | TokenKind::KwUnsafe => sub.parse_function(attrs),
                _ => {
                    sub.advance();
                }
            }
        }
    }

    fn parse_concrete_struct(
        &mut self,
        is_copy: bool,
        repr_opt: Option<ReprSpec>,
        lang_item: Option<LangItem>,
    ) {
        let kw = self.expect(TokenKind::KwStruct, "`struct`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "struct name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        if let Some(lang) = lang_item {
            self.table.cold.set_lang_item(lang, name);
        }
        let sidx = self.table.structs.len();
        if !self.mod_stack.is_empty() {
            self.mod_local_structs.insert(raw_name, sidx);
        }
        let repr = repr_opt.unwrap_or_else(|| ReprSpec::of(ReprKind::Rust));
        if let Err(msg) = repr.validate_for(ReprTarget::Struct) {
            self.errors.push(ParseError {
                message: msg,
                span: kw.span,
            });
        }
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut parsed_fields = Vec::new();
        let mut field_borrows = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_flags();
                continue;
            }
            self.skip_visibility();
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "field name");
            let f_sym = self.intern_at(f_idx);
            self.expect(TokenKind::Colon, "`:`");
            let (raw_ty, mut f_borrow) = self.parse_type_with_borrow();
            let mut f_ty = raw_ty;
            if f_borrow.is_none() {
                f_borrow = f_ty.borrow_kind();
            }
            if f_borrow.is_some() && f_ty.is_explicit_ref() {
                f_ty = f_ty.strip_one_ref();
            }
            parsed_fields.push(ParsedStructField {
                tok: f_tok,
                name: f_sym,
                ty: f_ty,
                borrow: f_borrow,
                raw_ty,
            });
            field_borrows.push(f_borrow);
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.finalize_struct_def(
            sidx,
            name,
            name_tok.span,
            Span::new(kw.span.start, rb.span.end),
            is_copy,
            repr,
            &parsed_fields,
            field_borrows,
        );
    }

    fn parse_concrete_union(&mut self, repr_opt: Option<ReprSpec>, lang_item: Option<LangItem>) {
        let kw = self.expect(TokenKind::KwUnion, "`union`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "union name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        if let Some(lang) = lang_item {
            self.table.cold.set_lang_item(lang, name);
        }
        let repr = repr_opt.unwrap_or_else(|| ReprSpec::of(ReprKind::Rust));
        if let Err(msg) = repr.validate_for(ReprTarget::Union) {
            self.errors.push(ParseError {
                message: msg,
                span: kw.span,
            });
        }
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut fields = Vec::new();
        let mut inputs = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_flags();
                continue;
            }
            self.skip_visibility();
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "union field name");
            let f_sym = self.intern_at(f_idx);
            self.expect(TokenKind::Colon, "`:`");
            let f_ty = self.parse_elem_type_preserving_borrow();
            let (sz, al) = self.resolve_field_size_align(f_ty, None);
            inputs.push(FieldLayoutInput::new(f_ty, sz, al));
            fields.push(StructFieldDef {
                name: f_sym,
                ty: f_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: f_tok.span,
            });
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        self.finalize_union_def(
            raw_name,
            name,
            name_tok.span,
            Span::new(kw.span.start, rb.span.end),
            repr,
            fields,
            &inputs,
        );
    }

    fn parse_trait_decl(&mut self, lang_item: Option<LangItem>) {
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

    fn parse_concrete_impl_block(&mut self) {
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

    fn parse_concrete_enum(&mut self, repr_opt: Option<ReprSpec>, lang_item: Option<LangItem>) {
        let kw = self.expect(TokenKind::KwEnum, "`enum`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "enum name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        if let Some(lang) = lang_item {
            self.table.cold.set_lang_item(lang, name);
        }
        let eidx = self.table.enums.len();
        if !self.mod_stack.is_empty() {
            self.mod_local_enums.insert(raw_name, eidx);
        }
        let repr = repr_opt.unwrap_or_else(|| ReprSpec::of(ReprKind::Rust));
        if let Err(msg) = repr.validate_for(ReprTarget::Enum) {
            self.errors.push(ParseError {
                message: msg,
                span: kw.span,
            });
        }
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut variants = Vec::new();
        let mut max_payload_slots = 0u32;
        let mut discr = 0i32;
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let (v_tok, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
            let v_sym = self.intern_at(v_idx);
            let mut payload_types = Vec::new();
            let mut v_end = v_tok.span.end;
            if self.peek().kind == TokenKind::LParen {
                self.advance();
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    payload_types.push(self.parse_elem_type_preserving_borrow());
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
        let mut total_slots = 1 + max_payload_slots;
        if repr != ReprSpec::of(ReprKind::Rust) {
            self.table.cold.set_enum_repr(eidx, repr);
            total_slots = self.compute_enum_total_slots(repr, &variants, total_slots);
        }
        self.table.enums.push(EnumDef {
            name,
            name_span: name_tok.span,
            variants,
            max_payload_slots,
            total_slots,
            span: Span::new(kw.span.start, rb.span.end),
        });
    }

    fn parse_function(&mut self, attrs: ParsedAttrFlags) {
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
