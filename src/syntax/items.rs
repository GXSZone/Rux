//! Top-level Rust module driver and concrete declaration parsers (`mod`, `use`,
//! `struct`, `union`, `enum`, `fn`) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `stmt`, `expr`, `parser`, `ty`,
//! `state`, `items_trait`, and `lexer` (zero cyclic imports).

use crate::core::cold_meta::{ColdReprTarget, CrateAttrOp, LangItem, LintAttrEntry, ModPathMeta, TestAttrMeta};
use crate::core::layout::{FieldLayoutInput, ReprKind, ReprSpec, ReprTarget};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, FnAttrFlags, ImportDecl, StructFieldDef,
};
use crate::core::Span;
use crate::syntax::state::GenericTemplate;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::state::{ParseError, ParsedAttrFlags, PodParser};

fn is_builtin_std_generic_template(name: &str) -> bool {
    crate::core::rmeta::is_implicit_std_item_name(name)
        || matches!(
            name,
            "Box"
                | "Vec"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
                | "VecDeque"
                | "Rc"
                | "Arc"
                | "Mutex"
                | "RwLock"
                | "OnceLock"
                | "Sender"
                | "Receiver"
                | "JoinHandle"
                | "BufReader"
                | "BufWriter"
                | "Option"
                | "Result"
                | "Poll"
                | "Pin"
                | "ChannelPair"
                | "ChannelShared"
                | "MutexGuard"
                | "RwLockReadGuard"
                | "RwLockWriteGuard"
                | "RcBox"
                | "ArcInner"
                | "LocalKey"
        )
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_module_with_extern_setup(
        source: &'a str,
        cfg_env: Option<&crate::core::ext_meta::CfgEnv>,
        install_extern: fn(&mut PodParser<'_>),
    ) -> Result<AstTable, Vec<ParseError>> {
        let expanded = match crate::syntax::macro_exp::expand_source_tokens_scoped(source) {
            Ok(res) => res,
            Err(err) => {
                return Err(vec![ParseError {
                    message: err.message().to_string(),
                    span: err.span(),
                }]);
            }
        };
        Self::parse_module_from_expanded_with_extern_setup(source, expanded, cfg_env, install_extern)
    }

    pub(in crate::syntax) fn parse_module_from_expanded_with_extern_setup(
        source: &'a str,
        expanded: Option<(Vec<Token>, Vec<String>)>,
        cfg_env: Option<&crate::core::ext_meta::CfgEnv>,
        install_extern: fn(&mut PodParser<'_>),
    ) -> Result<AstTable, Vec<ParseError>> {
        Self::parse_module_with_pre_and_hook(source, expanded, cfg_env, install_extern, None, |_| {})
    }

    pub(in crate::syntax) fn parse_module_with_pre_and_hook<F>(
        source: &'a str,
        expanded: Option<(Vec<Token>, Vec<String>)>,
        cfg_env: Option<&crate::core::ext_meta::CfgEnv>,
        install_extern: fn(&mut PodParser<'_>),
        pre_source: Option<&str>,
        after_pre: F,
    ) -> Result<AstTable, Vec<ParseError>>
    where
        F: FnOnce(&mut AstTable),
    {
        let mut p = match expanded {
            Some((tokens, lexemes)) => Self::new(
                source,
                tokens,
                Self::parse_mono_slice_items,
                Self::parse_stmt_block_hook,
                Self::parse_expr_dispatch_hook,
                Self::parse_type_dispatch_hook,
            )
            .with_token_lexemes(lexemes)
            .with_coerce_hook(Self::coerce_expr_dispatch_hook),
            None => {
                let tokens = SwarLexer::tokenize(source);
                Self::new(
                    source,
                    tokens,
                    Self::parse_mono_slice_items,
                    Self::parse_stmt_block_hook,
                    Self::parse_expr_dispatch_hook,
                    Self::parse_type_dispatch_hook,
                )
                .with_coerce_hook(Self::coerce_expr_dispatch_hook)
            }
        };
        install_extern(&mut p);
        p.parse_stmt_vec_tail_hook = Some(|sub| sub.parse_stmt_vec_tail());
        p.d5_method_hook = Some(|sub, e, m, targs, args, sp| sub.try_lower_d5_method_call(e, m, targs, args, sp));
        p.parse_type_with_borrow_hook = Some(|sub| sub.parse_type_with_borrow());
        p.ensure_mono_hook = Some(|sub, name, targs| sub.ensure_monomorphized(name, targs));
        p.eval_const64_hook = Some(|sub, expr| {
            crate::syntax::macro_exp::legacy_builtin::eval_const_expr64(&sub.table, &sub.const_values, &sub.const_int64_values, expr)
        });
        if let Some(env) = cfg_env {
            p = p.with_cfg_env(env.clone());
        }
        p.apply_lazy_std_injection(Self::parse_std_shard_items);
        if let Some(pre) = pre_source.filter(|s| !s.is_empty()) {
            let mut sub = p.spawn_sub_parser(pre);
            sub.parse_item_sequence(false);
            p.inline_mods.extend(sub.inline_mods.drain());
            p.const_values.extend(sub.const_values.drain());
            p.const_int64_values.extend(sub.const_int64_values.drain());
            p.const_str_values.extend(sub.const_str_values.drain());
            p.absorb_sub_parser(sub);
        }
        after_pre(&mut p.table);
        p.parse_item_sequence(false);
        p.refresh_composite_slot_layouts();
        if p.errors.is_empty() {
            let mut exported: Vec<_> = p
                .generic_templates
                .iter()
                .filter(|(name, _)| !is_builtin_std_generic_template(name))
                .collect();
            exported.sort_by(|a, b| a.0.cmp(b.0));
            *p.table.cold.pools_mut().generic_templates = exported
                .into_iter()
                .map(|(_, gt)| crate::core::cold_meta::ExportedGenericTemplate {
                    name: gt.name.clone(),
                    is_copy: gt.is_copy,
                    is_enum: gt.is_enum,
                    type_params: gt.type_params.clone(),
                    body_tokens: gt.body_tokens.clone(),
                    impl_blocks: gt
                        .impl_blocks
                        .iter()
                        .map(|imp| crate::core::cold_meta::ExportedGenericImpl {
                            trait_prefix: imp.trait_prefix.clone(),
                            impl_type_params: imp.impl_type_params.clone(),
                            body_tokens: imp.body_tokens.clone(),
                        })
                        .collect(),
                })
                .collect();
            Ok(p.table)
        } else {
            Err(p.errors)
        }
    }

    fn parse_std_shard_items(sub: &mut PodParser<'_>) {
        sub.parse_item_sequence(false);
    }

    fn record_pending_fn_attrs(
        &mut self,
        fn_before: usize,
        mut test_meta: TestAttrMeta,
        lint_attrs: Vec<LintAttrEntry>,
    ) {
        if self.table.functions.len() <= fn_before {
            return;
        }
        let fn_idx = self.table.functions.len() - 1;
        let cur = self.table.fn_attrs(fn_idx);
        if cur.is_test {
            test_meta.is_test = true;
        }
        if test_meta.is_test && !cur.is_test {
            self.table.set_fn_attrs(
                fn_idx,
                FnAttrFlags {
                    is_test: true,
                    is_cfg_test: cur.is_cfg_test,
                },
            );
        }
        if test_meta.is_active() {
            self.table.cold.set_fn_test_attr(fn_idx, test_meta);
        }
        if !lint_attrs.is_empty() {
            self.table.cold.apply_crate_attr(CrateAttrOp::FnLint(fn_idx, lint_attrs));
        }
    }

    fn parse_item_sequence(&mut self, stop_on_rbrace: bool) {
        self.precollect_generic_fn_templates(stop_on_rbrace);
        self.precollect_fn_sigs_in_scope(stop_on_rbrace);
        let mut pending_attrs = ParsedAttrFlags::default();
        let mut pending_test_meta = TestAttrMeta::default();
        let mut pending_lint_attrs: Vec<LintAttrEntry> = Vec::new();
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
                let start_cursor = self.cursor;
                let flags = self.parse_attribute_flags();
                let end_cursor = self.cursor;
                self.collect_test_attr_meta_from_range(
                    start_cursor,
                    end_cursor,
                    flags.is_test,
                    &mut pending_test_meta,
                );
                self.collect_lint_attrs_from_range(
                    start_cursor,
                    end_cursor,
                    &mut pending_lint_attrs,
                );
                pending_attrs.merge_from(flags, &mut self.errors, attr_span);
                continue;
            }
            let is_pub_item = self.peek().kind == TokenKind::KwPub;
            self.skip_visibility();
            if self.is_eof() || (stop_on_rbrace && self.peek().kind == TokenKind::RBrace) {
                break;
            }

            let attrs = std::mem::take(&mut pending_attrs);
            let test_meta = std::mem::take(&mut pending_test_meta);
            let lint_attrs = std::mem::take(&mut pending_lint_attrs);
            if attrs.cfg_disabled {
                self.skip_prescan_item();
                continue;
            }
            match self.peek().kind {
                TokenKind::KwMod => self.parse_mod_decl(attrs),
                TokenKind::KwUse => self.parse_use_decl(is_pub_item),
                TokenKind::KwConst => {
                    if self.is_const_fn_start() {
                        let fn_before = self.table.functions.len();
                        self.parse_function(attrs);
                        self.record_pending_fn_attrs(fn_before, test_meta, lint_attrs);
                    } else {
                        self.parse_const_decl();
                    }
                }
                TokenKind::Ident if self.peek_lex() == "static" => self.parse_static_decl(),
                TokenKind::Ident if self.peek_lex() == "type" => {
                    self.advance();
                    if Self::is_ident_like(self.peek().kind) {
                        let (_, tidx) = self.advance_idx();
                        let tname = self.lex_at(tidx).to_string();
                        self.skip_angle_args();
                        if self.peek().kind == TokenKind::Eq {
                            self.advance();
                            let rhs_ty = self.parse_type();
                            self.type_aliases.insert(self.qualify_in_mod(&tname), rhs_ty);
                            self.type_aliases.insert(tname, rhs_ty);
                        }
                    }
                    while !self.is_eof() && self.peek().kind != TokenKind::Semi {
                        self.advance();
                    }
                    if self.peek().kind == TokenKind::Semi {
                        self.advance();
                    }
                }
                TokenKind::KwTrait => self.parse_trait_decl(attrs.lang_item),
                TokenKind::Ident
                    if self.peek_lex() == "auto" && self.peek_n(1).kind == TokenKind::KwTrait =>
                {
                    self.parse_trait_decl(attrs.lang_item);
                }
                TokenKind::KwStruct => self.parse_top_struct(attrs),
                TokenKind::KwUnion => self.parse_concrete_union(attrs.repr, attrs.lang_item),
                TokenKind::KwEnum => self.parse_top_enum(attrs),
                TokenKind::KwImpl => self.parse_top_impl(),
                TokenKind::KwUnsafe if self.peek_n(1).kind == TokenKind::KwTrait => {
                    self.parse_trait_decl(attrs.lang_item);
                }
                TokenKind::KwUnsafe if self.peek_n(1).kind == TokenKind::KwImpl => {
                    self.parse_top_impl();
                }
                TokenKind::Ident
                    if self.peek_lex() == "thread_local"
                        && self.peek_n(1).kind == TokenKind::Bang =>
                {
                    self.parse_thread_local_macro(Self::parse_std_shard_items);
                }
                TokenKind::Ident
                    if self.peek_lex() == "async"
                        && (self.peek_n(1).kind == TokenKind::KwFn
                            || (self.peek_n(1).kind == TokenKind::KwUnsafe
                                && self.peek_n(2).kind == TokenKind::KwFn)) =>
                {
                    let fn_before = self.table.functions.len();
                    self.parse_async_function(attrs);
                    self.record_pending_fn_attrs(fn_before, test_meta, lint_attrs);
                }
                TokenKind::KwFn | TokenKind::KwUnsafe => {
                    if self.is_extern_block_start_hook.is_some_and(|f| f(self)) {
                        if let Some(f) = self.parse_extern_block_hook {
                            f(self, attrs);
                        }
                    } else {
                        let fn_before = self.table.functions.len();
                        self.parse_function(attrs);
                        self.record_pending_fn_attrs(fn_before, test_meta, lint_attrs);
                    }
                }
                TokenKind::Ident if self.peek_lex() == "extern" => {
                    if self.peek_n(1).kind == TokenKind::Ident && self.peek_n_lex(1) == "crate" {
                        self.parse_extern_crate_decl();
                    } else if self.is_extern_block_start_hook.is_some_and(|f| f(self)) {
                        if let Some(f) = self.parse_extern_block_hook {
                            f(self, attrs);
                        }
                    } else {
                        let fn_before = self.table.functions.len();
                        self.parse_function(attrs);
                        self.record_pending_fn_attrs(fn_before, test_meta, lint_attrs);
                    }
                }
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

    fn parse_extern_crate_decl(&mut self) {
        self.advance(); // `extern`
        self.advance(); // `crate`
        let _ = self.expect_idx(TokenKind::Ident, "crate name");
        if self.peek().kind == TokenKind::KwAs {
            self.advance();
            let _ = self.expect_idx(TokenKind::Ident, "crate alias");
        }
        let _ = self.expect(TokenKind::Semi, "`;`");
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
            let prev_consts_str = self.const_str_values.clone();
            let prev_const_exprs = self.const_exprs.clone();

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
            let mod_pfx = format!("{}::", self.mod_stack.join("::"));
            let _ = mod_pfx;
            let mut merged_consts = prev_consts;
            for (k, v) in &self.const_values {
                if self.table.symbols.resolve(*k).contains("::") {
                    merged_consts.insert(*k, *v);
                }
            }
            self.const_values = merged_consts;
            let mut merged_consts64 = prev_consts64;
            for (k, v) in &self.const_int64_values {
                if self.table.symbols.resolve(*k).contains("::") {
                    merged_consts64.insert(*k, *v);
                }
            }
            self.const_int64_values = merged_consts64;
            let mut merged_consts_str = prev_consts_str;
            for (k, v) in &self.const_str_values {
                if self.table.symbols.resolve(*k).contains("::") {
                    merged_consts_str.insert(*k, v.clone());
                }
            }
            self.const_str_values = merged_consts_str;
            let mut merged_const_exprs = prev_const_exprs;
            for (k, v) in &self.const_exprs {
                if self.table.symbols.resolve(*k).contains("::") {
                    merged_const_exprs.insert(*k, *v);
                }
            }
            self.const_exprs = merged_const_exprs;
            return;
        }
        let module_name = self.table.symbols.intern(&raw_name);
        let semi = self.expect(TokenKind::Semi, "`;`");
        let mod_span = Span::new(kw.span.start, semi.span.end);
        if let Some(file_path) = attrs.mod_path {
            self.table.cold.register_mod_path(ModPathMeta {
                mod_name: module_name,
                file_path,
                span: mod_span,
            });
        }
        self.table.imports.push(ImportDecl {
            module_name,
            item_name: None,
            span: mod_span,
        });
    }

    fn register_std_use(&mut self, joined: &str, alias: Option<&str>, is_glob: bool) {
        crate::syntax::std_inject::register_std_use_aliases(
            joined,
            alias,
            is_glob,
            &mut self.std_fn_aliases,
            &mut self.use_aliases,
        );
    }

    fn record_resolved_use(
        &mut self,
        resolved: &[String],
        is_glob: bool,
        is_pub: bool,
        alias: Option<String>,
        span: Span,
    ) {
        if resolved.is_empty() {
            return;
        }
        let is_std_core_sub = resolved[0] == "core"
            && (!self.inline_mods.contains("core")
                || resolved.get(1).is_some_and(|s| {
                    matches!(
                        s.as_str(),
                        "fmt" | "ptr" | "mem" | "slice" | "str" | "cmp" | "ops" | "option" | "result" | "marker" | "cell" | "sync"
                    )
                }));
        if resolved[0] == "std" || resolved[0] == "proc_macro" || is_std_core_sub {
            let joined = resolved.join("::");
            self.register_std_use(&joined, alias.as_deref(), is_glob);
            return;
        }

        let raw_full = resolved.join("::");
        let full_path = self.resolve_reexport_path(&raw_full);
        let local_name = alias
            .clone()
            .unwrap_or_else(|| resolved.last().cloned().unwrap_or_default());
        if !is_glob && !local_name.is_empty() {
            if is_pub {
                let exported = self.qualify_in_mod(&local_name);
                if exported != full_path {
                    self.pub_reexports.insert(exported, full_path.clone());
                }
            }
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
        let decl = ImportDecl { module_name, item_name, span };
        if is_inline {
            self.table.cold.apply_crate_attr(CrateAttrOp::InlineImport(decl));
        } else {
            self.table.imports.push(decl);
        }
        if let Some(al) = alias {
            if !is_glob && resolved.len() >= 2 && al != *resolved.last().unwrap() {
                let alias_sym = self.table.symbols.intern(&al);
                let alias_decl = ImportDecl { module_name, item_name: Some(alias_sym), span };
                if is_inline {
                    self.table.cold.apply_crate_attr(CrateAttrOp::InlineImport(alias_decl));
                } else {
                    self.table.imports.push(alias_decl);
                }
            }
        }
    }

    fn parse_use_decl(&mut self, is_pub: bool) {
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
                        self.record_resolved_use(&item_segs, false, is_pub, alias, it_span);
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
            is_pub,
            alias,
            Span::new(kw.span.start, semi.span.end),
        );
    }

    fn parse_top_struct(&mut self, attrs: ParsedAttrFlags) {
        if self.peek_n(2).kind == TokenKind::Lt {
            let saved = self.cursor;
            let _kw = self.expect(TokenKind::KwStruct, "`struct`");
            let (_, name_idx) = self.expect_idx(TokenKind::Ident, "struct name");
            let name = self.lex_at(name_idx).to_string();
            let type_params = self.parse_generic_param_names();
            if type_params.is_empty() {
                self.cursor = saved;
                self.parse_concrete_struct(attrs.derive_copy, attrs.repr, attrs.lang_item);
                return;
            }
            if let Some(lang) = attrs.lang_item {
                let sym = self.table.symbols.intern(&self.qualify_in_mod(&name));
                self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, sym));
            }
            while !self.is_eof()
                && !matches!(
                    self.peek().kind,
                    TokenKind::LBrace | TokenKind::LParen | TokenKind::Semi
                )
            {
                self.advance();
            }
            let body_tokens = if self.peek().kind == TokenKind::LBrace {
                self.capture_body_tokens()
            } else {
                let start = self.cursor;
                while !self.is_eof() && self.peek().kind != TokenKind::Semi {
                    self.advance();
                }
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                }
                let end = self.cursor.saturating_sub(1);
                crate::syntax::generics::snapshot_body_tokens(
                    self.source,
                    &self.tokens,
                    self.token_lexemes.as_deref(),
                    start,
                    end,
                )
            };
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
            let saved = self.cursor;
            let _kw = self.expect(TokenKind::KwEnum, "`enum`");
            let (_, name_idx) = self.expect_idx(TokenKind::Ident, "enum name");
            let name = self.lex_at(name_idx).to_string();
            let type_params = self.parse_generic_param_names();
            if type_params.is_empty() {
                self.cursor = saved;
                self.parse_concrete_enum(attrs.repr, attrs.lang_item);
                return;
            }
            if let Some(lang) = attrs.lang_item {
                let sym = self.table.symbols.intern(&self.qualify_in_mod(&name));
                self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, sym));
            }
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

    fn parse_stmt_block_hook(sub: &mut PodParser<'_>) -> (Vec<(crate::core::pod_ast::StmtView, Span)>, Span) {
        sub.parse_stmt_vec()
    }

    fn parse_expr_dispatch_hook(sub: &mut PodParser<'_>, min_prec: u8) -> crate::core::ExprId {
        sub.parse_expr(min_prec)
    }

    fn parse_type_dispatch_hook(sub: &mut PodParser<'_>) -> crate::core::TypeId {
        sub.parse_elem_type_preserving_borrow()
    }

    fn coerce_expr_dispatch_hook(
        sub: &mut PodParser<'_>,
        expr: crate::core::ExprId,
        expected_ty: crate::core::TypeId,
        sp: Span,
    ) -> crate::core::ExprId {
        sub.coerce_expr_for_expected_ty(expr, expected_ty, sp)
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
                TokenKind::KwUnsafe if sub.peek_n(1).kind == TokenKind::KwImpl => {
                    sub.parse_concrete_impl_block()
                }
                TokenKind::Ident
                    if sub.peek_lex() == "async"
                        && (sub.peek_n(1).kind == TokenKind::KwFn
                            || (sub.peek_n(1).kind == TokenKind::KwUnsafe
                                && sub.peek_n(2).kind == TokenKind::KwFn)) =>
                {
                    sub.parse_async_function(attrs)
                }
                TokenKind::KwConst if sub.is_const_fn_start() => sub.parse_function(attrs),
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
            self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, name));
        }
        let sidx = if let Some(pos) = self
            .table
            .structs
            .iter()
            .position(|s| s.name == name && s.fields.is_empty() && s.total_slots == 0)
        {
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
                is_copy,
                span: name_tok.span,
            });
            pos
        };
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
        let (parsed_fields, field_borrows, end_sp) = self.parse_concrete_struct_body(name);
        self.finalize_struct_def(
            sidx,
            name,
            name_tok.span,
            Span::new(kw.span.start, end_sp.end),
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
            self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, name));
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
            let mut field_attrs = ParsedAttrFlags::default();
            while self.peek().kind == TokenKind::Hash {
                let sp = self.peek().span;
                let f = self.parse_attribute_flags();
                field_attrs.merge_from(f, &mut self.errors, sp);
            }
            if self.peek().kind == TokenKind::RBrace {
                break;
            }
            if field_attrs.cfg_disabled {
                while !self.is_eof()
                    && !matches!(
                        self.peek().kind,
                        TokenKind::Comma | TokenKind::Semi | TokenKind::RBrace
                    )
                {
                    self.advance();
                }
                if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                    self.advance();
                }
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

    fn parse_concrete_enum(&mut self, repr_opt: Option<ReprSpec>, lang_item: Option<LangItem>) {
        let kw = self.expect(TokenKind::KwEnum, "`enum`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "enum name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let name = self.table.symbols.intern(&qual_name);
        if let Some(lang) = lang_item {
            self.table.cold.apply_crate_attr(CrateAttrOp::LangItem(lang, name));
        }
        let eidx = self.table.enums.len();
        self.table.enums.push(EnumDef {
            name,
            name_span: name_tok.span,
            variants: Vec::new(),
            max_payload_slots: 0,
            total_slots: 1,
            span: name_tok.span,
        });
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
            let mut var_attrs = ParsedAttrFlags::default();
            while self.peek().kind == TokenKind::Hash {
                let sp = self.peek().span;
                let f = self.parse_attribute_flags();
                var_attrs.merge_from(f, &mut self.errors, sp);
            }
            if self.peek().kind == TokenKind::RBrace {
                break;
            }
            if var_attrs.cfg_disabled {
                while !self.is_eof()
                    && !matches!(
                        self.peek().kind,
                        TokenKind::Comma | TokenKind::Semi | TokenKind::RBrace
                    )
                {
                    if self.peek().kind == TokenKind::LParen || self.peek().kind == TokenKind::LBrace {
                        self.skip_prescan_item();
                        break;
                    }
                    self.advance();
                }
                if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                    self.advance();
                }
                continue;
            }
            let (v_tok, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
            let v_sym = self.intern_at(v_idx);
            let (payload_types, v_end) =
                self.parse_enum_variant_payload(name, v_sym, v_tok, &mut discr);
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
            self.table.cold.set_repr(ColdReprTarget::Enum(eidx), repr);
            total_slots = self.compute_enum_total_slots(repr, &variants, total_slots);
        }
        self.table.enums[eidx] = EnumDef {
            name,
            name_span: name_tok.span,
            variants,
            max_payload_slots,
            total_slots,
            span: Span::new(kw.span.start, rb.span.end),
        };
    }
}

#[cfg(test)]
mod test_attr_tests {
    use crate::core::ext_meta::CfgEnv;
    use crate::core::TargetTriple;
    use crate::syntax::PodParser;

    #[test]
    fn parses_ignore_should_panic_and_cfg_test_items() {
        let src = r#"
#[cfg(test)]
mod suite {
    #[test]
    #[ignore = "slow path"]
    fn skipped() {}

    #[test]
    #[should_panic(expected = "boom \"here\"")]
    fn panics() {}

    #[ignore]
    #[test]
    #[should_panic]
    fn both_attrs() {}
}
"#;
        let mut test_cfg = CfgEnv::new(TargetTriple::host());
        test_cfg.test_mode = true;
        let test_ast = PodParser::parse_module_with_cfg(src, &test_cfg).expect("parse --test");
        assert_eq!(test_ast.functions.len(), 3);

        let m0 = test_ast.cold.fn_test_attr(0).expect("fn 0 test attr");
        assert!(m0.is_test && m0.is_ignore && !m0.should_panic);
        assert_eq!(m0.ignore_reason.as_deref(), Some("slow path"));

        let m1 = test_ast.cold.fn_test_attr(1).expect("fn 1 test attr");
        assert!(m1.is_test && !m1.is_ignore && m1.should_panic);
        assert_eq!(m1.expected_panic.as_deref(), Some("boom \"here\""));

        let m2 = test_ast.cold.fn_test_attr(2).expect("fn 2 test attr");
        assert!(m2.is_test && m2.is_ignore && m2.should_panic);
        assert!(test_ast.fn_attrs(2).is_test);

        let norm_cfg = CfgEnv::new(TargetTriple::host());
        let norm_ast = PodParser::parse_module_with_cfg(src, &norm_cfg).expect("parse normal");
        assert!(norm_ast.functions.is_empty());
    }
}
