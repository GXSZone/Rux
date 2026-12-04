//! `extern "<abi>" { ... }` block, variadic FFI declaration, `extern static`,
//! and `#[no_mangle]` / `#[export_name]` metadata registration for `rux::syntax`.

use crate::core::ext_meta::{ExternAbi, ExternFnDecl, ExternStaticDecl, FnExportMeta};
use crate::core::{Span, TypeId};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{ParseError, ParsedAttrFlags, PodParser};

/// Strips surrounding quotes from an ABI string literal token lexeme.
pub(in crate::syntax) fn parse_abi_literal(raw: &str) -> Option<ExternAbi> {
    let trimmed = raw
        .trim()
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    ExternAbi::parse(trimmed)
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn install_extern_parse_hooks(&mut self) {
        self.is_extern_block_start_hook = Some(|p| p.is_extern_block_start());
        self.parse_extern_block_hook = Some(|p, attrs| p.parse_extern_block(attrs));
        self.parse_optional_extern_abi_hook = Some(|p| p.parse_optional_extern_abi());
        self.record_fn_export_meta_hook =
            Some(|p, fn_idx, abi, attrs| p.record_fn_export_meta(fn_idx, abi, attrs));
    }
    /// Returns `true` when the parser cursor is at `[unsafe] extern ["ABI"] {`.
    pub(in crate::syntax) fn is_extern_block_start(&self) -> bool {
        let mut off = 0usize;
        if self.peek().kind == TokenKind::KwUnsafe {
            off += 1;
        }
        if self.peek_n(off).kind != TokenKind::Ident || self.peek_n_lex(off) != "extern" {
            return false;
        }
        off += 1;
        if self.peek_n(off).kind == TokenKind::StrLit {
            off += 1;
        }
        self.peek_n(off).kind == TokenKind::LBrace
    }

    /// Parses optional `[unsafe] extern ["ABI"]` prefix on an `fn` definition or `extern` block.
    pub(in crate::syntax) fn parse_optional_extern_abi(&mut self) -> ExternAbi {
        if self.peek().kind != TokenKind::Ident || self.peek_lex() != "extern" {
            return ExternAbi::Rust;
        }
        let ext_tok = self.advance();
        if self.peek().kind == TokenKind::StrLit {
            let (abi_tok, abi_idx) = self.advance_idx();
            let raw = self.lex_at(abi_idx);
            match parse_abi_literal(raw) {
                Some(abi) => abi,
                None => {
                    self.errors.push(ParseError {
                        message: format!("Unsupported extern ABI literal {}", raw),
                        span: abi_tok.span,
                    });
                    ExternAbi::C
                }
            }
        } else {
            let _ = ext_tok;
            ExternAbi::C
        }
    }

    /// Parses an `extern "<abi>" { ... }` foreign item block and registers its
    /// `#[link(...)]` libraries, `ExternFnDecl`s, and `ExternStaticDecl`s in `AstColdMeta::ext`.
    pub(in crate::syntax) fn parse_extern_block(&mut self, attrs: ParsedAttrFlags) {
        if self.peek().kind == TokenKind::KwUnsafe {
            self.advance();
        }
        let ext_span = self.peek().span;
        let abi = self.parse_optional_extern_abi();
        if !abi.is_c_abi() {
            self.errors.push(ParseError {
                message: format!("Unsupported ABI `{}` on `extern` block", abi.as_str()),
                span: ext_span,
            });
        }
        let block_lib_name = attrs.link_libs.first().map(|l| l.name.clone());
        for lib in attrs.link_libs {
            self.table.cold.pools_mut().ext.register_link_lib(lib);
        }

        self.expect(TokenKind::LBrace, "`{`");
        let mut pending_attrs = ParsedAttrFlags::default();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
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
            if self.is_eof() || self.peek().kind == TokenKind::RBrace {
                break;
            }
            let item_attrs = std::mem::take(&mut pending_attrs);
            if item_attrs.cfg_disabled {
                self.skip_prescan_item();
                continue;
            }
            for lib in &item_attrs.link_libs {
                self.table.cold.pools_mut().ext.register_link_lib(lib.clone());
            }
            let item_lib = item_attrs
                .link_libs
                .first()
                .map(|l| l.name.clone())
                .or_else(|| block_lib_name.clone());

            let mut item_is_unsafe = true;
            if self.peek().kind == TokenKind::KwUnsafe {
                self.advance();
            } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "safe" {
                item_is_unsafe = false;
                self.advance();
            }

            if self.peek().kind == TokenKind::KwFn {
                self.parse_extern_fn_decl(abi, item_is_unsafe, item_lib, item_attrs);
            } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "static" {
                self.parse_extern_static_decl(item_attrs);
            } else {
                let (tok, idx) = self.advance_idx();
                let found = self.lex_at(idx).to_string();
                self.errors.push(ParseError {
                    message: format!(
                        "Expected `fn` or `static` inside `extern` block, found `{}`",
                        found
                    ),
                    span: tok.span,
                });
                self.skip_prescan_item();
            }
        }
        self.expect(TokenKind::RBrace, "`}`");
    }

    fn parse_extern_fn_decl(
        &mut self,
        abi: ExternAbi,
        is_unsafe: bool,
        lib_name: Option<String>,
        item_attrs: ParsedAttrFlags,
    ) {
        let fn_tok = self.expect(TokenKind::KwFn, "`fn`");
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "extern function name");
        let raw_name = self.lex_at(name_idx).to_string();
        let local_name = if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(&raw_name);
            self.mod_local_fns.insert(raw_name.clone(), qual.clone());
            self.table.symbols.intern(&qual)
        } else {
            self.intern_at(name_idx)
        };
        let link_name = item_attrs.link_name.unwrap_or(raw_name);
        self.skip_angle_args();
        self.expect(TokenKind::LParen, "`(`");

        let mut params = Vec::new();
        let mut is_variadic = false;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            if self.peek().kind == TokenKind::DotDotDot
                || (Self::is_ident_like(self.peek().kind)
                    && self.peek_n(1).kind == TokenKind::Colon
                    && self.peek_n(2).kind == TokenKind::DotDotDot)
            {
                if self.peek().kind != TokenKind::DotDotDot {
                    self.advance();
                    self.advance();
                }
                let dot_tok = self.advance();
                is_variadic = true;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                if self.peek().kind != TokenKind::RParen {
                    self.errors.push(ParseError {
                        message: "`...` must be the last parameter of a variadic extern function"
                            .to_string(),
                        span: dot_tok.span,
                    });
                }
                break;
            }
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
            }
            if Self::is_ident_like(self.peek().kind) && self.peek_n(1).kind == TokenKind::Colon {
                self.advance();
                self.advance();
            }
            params.push(self.parse_elem_type_preserving_borrow());
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else if self.peek().kind != TokenKind::RParen {
                break;
            }
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let prev_ret = self.in_return_type_pos;
            self.in_return_type_pos = true;
            let rty = self.parse_elem_type_preserving_borrow();
            self.in_return_type_pos = prev_ret;
            rty
        } else {
            TypeId::UNIT
        };
        let semi = self.expect(TokenKind::Semi, "`;`");
        let span = Span::new(fn_tok.span.start, semi.span.end.max(rp.span.end));
        self.table.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
            local_name,
            link_name,
            lib_name,
            abi,
            params,
            return_ty,
            is_variadic,
            is_unsafe,
            span,
        });
    }

    fn parse_extern_static_decl(&mut self, item_attrs: ParsedAttrFlags) {
        let st_tok = self.advance(); // `static`
        let is_mut = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            true
        } else {
            false
        };
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "extern static name");
        let raw_name = self.lex_at(name_idx).to_string();
        let local_name = if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(&raw_name);
            self.table.symbols.intern(&qual)
        } else {
            self.intern_at(name_idx)
        };
        let link_name = item_attrs.link_name.unwrap_or(raw_name);
        self.expect(TokenKind::Colon, "`:`");
        let ty = self.parse_elem_type_preserving_borrow();
        let semi = self.expect(TokenKind::Semi, "`;`");
        self.table
            .cold
            .pools_mut()
            .ext
            .register_extern_static(ExternStaticDecl {
                local_name,
                link_name,
                ty,
                is_mut,
                span: Span::new(st_tok.span.start, semi.span.end),
            });
    }

    /// Registers `FnExportMeta` when a function has a non-Rust ABI, `#[no_mangle]`,
    /// `#[export_name = "..."]`, or `#[link_section = "..."]`.
    pub(in crate::syntax) fn record_fn_export_meta(
        &mut self,
        fn_idx: usize,
        abi: ExternAbi,
        attrs: &ParsedAttrFlags,
    ) {
        if abi == ExternAbi::Rust
            && !attrs.no_mangle
            && attrs.export_name.is_none()
            && attrs.link_section.is_none()
        {
            return;
        }
        self.table.cold.pools_mut().ext.register_fn_export(FnExportMeta {
            fn_idx: fn_idx as u32,
            abi,
            export_name: attrs.export_name.clone(),
            no_mangle: attrs.no_mangle,
            link_section: attrs.link_section.clone(),
        });
    }
}
