//! Trait bound, generic parameter, `where` clause, and default-method
//! substitution helpers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! and `state` (plus `ty::generics` for token-level lifetime merging).

use crate::core::cold_meta::{
    AssocBindingSpec, GenericParamKind, GenericParamSpec, TraitBoundSpec, WherePredicateSpec,
};
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::state::{ClosureBinding, PodParser};

impl<'a> PodParser<'a> {
    fn consume_generic_close_gt(&mut self) {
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
        }
    }

    fn peek_is_generic_close_gt(&self) -> bool {
        self.pending_close_gt || matches!(self.peek().kind, TokenKind::Gt | TokenKind::Shr)
    }

    pub(in crate::syntax::ty) fn parse_hrtb_lifetimes(&mut self) -> Vec<SymbolId> {
        let mut lifetimes = Vec::new();
        if self.peek().kind != TokenKind::KwFor || self.peek_n(1).kind != TokenKind::Lt {
            return lifetimes;
        }
        self.advance(); // `for`
        self.advance(); // `<`
        while !self.is_eof() && !self.peek_is_generic_close_gt() {
            if let Some(lt) = self.try_parse_lifetime_sym() {
                lifetimes.push(lt);
            } else {
                self.advance();
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.consume_generic_close_gt();
        lifetimes
    }

    /// Parses a single trait bound such as `Clone`, `?Sized`, `!Send`,
    /// `Iterator<Item = i32>`, or `for<'a> Fn(&'a i32) -> i32`.
    pub(in crate::syntax) fn parse_single_trait_bound(&mut self) -> Option<TraitBoundSpec> {
        let start_span = self.peek().span;
        let higher_ranked_lifetimes = self.parse_hrtb_lifetimes();

        let mut is_negative = false;
        let mut is_maybe = false;
        if self.peek().kind == TokenKind::Bang {
            is_negative = true;
            self.advance();
        } else if self.peek().kind == TokenKind::Question {
            is_maybe = true;
            self.advance();
        }

        if !Self::is_ident_like(self.peek().kind) {
            return None;
        }
        let (first_tok, first_idx) = self.advance_idx();
        let mut segs = vec![self.lex_at(first_idx).to_string()];
        let mut end_pos = first_tok.span.end;
        while self.peek().kind == TokenKind::ColonColon && Self::is_ident_like(self.peek_n(1).kind)
        {
            self.advance();
            let (seg_tok, seg_idx) = self.advance_idx();
            end_pos = seg_tok.span.end;
            segs.push(self.lex_at(seg_idx).to_string());
        }
        let resolved_segs = self.resolve_module_path(&segs);
        let raw_path = if resolved_segs.is_empty() {
            segs.join("::")
        } else {
            resolved_segs.join("::")
        };
        let canon_trait = if let Some(al) = self.use_aliases.get(&raw_path) {
            al.clone()
        } else {
            raw_path
        };
        let short_or_canon = canon_trait
            .rsplit_once("::")
            .map(|(_, s)| s)
            .unwrap_or(&canon_trait);
        if short_or_canon == "Future" {
            self.ensure_future_trait();
        }
        let trait_name = if self.table.traits.iter().any(|t| {
            let tn = self.table.symbols.resolve(t.name);
            tn == canon_trait || tn == short_or_canon
        }) {
            self.table
                .traits
                .iter()
                .find(|t| {
                    let tn = self.table.symbols.resolve(t.name);
                    tn == canon_trait || tn == short_or_canon
                })
                .map(|t| t.name)
                .unwrap_or_else(|| self.table.symbols.intern(short_or_canon))
        } else {
            self.table.symbols.intern(&canon_trait)
        };

        let mut type_args = Vec::new();
        let mut assoc_bindings = Vec::new();
        if self.peek().kind == TokenKind::Lt {
            self.advance();
            while !self.is_eof() && !self.peek_is_generic_close_gt() {
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                    continue;
                }
                if let Some(_lt) = self.try_parse_lifetime_sym() {
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    }
                    continue;
                }
                if Self::is_ident_like(self.peek().kind) && self.peek_n(1).kind == TokenKind::Eq {
                    let (an_tok, an_idx) = self.advance_idx();
                    let an_sym = self.intern_at(an_idx);
                    self.advance(); // `=`
                    let ty = self.parse_sub_type();
                    let sp = Span::new(an_tok.span.start, self.previous_tok_end(an_tok.span.end));
                    end_pos = sp.end;
                    assoc_bindings.push(AssocBindingSpec {
                        name: an_sym,
                        ty,
                        span: sp,
                    });
                } else {
                    let ty = self.parse_sub_type();
                    end_pos = self.previous_tok_end(end_pos);
                    type_args.push(ty);
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            end_pos = self.peek().span.end.max(end_pos);
            self.consume_generic_close_gt();
        } else if self.peek().kind == TokenKind::LParen {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                    continue;
                }
                let ty = self.parse_sub_type();
                type_args.push(ty);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            let rp = self.expect(TokenKind::RParen, "`)`");
            end_pos = rp.span.end;
            if self.peek().kind == TokenKind::Arrow {
                let arr = self.advance();
                let ret_ty = self.parse_sub_type();
                end_pos = self.previous_tok_end(arr.span.end);
                let out_sym = self.table.symbols.intern("Output");
                assoc_bindings.push(AssocBindingSpec {
                    name: out_sym,
                    ty: ret_ty,
                    span: Span::new(arr.span.start, end_pos),
                });
            }
        }

        Some(TraitBoundSpec {
            trait_name,
            type_args,
            assoc_bindings,
            higher_ranked_lifetimes,
            is_negative,
            is_maybe,
            span: Span::new(start_span.start, end_pos),
        })
    }

    pub(in crate::syntax) fn previous_tok_end(&self, fallback: u32) -> u32 {
        self.tokens
            .get(self.cursor.saturating_sub(1))
            .map_or(fallback, |t| t.span.end)
    }

    /// Parses `+`-separated trait bounds and lifetime bounds (e.g., `Clone + Send + 'static`).
    pub(in crate::syntax) fn parse_trait_bound_list(
        &mut self,
    ) -> (Vec<TraitBoundSpec>, Vec<SymbolId>) {
        let mut bounds = Vec::new();
        let mut lifetime_bounds = Vec::new();
        loop {
            if let Some(lt) = self.try_parse_lifetime_sym() {
                lifetime_bounds.push(lt);
            } else if matches!(
                self.peek().kind,
                TokenKind::Ident | TokenKind::KwUnion | TokenKind::Question | TokenKind::Bang
            ) || (self.peek().kind == TokenKind::KwFor && self.peek_n(1).kind == TokenKind::Lt)
            {
                if let Some(b) = self.parse_single_trait_bound() {
                    bounds.push(b);
                } else {
                    break;
                }
            } else {
                break;
            }
            if self.peek().kind == TokenKind::Plus {
                self.advance();
            } else {
                break;
            }
        }
        (bounds, lifetime_bounds)
    }

    /// Parses `<'a, T: Bound + ?Sized = Default, ...>` into structured `GenericParamSpec`s
    /// and registers parsed type parameters into `self.active_generic_params`.
    pub(in crate::syntax) fn parse_generic_params_spec(&mut self) -> Vec<GenericParamSpec> {
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return params;
        }
        self.advance(); // `<`
        while !self.is_eof() && !self.peek_is_generic_close_gt() {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            let p_start = self.peek().span;
            if let Some(lt_sym) = self.try_parse_lifetime_sym() {
                let mut bounds = Vec::new();
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let (bs, lts) = self.parse_trait_bound_list();
                    bounds.extend(bs);
                    for l in lts {
                        bounds.push(TraitBoundSpec {
                            trait_name: l,
                            type_args: Vec::new(),
                            assoc_bindings: Vec::new(),
                            higher_ranked_lifetimes: Vec::new(),
                            is_negative: false,
                            is_maybe: false,
                            span: p_start,
                        });
                    }
                }
                let p_end = self.previous_tok_end(p_start.end);
                params.push(GenericParamSpec {
                    name: lt_sym,
                    kind: GenericParamKind::Lifetime,
                    is_maybe_unsized: false,
                    bounds,
                    default_ty: None,
                    span: Span::new(p_start.start, p_end),
                });
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            if self.peek().kind == TokenKind::KwConst {
                self.advance();
                if Self::is_ident_like(self.peek().kind) {
                    let (_, p_idx) = self.advance_idx();
                    let p_sym = self.intern_at(p_idx);
                    if self.peek().kind == TokenKind::Colon {
                        self.advance();
                        let _ = self.parse_sub_type();
                    }
                    let p_end = self.previous_tok_end(p_start.end);
                    params.push(GenericParamSpec {
                        name: p_sym,
                        kind: GenericParamKind::Type,
                        is_maybe_unsized: false,
                        bounds: Vec::new(),
                        default_ty: None,
                        span: Span::new(p_start.start, p_end),
                    });
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            if !Self::is_ident_like(self.peek().kind) {
                self.advance();
                continue;
            }
            let (p_tok, p_idx) = self.advance_idx();
            let p_name = self.lex_at(p_idx).to_string();
            let p_sym = self.table.symbols.intern(&p_name);
            self.active_generic_params.insert(p_name);
            let (bounds, is_maybe_unsized) = if self.peek().kind == TokenKind::Colon {
                self.advance();
                let (bs, _) = self.parse_trait_bound_list();
                let maybe_unsized = bs
                    .iter()
                    .any(|b| b.is_maybe && self.table.symbols.resolve(b.trait_name) == "Sized");
                (bs, maybe_unsized)
            } else {
                (Vec::new(), false)
            };
            let default_ty = if self.peek().kind == TokenKind::Eq {
                self.advance();
                Some(self.parse_sub_type())
            } else {
                None
            };
            let p_end = self.previous_tok_end(p_tok.span.end);
            params.push(GenericParamSpec {
                name: p_sym,
                kind: GenericParamKind::Type,
                is_maybe_unsized,
                bounds,
                default_ty,
                span: Span::new(p_tok.span.start, p_end),
            });
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.consume_generic_close_gt();
        params
    }

    /// Parses a `where ...` clause into `Vec<WherePredicateSpec>`.
    pub(in crate::syntax) fn parse_where_clauses(&mut self) -> Vec<WherePredicateSpec> {
        let mut preds = Vec::new();
        if !(self.peek().kind == TokenKind::Ident && self.peek_lex() == "where") {
            return preds;
        }
        self.advance(); // `where`
        while !self.is_eof() {
            let k = self.peek().kind;
            if matches!(k, TokenKind::LBrace | TokenKind::Semi | TokenKind::Eq) {
                break;
            }
            let pred_start = self.peek().span;
            if let Some(lt_sym) = self.try_parse_lifetime_sym() {
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                }
                let (bounds, lifetime_bounds) = self.parse_trait_bound_list();
                let pred_end = self.previous_tok_end(pred_start.end);
                preds.push(WherePredicateSpec {
                    target_ty: TypeId::UNIT,
                    target_name: lt_sym,
                    bounds,
                    lifetime_bounds,
                    hrtb_lifetimes: Vec::new(),
                    span: Span::new(pred_start.start, pred_end),
                });
            } else {
                let hrtb_lifetimes = self.parse_hrtb_lifetimes();
                let target_name = if Self::is_ident_like(self.peek().kind) {
                    let s = self.peek_lex().to_string();
                    self.table.symbols.intern(&s)
                } else {
                    SymbolId::NONE
                };
                let target_ty = self.parse_sub_type();
                if self.peek().kind != TokenKind::Colon {
                    break;
                }
                self.advance(); // `:`
                let (mut bounds, lifetime_bounds) = self.parse_trait_bound_list();
                if !hrtb_lifetimes.is_empty() {
                    for b in &mut bounds {
                        for &lt in &hrtb_lifetimes {
                            if !b.higher_ranked_lifetimes.contains(&lt) {
                                b.higher_ranked_lifetimes.push(lt);
                            }
                        }
                    }
                }
                let pred_end = self.previous_tok_end(pred_start.end);
                preds.push(WherePredicateSpec {
                    target_ty,
                    target_name,
                    bounds,
                    lifetime_bounds,
                    hrtb_lifetimes,
                    span: Span::new(pred_start.start, pred_end),
                });
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        preds
    }

    /// Captures a type expression up to `,`, `;`, `=`, `{`, `)`, or `>` as a canonical
    /// source string without altering `AstTable` state, for default-method substitution.
    pub(in crate::syntax) fn capture_type_tokens_as_string(&self, start: usize, end: usize) -> String {
        let mut out = String::new();
        for idx in start..end.min(self.tokens.len()) {
            let lx = self.lex_at(idx);
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(lx);
        }
        out
    }

    /// Checks whether a parsed source snippet represents a valid concrete type token stream.
    pub(in crate::syntax) fn canonical_target_prefix(target_src: &str, ty: TypeId) -> String {
        let trimmed = target_src.trim();
        let toks = SwarLexer::tokenize(trimmed);
        let non_eof: Vec<(&str, TokenKind)> = toks
            .iter()
            .take_while(|t| t.kind != TokenKind::Eof)
            .map(|t| (t.lexeme(trimmed), t.kind))
            .collect();
        if non_eof.len() == 1 {
            return non_eof[0].0.to_string();
        }
        // Strip lifetime-only angle lists (e.g. `PodParser<'a>` -> `PodParser`).
        let mut stripped_parts: Vec<&str> = Vec::with_capacity(non_eof.len());
        let mut idx = 0usize;
        while idx < non_eof.len() {
            if non_eof[idx].1 == TokenKind::Lt {
                let mut end = idx + 1;
                let mut depth = 1usize;
                let mut only_lifetimes = true;
                while end < non_eof.len() && depth > 0 {
                    match non_eof[end].1 {
                        TokenKind::Lt => {
                            depth += 1;
                            only_lifetimes = false;
                        }
                        TokenKind::Gt => depth -= 1,
                        TokenKind::Shr => depth = depth.saturating_sub(2),
                        TokenKind::Lifetime | TokenKind::Comma => {}
                        _ => only_lifetimes = false,
                    }
                    end += 1;
                }
                if only_lifetimes && depth == 0 {
                    idx = end;
                    continue;
                }
            }
            if non_eof[idx].1 != TokenKind::Lifetime {
                stripped_parts.push(non_eof[idx].0);
            }
            idx += 1;
        }
        if stripped_parts.len() == 1 {
            return stripped_parts[0].to_string();
        }
        let cleaned = stripped_parts.join(" ");
        let mut out = String::new();
        for ch in cleaned.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else if ch == '*' {
                out.push_str("Ptr_");
            } else if ch == '&' {
                out.push_str("Ref_");
            } else if !ch.is_whitespace() {
                out.push('_');
            }
        }
        if out.is_empty() {
            format!("Ty_{}", ty.0)
        } else {
            out
        }
    }

    /// Registers a parsed parameter symbol in parser type/borrow tracking tables.
    pub(in crate::syntax) fn register_param_var_in_scope(&mut self, p_sym: SymbolId, p_ty: TypeId) {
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
                    ClosureBinding {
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

    /// Parses an optional `self` / `&self` / `&mut self` receiver inside an `impl` method signature.
    pub(in crate::syntax) fn try_parse_impl_self_param(
        &mut self,
        params: &mut Vec<(SymbolId, TypeId)>,
        param_borrows: &mut Vec<Option<BorrowKind>>,
        param_muts: &mut Vec<bool>,
    ) -> bool {
        let Some((_, impl_ty)) = self
            .current_impl
            .as_ref()
            .map(|c| (c.struct_idx, c.target_ty))
        else {
            return false;
        };
        let saved = self.cursor;
        let (bkind, is_mut_recv) = if self.peek().kind == TokenKind::Amp {
            self.advance();
            let _ = self.try_parse_lifetime_sym();
            if self.peek().kind == TokenKind::KwMut && self.peek_n_lex(1) == "self" {
                self.advance();
                (Some(BorrowKind::Mutable), true)
            } else if self.peek_lex() == "self" {
                (Some(BorrowKind::Shared), false)
            } else {
                self.cursor = saved;
                return false;
            }
        } else if self.peek_lex() == "self" && self.peek_n(1).kind != TokenKind::Colon {
            (None, false)
        } else if self.peek().kind == TokenKind::KwMut
            && self.peek_n_lex(1) == "self"
            && self.peek_n(2).kind != TokenKind::Colon
        {
            self.advance();
            (None, true)
        } else {
            return false;
        };
        let (_, self_idx) = self.advance_idx();
        let self_sym = self.intern_at(self_idx);
        if let Some(bk) = bkind {
            self.ref_params.insert(self_sym);
            self.ref_param_kinds.insert(self_sym, bk);
        }
        self.register_param_var_in_scope(self_sym, impl_ty);
        params.push((self_sym, impl_ty));
        param_borrows.push(bkind);
        param_muts.push(is_mut_recv);
        true
    }
}
