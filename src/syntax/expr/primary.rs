//! Primary, path, borrow, and `if` expression parsers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `macro_exp::legacy_builtin`, `sugar`, `state`, `parser`, `ty`, and `composite`.

use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{parse_f32_bits_from_lexeme, Token, TokenKind};
use crate::syntax::macro_exp::legacy_builtin::unescape_rust_str;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, normalize_std_path, resolve_prelude_variant};
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(super) fn parse_atom_no_prefix_no_paren(&mut self) -> ExprId {
        if self.peek().kind == TokenKind::LBrace {
            return self.parse_brace_block_expr().0;
        }
        let (tok, tok_idx) = self.advance_idx();
        match tok.kind {
            TokenKind::IntLit(v) => {
                if let Some(exp_ty) = self.expected_int_ty.filter(|&t| Self::is_64bit_int_ty(t)) {
                    self.push_int64_expr((v as i64) as u64, exp_ty, tok.span)
                } else {
                    let eid = self.table.pod.push_expr(ExprView::IntLit(v), tok.span);
                    self.unsuffixed_ints.insert(eid);
                    eid
                }
            }
            TokenKind::TypedIntLit(v, ty) => {
                let inner = self.table.pod.push_expr(ExprView::IntLit(v), tok.span);
                self.table
                    .pod
                    .push_expr(ExprView::Cast { expr: inner, ty }, tok.span)
            }
            TokenKind::Int64Lit(bits, suffix) => {
                if let Some(ty) = suffix {
                    self.push_int64_expr(bits, ty, tok.span)
                } else if let Some(exp_ty) =
                    self.expected_int_ty.filter(|&t| Self::is_64bit_int_ty(t))
                {
                    self.push_int64_expr(bits, exp_ty, tok.span)
                } else {
                    let pool_idx = self.table.cold.intern_const64(Const64Kind::Int, bits);
                    let eid = self.table.pod.push_expr(
                        ExprView::Int64Lit {
                            is_unsigned: false,
                            pool_idx,
                        },
                        tok.span,
                    );
                    self.unsuffixed_ints.insert(eid);
                    eid
                }
            }
            TokenKind::FloatLit(bits, suffix) => {
                if suffix == Some(false) {
                    let pool_idx = self.table.cold.intern_const64(Const64Kind::Float, bits);
                    self.table.pod.push_expr(
                        ExprView::FloatLit {
                            is_f64: false,
                            pool_idx,
                        },
                        tok.span,
                    )
                } else if suffix.is_none() && self.expected_float_ty == Some(TypeId::F32) {
                    let f32_bits = parse_f32_bits_from_lexeme(self.lex_at(tok_idx));
                    let pool_idx = self.table.cold.intern_const64(Const64Kind::Float, f32_bits);
                    self.table.pod.push_expr(
                        ExprView::FloatLit {
                            is_f64: false,
                            pool_idx,
                        },
                        tok.span,
                    )
                } else {
                    let pool_idx = self.table.cold.intern_const64(Const64Kind::Float, bits);
                    let eid = self.table.pod.push_expr(
                        ExprView::FloatLit {
                            is_f64: true,
                            pool_idx,
                        },
                        tok.span,
                    );
                    if suffix.is_none() {
                        self.unsuffixed_floats.insert(eid, tok.span);
                    }
                    eid
                }
            }
            TokenKind::KwTrue => self.table.pod.push_expr(ExprView::BoolLit(true), tok.span),
            TokenKind::KwFalse => self.table.pod.push_expr(ExprView::BoolLit(false), tok.span),
            TokenKind::StrLit => {
                let unescaped = unescape_rust_str(self.lex_at(tok_idx));
                let sym = self.table.symbols.intern(&unescaped);
                self.table.pod.push_expr(ExprView::StrLit(sym), tok.span)
            }
            TokenKind::ByteStrLit => {
                let unescaped = unescape_rust_str(self.lex_at(tok_idx));
                let sym = self.table.symbols.intern(&unescaped);
                self.table.pod.push_expr(ExprView::ByteStrLit(sym), tok.span)
            }
            TokenKind::KwMatch => self.parse_match_expr(tok),
            TokenKind::LBracket => self.parse_array_literal_expr(tok),
            TokenKind::Amp => self.parse_borrow_prefix_expr(tok),
            TokenKind::Pipe | TokenKind::PipePipe => {
                self.parse_closure_expr(tok.span, tok.kind == TokenKind::PipePipe, false)
            }
            TokenKind::KwMove => {
                let is_or = self.peek().kind == TokenKind::PipePipe;
                if matches!(self.peek().kind, TokenKind::Pipe | TokenKind::PipePipe) {
                    self.advance();
                } else {
                    self.expect(TokenKind::Pipe, "`|`");
                }
                self.parse_closure_expr(tok.span, is_or, true)
            }
            TokenKind::LParen => {
                if self.peek().kind == TokenKind::RParen {
                    let rp = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::IntLit(0),
                        Span::new(tok.span.start, rp.span.end),
                    );
                }
                self.table.pod.push_expr(ExprView::IntLit(0), tok.span)
            }
            TokenKind::KwIf => self.parse_if_expr(tok),
            TokenKind::KwUnsafe if self.peek().kind == TokenKind::LBrace => {
                self.parse_unsafe_block_expr(tok)
            }
            TokenKind::Ident
                if self.lex_at(tok_idx) == "async" && self.peek().kind == TokenKind::LBrace =>
            {
                self.parse_async_block_expr(tok.span, false)
            }
            TokenKind::Ident
                if self.lex_at(tok_idx) == "async"
                    && self.peek().kind == TokenKind::KwMove
                    && self.peek_n(1).kind == TokenKind::LBrace =>
            {
                self.parse_async_block_expr(tok.span, true)
            }
            TokenKind::KwBreak | TokenKind::KwContinue => {
                let st = if tok.kind == TokenKind::KwBreak {
                    crate::core::pod_ast::StmtView::Break
                } else {
                    crate::core::pod_ast::StmtView::Continue
                };
                let (stmt_start, stmt_len) = self.table.pod.push_stmts(&[(st, tok.span)]);
                self.table.pod.push_expr(
                    ExprView::Block {
                        stmt_start,
                        stmt_len: stmt_len as u16,
                        tail: ExprId::NONE,
                    },
                    tok.span,
                )
            }
            TokenKind::Ident | TokenKind::KwUnion => self.parse_ident_or_path_expr(tok, tok_idx),
            _ => self.table.pod.push_expr(ExprView::IntLit(0), tok.span),
        }
    }

    fn assemble_borrow_path_expr(
        &mut self,
        target: SymbolId,
        target_span: Span,
        borrow_start: u32,
        segs: &[(bool, SymbolId, ExprId, Span)],
    ) -> ExprId {
        let mut expr = self.table.pod.push_expr(ExprView::Var(target), target_span);
        for (si, &(is_idx, fld, idx_e, seg_sp)) in segs.iter().enumerate() {
            let sp = Span::new(borrow_start, seg_sp.end);
            expr = if is_idx {
                if si == 0 && !self.slice_vars.contains(&target) {
                    self.table
                        .pod
                        .push_expr(ExprView::ArrayIndex { base: target, index: idx_e }, sp)
                } else {
                    self.table
                        .pod
                        .push_expr(ExprView::SliceIndex { base: expr, index: idx_e }, sp)
                }
            } else {
                self.table
                    .pod
                    .push_expr(ExprView::FieldAccess { base: expr, field: fld }, sp)
            };
        }
        expr
    }

    fn parse_borrow_prefix_expr(&mut self, tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::Ident
            && self.peek_lex() == "raw"
            && matches!(self.peek_n(1).kind, TokenKind::KwConst | TokenKind::KwMut)
        {
            return self.parse_raw_addr_of_expr(tok);
        }
        let kind = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            BorrowKind::Mutable
        } else {
            BorrowKind::Shared
        };
        let is_macro_or_non_var = self.peek().kind != TokenKind::Ident
            || matches!(
                self.peek_n(1).kind,
                TokenKind::ColonColon | TokenKind::LParen | TokenKind::Bang
            );
        if is_macro_or_non_var {
            let is_bang_macro = self.peek().kind == TokenKind::Ident && self.peek_n(1).kind == TokenKind::Bang;
            let inner = self.parse_sub_expr(11);
            if is_bang_macro {
                if let Some((ExprView::Var(tmp_sym), sp)) = self.table.pod.expr_node(inner) {
                    return self.table.pod.push_expr(
                        ExprView::Borrow { kind, target: tmp_sym },
                        Span::new(tok.span.start, sp.end),
                    );
                }
            }
            if matches!(
                self.table.pod.expr_node(inner).map(|(v, _)| v),
                Some(ExprView::Closure { .. })
            ) {
                let sp = self.span_of(inner);
                let tmp_sym = self.fresh_synth_sym("borrow_tmp");
                let let_ty = self.register_let_binding_types(tmp_sym, TypeId::UNKNOWN, inner);
                self.pending_stmts.push((
                    StmtView::Let {
                        name: tmp_sym,
                        mutable: kind == BorrowKind::Mutable,
                        ty: let_ty,
                        init: inner,
                    },
                    sp,
                ));
                return self.table.pod.push_expr(
                    ExprView::Borrow { kind, target: tmp_sym },
                    Span::new(tok.span.start, sp.end),
                );
            }
            return inner;
        }
        let (t_tok, t_idx) = self.expect_idx(TokenKind::Ident, "borrowed target");
        let target = self.intern_at(t_idx);

        let mut segs: Vec<(bool, SymbolId, ExprId, Span)> = Vec::new();
        loop {
            if self.peek().kind == TokenKind::Dot {
                let next = self.peek_n(1);
                if !matches!(next.kind, TokenKind::Ident | TokenKind::IntLit(_)) {
                    break;
                }
                if next.kind == TokenKind::Ident
                    && matches!(self.peek_n(2).kind, TokenKind::LParen | TokenKind::ColonColon)
                {
                    break;
                }
                self.advance();
                let (f_tok, f_idx) = self.advance_idx();
                let field = match f_tok.kind {
                    TokenKind::IntLit(tup_idx) => self.table.symbols.intern(&format!("_{}", tup_idx)),
                    _ => self.intern_at(f_idx),
                };
                segs.push((false, field, ExprId::NONE, f_tok.span));
            } else if segs.is_empty()
                && kind == BorrowKind::Shared
                && self.peek().kind == TokenKind::LBracket
                && self.map_vars.contains_key(&target)
            {
                let _lbr = self.advance();
                let base_expr = self.table.pod.push_expr(ExprView::Var(target), t_tok.span);
                let first = self.parse_sub_expr(0);
                let rb = self.expect(TokenKind::RBracket, "`]`");
                return self.lower_index_postfix(
                    base_expr,
                    first,
                    Span::new(tok.span.start, rb.span.end),
                );
            } else if self.peek().kind == TokenKind::LBracket {
                let lbr = self.advance();
                let base_for_range =
                    self.assemble_borrow_path_expr(target, t_tok.span, tok.span.start, &segs);
                match self.parse_bracket_range_or_index(base_for_range, tok.span.start, lbr.span) {
                    Ok(sub_expr) => return sub_expr,
                    Err((first, rb)) => {
                        segs.push((true, SymbolId::NONE, first, rb.span));
                    }
                }
            } else {
                break;
            }
        }

        if segs.is_empty() {
            return self.table.pod.push_expr(
                ExprView::Borrow { kind, target },
                Span::new(tok.span.start, t_tok.span.end),
            );
        }

        let has_index = segs.iter().any(|&(is_idx, ..)| is_idx);
        if has_index {
            let full_sp = Span::new(tok.span.start, segs.last().unwrap().3.end);
            let loan_arg = if segs[0].0 {
                self.table.pod.push_expr(
                    ExprView::Borrow { kind, target },
                    Span::new(tok.span.start, t_tok.span.end),
                )
            } else {
                self.table.pod.push_expr(
                    ExprView::BorrowField {
                        kind,
                        base: target,
                        field: segs[0].1,
                    },
                    Span::new(tok.span.start, segs[0].3.end),
                )
            };
            let path_expr =
                self.assemble_borrow_path_expr(target, t_tok.span, tok.span.start, &segs);
            let callee = self.table.symbols.intern("__elem_borrow");
            let (list_start, arg_count) = self.table.pod.push_expr_list(&[loan_arg, path_expr]);
            return self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                full_sp,
            );
        }

        let mut expr = self.table.pod.push_expr(
            ExprView::BorrowField {
                kind,
                base: target,
                field: segs[0].1,
            },
            Span::new(tok.span.start, segs[0].3.end),
        );
        for &(_, fld, _, fsp) in &segs[1..] {
            expr = self.table.pod.push_expr(
                ExprView::FieldAccess {
                    base: expr,
                    field: fld,
                },
                Span::new(tok.span.start, fsp.end),
            );
        }
        expr
    }

    fn resolve_contextual_prelude_enum(
        &mut self,
        base_enum: &str,
        variant: &str,
        payloads: &[ExprId],
    ) -> SymbolId {
        let pfx = match base_enum {
            "Option" => "__Option_",
            "Poll" => "__Poll_",
            _ => "__Result_",
        };
        if let Some(ref exp) = self.expected_struct_name {
            if exp == base_enum || exp.starts_with(pfx) {
                return self.table.symbols.intern(exp);
            }
        }
        if let TypeKind::Enum(eidx) = self.current_return_ty.classify() {
            if let Some(edef) = self.table.enums.get(eidx) {
                let ename = self.table.symbols.resolve(edef.name);
                if ename == base_enum || ename.starts_with(pfx) {
                    return edef.name;
                }
            }
        }
        if payloads.len() == 1 {
            if let Some(pty) = self.resolve_elem_expr_type_preserving_borrow(payloads[0]) {
                if pty != TypeId::I32 && pty != TypeId::UNKNOWN {
                    let eidx = if base_enum == "Option" {
                        self.ensure_option_enum(pty)
                    } else if base_enum == "Poll" {
                        self.ensure_poll_enum(pty)
                    } else if variant == "Ok" {
                        self.ensure_result_enum(pty, TypeId::I32)
                    } else {
                        self.ensure_result_enum(TypeId::I32, pty)
                    };
                    return self.table.enums[eidx].name;
                }
            }
        }
        let eidx = if base_enum == "Poll" {
            self.ensure_poll_enum(TypeId::I32)
        } else {
            ensure_builtin_enum(&mut self.table, base_enum)
        };
        self.table.enums[eidx].name
    }

    fn ensure_builtin_call_result_enums(&mut self, cname: &str) {
        if cname == "__rux_fs_read_to_string" {
            let _ = self.ensure_result_enum(TypeId::STRING, TypeId::I32);
        } else if cname == "__rux_fs_read" {
            let _ = self.ensure_result_enum(TypeId::vec_of(TypeId::U8), TypeId::I32);
        } else if cname == "__rux_str_parse_i32" {
            let _ = ensure_builtin_enum(&mut self.table, "Result");
        }
    }

    fn parse_ident_or_path_expr(&mut self, tok: Token, tok_idx: usize) -> ExprId {
        let raw_ident = self.lex_at(tok_idx).to_string();
        if raw_ident == "cfg"
            && self.peek().kind == TokenKind::Bang
            && matches!(
                self.peek_n(1).kind,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace
            )
        {
            let view = crate::syntax::crate_cfg::CfgTokenView {
                source: self.source,
                tokens: &self.tokens,
                token_lexemes: self.token_lexemes.as_deref(),
                cfg_env: &self.cfg_env,
                table: &self.table,
            };
            let mut cursor = self.cursor;
            let (matched, end_pos) = crate::syntax::crate_cfg::eval_cfg_macro_tokens(&view, &mut cursor);
            self.cursor = cursor;
            return self
                .table
                .pod
                .push_expr(ExprView::BoolLit(matched), Span::new(tok.span.start, end_pos));
        }
        if let Some(macro_expr) = self.try_parse_expr_builtin_macro(&raw_ident, tok) {
            return macro_expr;
        }
        if self.peek().kind == TokenKind::Bang
            && matches!(
                self.peek_n(1).kind,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace
            )
        {
            if raw_ident == "matches" {
                return self.parse_matches_macro_expr(tok);
            }
            if raw_ident == "vec" {
                return self.parse_vec_macro_expr(tok);
            }
        }
        if let Some(lowered) = self.try_lower_atomic_unqualified(&raw_ident, tok.span) {
            return lowered;
        }
        let mut resolved_ident: String = if raw_ident == "Self" {
            self.current_impl
                .as_ref()
                .map(|c| c.target_name.clone())
                .unwrap_or_else(|| "Self".to_string())
        } else {
            raw_ident
        };
        if (resolved_ident == "Option" || resolved_ident == "Result")
            && self.peek().kind == TokenKind::ColonColon
        {
            let _ = ensure_builtin_enum(&mut self.table, &resolved_ident);
        }
        let mut explicit_targs: Vec<String> = Vec::new();
        if self.generic_templates.contains_key(&resolved_ident)
            && self.peek().kind == TokenKind::ColonColon
            && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            let targs = self.parse_angle_type_args();
            if let Some(mangled) = self.ensure_monomorphized(&resolved_ident, &targs) {
                resolved_ident = mangled;
            }
        } else if self.generic_templates.contains_key(&resolved_ident) {
            if let Some(ref exp) = self.expected_struct_name {
                let pfx = format!("{}__", resolved_ident);
                let is_box_dyn = resolved_ident == "Box" && exp.starts_with("Box__dyn_");
                if !is_box_dyn && exp.starts_with(&pfx) {
                    resolved_ident = exp.clone();
                }
            }
        } else if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            explicit_targs = self.parse_angle_type_args();
        }
        let sym = self.table.symbols.intern(&resolved_ident);

        if self.peek().kind == TokenKind::ColonColon {
            let mut segs = vec![resolved_ident.clone()];
            let mut last_end = tok.span.end;
            while self.peek().kind == TokenKind::ColonColon {
                if self.peek_n(1).kind == TokenKind::Lt {
                    self.advance();
                    explicit_targs = self.parse_angle_type_args();
                    continue;
                }
                self.advance();
                let (sub_tok, sub_idx) = self.expect_idx(TokenKind::Ident, "path segment");
                last_end = sub_tok.span.end;
                segs.push(self.lex_at(sub_idx).to_string());
            }

            let resolved_segs = self.resolve_module_path(&segs);
            let final_segs = if resolved_segs.is_empty() {
                segs
            } else {
                resolved_segs
            };

            if final_segs.len() >= 2 {
                let var_str = &final_segs[final_segs.len() - 1];
                let is_opt_res = final_segs.len() == 2
                    && matches!(final_segs[0].as_str(), "Option" | "Result");
                let mut enum_sym = if is_opt_res {
                    None
                } else {
                    let enum_path = final_segs[..final_segs.len() - 1].join("::");
                    let find_var = |ep: &str, ev: &str| {
                        self.lookup_enum_by_name(ep)
                            .filter(|(_, ed)| {
                                ed.variants.iter().any(|v| self.table.symbols.resolve(v.name) == ev)
                            })
                            .map(|(_, ed)| ed.name)
                    };
                    find_var(&enum_path, var_str).or_else(|| {
                        (final_segs.len() > 2)
                            .then(|| {
                                let exp = self.expand_path_prefix_for_call(&final_segs);
                                exp.rsplit_once("::").and_then(|(ep, ev)| find_var(ep, ev))
                            })
                            .flatten()
                    })
                };
                if is_opt_res || enum_sym.is_some() {
                    let sub_sym = self.table.symbols.intern(var_str);
                    let is_struct_variant = enum_sym
                        .is_some_and(|en| self.enum_variant_fields.contains_key(&(en, sub_sym)));
                    if !self.disallow_unknown_struct_lit
                        && is_struct_variant
                        && self.peek().kind == TokenKind::LBrace
                    {
                        let enum_name = enum_sym.take().unwrap();
                        return self.parse_enum_struct_variant_init(enum_name, sub_sym, tok.span);
                    }
                    let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), last_end)
                    };
                    let enum_name = enum_sym.take().unwrap_or_else(|| {
                        self.resolve_contextual_prelude_enum(&final_segs[0], var_str, &payloads)
                    });
                    let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                    return self.table.pod.push_expr(
                        ExprView::EnumInit {
                            enum_name,
                            variant: sub_sym,
                            list_start,
                            payload_len: len.min(255) as u8,
                        },
                        Span::new(tok.span.start, end_p),
                    );
                }
            }

            let expanded = self.expand_path_prefix_for_call(&final_segs);
            let joined = normalize_std_path(&expanded, &self.std_fn_aliases);
            self.ensure_async_prim_for_path(&joined);
            let async_short = crate::syntax::ty::async_prim::strip_async_std_prefix(&joined);
            if matches!(async_short, "Poll::Ready" | "Poll::Pending") {
                let var_str = if async_short == "Poll::Ready" { "Ready" } else { "Pending" };
                let sub_sym = self.table.symbols.intern(var_str);
                let (payloads, end_p) = if var_str == "Ready" && self.peek().kind == TokenKind::LParen {
                    let expected_payload = match self.current_return_ty.classify() {
                        TypeKind::Enum(eidx) => self
                            .table
                            .enums
                            .get(eidx)
                            .and_then(|ed| ed.variants.iter().find(|v| v.discriminant == 0))
                            .map(|v| v.payload_types.clone())
                            .unwrap_or_default(),
                        _ => Vec::new(),
                    };
                    self.parse_paren_args_with_expected(&expected_payload)
                } else {
                    (Vec::new(), last_end)
                };
                let enum_sym = self.resolve_contextual_prelude_enum("Poll", var_str, &payloads);
                let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                return self.table.pod.push_expr(
                    ExprView::EnumInit {
                        enum_name: enum_sym,
                        variant: sub_sym,
                        list_start,
                        payload_len: len.min(255) as u8,
                    },
                    Span::new(tok.span.start, end_p),
                );
            }
            self.ensure_builtin_call_result_enums(&joined);
            self.ensure_async_prim_for_path(&joined);
            if let Some(lowered) =
                self.try_lower_atomic_path_expr(&joined, &explicit_targs, tok.span, last_end)
            {
                return lowered;
            }
            if self.peek().kind == TokenKind::LParen {
                if let Some(st_init) =
                    self.try_parse_tuple_struct_call(&joined, &explicit_targs, tok.span)
                {
                    return st_init;
                }
                let mut expected_params = self.lookup_fn_param_types_with_hints(&joined, false);
                if expected_params.is_empty() {
                    expected_params = self.expected_params_for_intrinsic(&joined, &explicit_targs);
                }
                let (mut args, end_p) = self.parse_paren_args_with_expected(&expected_params);
                let call_sp = Span::new(tok.span.start, end_p);
                self.coerce_args_for_expected_params(&mut args, &expected_params);
                if let Some(intrinsic) =
                    self.try_lower_intrinsic_call(&joined, &explicit_targs, &args, call_sp)
                {
                    return intrinsic;
                }
                if let Some(async_call) =
                    self.try_lower_async_primitive_path_call(&joined, &args, call_sp)
                {
                    return async_call;
                }
                if let Some((prefix, method)) = joined.rsplit_once("::") {
                    let _ = self.ensure_trait_default_method_monomorphized(prefix, method);
                }
                let final_name = if joined == "std::thread::spawn" && args.len() == 1 {
                    self.ensure_thread_spawn_join_handle(args[0]);
                    joined
                } else if let Some(net_fn) = self.rewrite_std_net_str_call(&joined, &args) {
                    net_fn
                } else {
                    self.resolve_qualified_std_generic_call(&joined, &explicit_targs, &args)
                        .or_else(|| self.try_monomorphize_fn_call(&joined, &explicit_targs, &args))
                        .unwrap_or(joined)
                };
                let qual_sym = self.table.symbols.intern(&final_name);
                let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                return self.table.pod.push_expr(
                    ExprView::Call {
                        callee: qual_sym,
                        list_start,
                        arg_count,
                    },
                    call_sp,
                );
            }
            let mono_or_joined = if !explicit_targs.is_empty() {
                self.try_monomorphize_fn_call(&joined, &explicit_targs, &[])
                    .unwrap_or(joined)
            } else {
                joined
            };
            let qual_sym = self.table.symbols.intern(&mono_or_joined);
            if self.peek().kind == TokenKind::LBrace {
                if let Some((_, def)) = self.lookup_struct_by_name(&mono_or_joined) {
                    let struct_sym = def.name;
                    let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                    return self.parse_struct_init_body(struct_sym, &expected, tok.span);
                }
                if let Some((uidx, udef)) = self.lookup_union_by_name(&mono_or_joined) {
                    let union_sym = udef.name;
                    return self.parse_union_init_body(uidx, union_sym, tok.span);
                }
                if self.looks_like_struct_lit_brace() {
                    let (provided, rb) = self.parse_struct_field_inits(None);
                    let vals: Vec<ExprId> = provided.into_iter().map(|(_, e)| e).collect();
                    let (list_start, list_len) = self.table.pod.push_expr_list(&vals);
                    return self.table.pod.push_expr(
                        ExprView::StructInit {
                            struct_name: qual_sym,
                            list_start,
                            list_len,
                        },
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
            }
            if let Some(const_or_unit) = self.try_resolve_const_or_unit_struct(
                &mono_or_joined,
                &final_segs,
                Span::new(tok.span.start, last_end),
            ) {
                return const_or_unit;
            }
            let _ = self.ensure_fn_item_ptr_type(qual_sym);
            return self
                .table
                .pod
                .push_expr(ExprView::Var(qual_sym), Span::new(tok.span.start, last_end));
        }

        if let Some((e_str, v_str, takes_payload)) = resolve_prelude_variant(&resolved_ident) {
            let var_sym = self.table.symbols.intern(v_str);
            let (payloads, end_pos) = if takes_payload && self.peek().kind == TokenKind::LParen {
                self.parse_paren_args()
            } else {
                (Vec::new(), tok.span.end)
            };
            let enum_sym = self.resolve_contextual_prelude_enum(e_str, v_str, &payloads);
            let (list_start, len) = self.table.pod.push_expr_list(&payloads);
            return self.table.pod.push_expr(
                ExprView::EnumInit {
                    enum_name: enum_sym,
                    variant: var_sym,
                    list_start,
                    payload_len: len.min(255) as u8,
                },
                Span::new(tok.span.start, end_pos),
            );
        }

        if self.peek().kind == TokenKind::LParen {
            let sym_ty = (!self.closure_vars.contains_key(&sym))
                .then(|| self.resolve_sym_type_with_overrides(sym, &HashMap::new()))
                .flatten();
            if !self.closure_vars.contains_key(&sym) && sym_ty.is_none() {
                if let Some(st_init) =
                    self.try_parse_tuple_struct_call(&resolved_ident, &explicit_targs, tok.span)
                {
                    return st_init;
                }
            }
            if let Some(recv_ty) = sym_ty {
                if let Some(dyn_call) = self.try_parse_callable_dyn_call(sym, recv_ty, tok.span) {
                    return dyn_call;
                }
            }
            if let Some(fp_ty) = sym_ty.filter(|t| t.is_fn_ptr()) {
                let expected = fp_ty
                    .fn_ptr_idx()
                    .and_then(|idx| self.table.cold.fn_ptr_sig(idx))
                    .map(|s| s.param_types.clone())
                    .unwrap_or_default();
                let (args, end_p) = self.parse_paren_args_with_expected(&expected);
                let call_sp = Span::new(tok.span.start, end_p);
                let fn_expr = self.table.pod.push_expr(ExprView::Var(sym), tok.span);
                let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                return self.table.pod.push_expr(
                    ExprView::FnPtrCall {
                        fn_expr,
                        list_start,
                        arg_count,
                    },
                    call_sp,
                );
            }
            let expected_params = if self.closure_vars.contains_key(&sym) {
                Vec::new()
            } else {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                self.ensure_async_prim_for_path(&target_name);
                let norm = normalize_std_path(&target_name, &self.std_fn_aliases);
                let mut params = self.lookup_fn_param_types_with_hints(&norm, false);
                if params.is_empty() {
                    params = self.expected_params_for_intrinsic(&target_name, &explicit_targs);
                }
                params
            };
            let (mut args, end_p) = self.parse_paren_args_with_expected(&expected_params);
            let call_sp = Span::new(tok.span.start, end_p);
            self.coerce_args_for_expected_params(&mut args, &expected_params);
            if !self.closure_vars.contains_key(&sym) {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                if let Some(intrinsic) =
                    self.try_lower_intrinsic_call(&target_name, &explicit_targs, &args, call_sp)
                {
                    return intrinsic;
                }
            }
            let callee_sym = if let Some(cbind) = self.closure_vars.get(&sym).cloned() {
                if let Some(ref adapter) = cbind.fn_ptr_adapter {
                    self.table.symbols.intern(adapter)
                } else {
                    if cbind.env_struct_idx.is_some() {
                        let recv = self.table.pod.push_expr(ExprView::Var(sym), tok.span);
                        args.insert(0, recv);
                    }
                    self.table.symbols.intern(&cbind.fn_name)
                }
            } else {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                let norm_target = normalize_std_path(&target_name, &self.std_fn_aliases);
                let norm_callee = if norm_target == "std::thread::spawn" && args.len() == 1 {
                    self.ensure_thread_spawn_join_handle(args[0]);
                    norm_target
                } else if let Some(net_fn) = self.rewrite_std_net_str_call(&norm_target, &args) {
                    net_fn
                } else {
                    let mono_name = self
                        .try_monomorphize_fn_call(&target_name, &explicit_targs, &args)
                        .unwrap_or(target_name);
                    normalize_std_path(&mono_name, &self.std_fn_aliases)
                };
                self.ensure_builtin_call_result_enums(&norm_callee);
                self.table.symbols.intern(&norm_callee)
            };
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return self.table.pod.push_expr(
                ExprView::Call {
                    callee: callee_sym,
                    list_start,
                    arg_count,
                },
                Span::new(tok.span.start, end_p),
            );
        }


        if self.peek().kind == TokenKind::LBrace {
            if let Some(comp_expr) = self.parse_named_composite_init(&resolved_ident, sym, tok.span) {
                return comp_expr;
            }
        }

        let alias_sym = self.use_aliases.get(&resolved_ident).map(|a| self.table.symbols.intern(a));
        let qual_sym = (!self.mod_stack.is_empty())
            .then(|| self.table.symbols.intern(&self.qualify_in_mod(&resolved_ident)));
        for (cand_idx, cand) in [Some(sym), alias_sym, qual_sym].into_iter().enumerate() {
            let Some(csym) = cand else { continue };
            let hit = if let Some(&(bits, cty)) = self.const_int64_values.get(&csym) {
                Some(self.push_int64_expr(bits, cty, tok.span))
            } else if let Some(&cval) = self.const_values.get(&csym) {
                Some(self.table.pod.push_expr(ExprView::IntLit(cval), tok.span))
            } else if let Some(sval) = self.const_str_values.get(&csym).cloned() {
                let str_sym = self.table.symbols.intern(&sval);
                Some(self.table.pod.push_expr(ExprView::StrLit(str_sym), tok.span))
            } else {
                None
            };
            if let Some(expr_id) = hit {
                if cand_idx == 1 {
                    for imp in &mut self.table.imports {
                        if imp.item_name == Some(sym) {
                            imp.span = Span::default();
                        }
                    }
                    self.table.cold.clear_inline_import_span(sym);
                }
                return expr_id;
            }
        }
        if !explicit_targs.is_empty() {
            let target_name = self.resolve_unqualified_call_name(&resolved_ident);
            self.ensure_async_prim_for_path(&target_name);
            if let Some(mono_name) =
                self.try_monomorphize_fn_call(&target_name, &explicit_targs, &[])
            {
                let mono_sym = self.table.symbols.intern(&mono_name);
                let _ = self.ensure_fn_item_ptr_type(mono_sym);
                return self.table.pod.push_expr(ExprView::Var(mono_sym), tok.span);
            }
        }
        if self
            .resolve_sym_type_with_overrides(sym, &HashMap::new())
            .is_none()
        {
            if let Some(unit_expr) = self.try_resolve_unit_struct_ident(&resolved_ident, tok.span) {
                return unit_expr;
            }
            let target_name = self.resolve_unqualified_call_name(&resolved_ident);
            let target_sym = self.table.symbols.intern(&target_name);
            if self.ensure_fn_item_ptr_type(target_sym).is_some() {
                return self.table.pod.push_expr(ExprView::Var(target_sym), tok.span);
            }
        }
        self.table.pod.push_expr(ExprView::Var(sym), tok.span)
    }

    pub(in crate::syntax) fn lookup_fn_param_types(
        &self,
        fn_name: &str,
        skip_self: bool,
    ) -> Vec<TypeId> {
        let skip = usize::from(skip_self);
        if let Some(cur_sym) = self.current_fn_name {
            if self.table.symbols.resolve(cur_sym) == fn_name {
                return self
                    .current_fn_params
                    .iter()
                    .skip(skip)
                    .map(|&(_, ty)| ty)
                    .collect();
            }
        }
        if let Some(fdef) = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == fn_name)
        {
            return fdef.params.iter().skip(skip).map(|&(_, ty)| ty).collect();
        }
        if let Some(ef) = self
            .table
            .cold
            .pools()
            .ext
            .view()
            .extern_fns
            .iter()
            .find(|ef| self.table.symbols.resolve(ef.local_name) == fn_name)
        {
            return ef.params.iter().skip(skip).copied().collect();
        }
        Vec::new()
    }

    pub(in crate::syntax) fn lookup_fn_param_types_with_hints(
        &mut self,
        fn_name: &str,
        skip_self: bool,
    ) -> Vec<TypeId> {
        let mut out = self.lookup_fn_param_types(fn_name, skip_self);
        let skip = usize::from(skip_self);
        let Some(fn_idx) = self
            .table
            .functions
            .iter()
            .position(|f| self.table.symbols.resolve(f.name) == fn_name)
        else {
            return out;
        };
        let Some(bounds_meta) = self.table.cold.fn_trait_bounds(fn_idx).cloned() else {
            return out;
        };
        let fn_params = self.table.functions[fn_idx].params.clone();
        let fn_span = self.table.functions[fn_idx].span;
        for (pi, pty) in out.iter_mut().enumerate() {
            if pty.is_fn_ptr() {
                continue;
            }
            if !(*pty == TypeId::GENERIC_T || *pty == TypeId::UNKNOWN) {
                continue;
            }
            let Some((_, param_ty)) = fn_params.get(skip + pi) else {
                continue;
            };
            let _ = param_ty;
            let param_match = bounds_meta
                .generic_params
                .iter()
                .flat_map(|gp| gp.bounds.iter())
                .chain(bounds_meta.where_clauses.iter().flat_map(|wp| wp.bounds.iter()))
                .find(|b| {
                    matches!(
                        self.table.symbols.resolve(b.trait_name),
                        "Fn" | "FnMut" | "FnOnce"
                    )
                });
            if let Some(b) = param_match {
                let ret = b
                    .assoc_bindings
                    .iter()
                    .find(|ab| self.table.symbols.resolve(ab.name) == "Output")
                    .map(|ab| ab.ty)
                    .unwrap_or(TypeId::UNIT);
                let sig = crate::core::cold_meta::FnPtrSig {
                    param_types: b.type_args.clone(),
                    return_ty: ret,
                    is_unsafe: false,
                    hrtb_lifetimes: b.higher_ranked_lifetimes.clone(),
                    span: fn_span,
                };
                *pty = self.table.cold.intern_fn_ptr(sig);
            }
        }
        out
    }

    fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let raw_parsed = self.parse_match_pat_kind(ExprId::NONE, None);
            self.expect(TokenKind::Eq, "`=`");
            let prev_exp_float = self.expected_float_ty;
            let prev_exp_int = self.expected_int_ty;
            self.expected_float_ty = None;
            self.expected_int_ty = None;
            let scrutinee = self.parse_sub_expr(0);
            self.expected_float_ty = prev_exp_float;
            self.expected_int_ty = prev_exp_int;
            let parsed = self.finalize_if_let_match_pat(raw_parsed, scrutinee);
            let saved_bind = self.bind_pattern_vars_scoped(&parsed.bindings);
            let (then_expr, rb_then_end) = if self.peek().kind == TokenKind::LBrace {
                self.parse_brace_block_expr()
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                let e = self.parse_sub_expr(0);
                let rb = self.expect(TokenKind::RBrace, "`}`");
                (e, rb.span.end)
            };
            let then_ty = self.resolve_expr_type(then_expr);
            self.restore_iter_var_bindings(saved_bind);
            let mut end_pos = rb_then_end;
            let else_expr = if self.peek().kind == TokenKind::KwElse {
                self.advance();
                if self.peek().kind == TokenKind::KwIf {
                    let next_kw = self.advance();
                    let ex = self.parse_if_expr(next_kw);
                    end_pos = self.span_of(ex).end;
                    ex
                } else if self.peek().kind == TokenKind::LBrace {
                    let (ex, ex_end) = self.parse_brace_block_expr();
                    end_pos = ex_end;
                    ex
                } else {
                    self.expect(TokenKind::LBrace, "`{`");
                    let ex = self.parse_sub_expr(0);
                    end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
                    ex
                }
            } else {
                self.table
                    .pod
                    .push_expr(ExprView::IntLit(0), Span::new(rb_then_end, rb_then_end))
            };
            let else_ty = self.resolve_expr_type(else_expr);
            let arm_span = Span::new(pat_start, rb_then_end);
            self.table.cold.push_match_arm_ext(
                crate::core::cold_meta::MatchArmExtMeta {
                    arm_span,
                    guard: None,
                    pat: parsed.kind,
                },
            );
            let arms = [
                MatchArm {
                    enum_name: parsed.legacy_enum_name, variant_name: parsed.legacy_variant_name,
                    is_wildcard: parsed.legacy_is_wildcard, bindings: parsed.legacy_bindings,
                    binding_count: parsed.legacy_binding_count, body: then_expr, span: arm_span,
                },
                MatchArm {
                    enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, is_wildcard: true,
                    bindings: [SymbolId::NONE; 8], binding_count: 0, body: else_expr,
                    span: Span::new(rb_then_end, end_pos),
                },
            ];
            let (arm_start, arm_count) = self.table.pod.push_match_arms_with_muts_and_refs(
                &arms, &[parsed.legacy_mut_mask, 0], &[parsed.legacy_ref_mask, 0],
            );
            let match_eid = self.table.pod.push_expr(
                ExprView::Match { scrutinee, arm_start, arm_count },
                Span::new(kw_tok.span.start, end_pos),
            );
            self.record_match_hint_from_arm_types(match_eid, &[(then_expr, then_ty), (else_expr, else_ty)]);
            return match_eid;
        }
        let mut branches: Vec<(u32, ExprId, ExprId, u32)> = Vec::new();
        let mut cur_kw_start = kw_tok.span.start;
        let (mut tail_expr, mut has_else, mut end_pos) = (ExprId::NONE, false, kw_tok.span.end);
        loop {
            let (pf, pi, pd) = (self.expected_float_ty, self.expected_int_ty, self.disallow_unknown_struct_lit);
            (self.expected_float_ty, self.expected_int_ty, self.disallow_unknown_struct_lit) = (None, None, true);
            let cond = self.parse_sub_expr(0);
            (self.expected_float_ty, self.expected_int_ty, self.disallow_unknown_struct_lit) = (pf, pi, pd);
            let (then_expr, rb_then_end) = self.parse_brace_block_expr();
            branches.push((cur_kw_start, cond, then_expr, rb_then_end));
            let _ = end_pos;
            end_pos = rb_then_end;
            if self.peek().kind != TokenKind::KwElse { break; }
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                let next_kw = self.advance();
                if self.peek().kind == TokenKind::KwLet {
                    tail_expr = self.parse_if_expr(next_kw);
                    (has_else, end_pos) = (true, self.span_of(tail_expr).end);
                    break;
                }
                cur_kw_start = next_kw.span.start;
                continue;
            }
            let (ex, ex_end) = self.parse_brace_block_expr();
            (tail_expr, has_else, end_pos) = (ex, true, ex_end);
            break;
        }
        let (mut acc, mut acc_has_else, mut acc_end) = (tail_expr, has_else, end_pos);
        for (b_start, cond, then_expr, b_end) in branches.into_iter().rev() {
            let eff_end = if acc_has_else { acc_end } else { b_end };
            acc = self.table.pod.push_expr(ExprView::If { cond, then_expr, else_expr: acc, has_else: acc_has_else }, Span::new(b_start, eff_end));
            (acc_has_else, acc_end) = (true, eff_end);
        }
        acc
    }
}
