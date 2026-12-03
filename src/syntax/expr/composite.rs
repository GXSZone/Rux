//! Composite literal (`[...]`, `vec![...]`, struct init), `match`, and closure
//! expression parsers for `rux::syntax`.

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{build_ordered_struct_init, emit_for_range_loop, emit_vec_push_stmt};

impl<'a> PodParser<'a> {
    pub(super) fn parse_brace_block_expr(&mut self) -> (ExprId, u32) {
        let prev_in_expr_block = self.in_expr_block;
        self.in_expr_block = true;
        let saved_scope = self.save_lexical_scope();
        let block_hook = self.parse_stmt_block;
        let (mut stmts, blk_sp) = block_hook(self);
        self.restore_lexical_scope(saved_scope);
        self.in_expr_block = prev_in_expr_block;
        let expr = if stmts.is_empty() {
            self.table.pod.push_expr(ExprView::IntLit(0), blk_sp)
        } else if stmts.len() == 1 {
            if let StmtView::Expr(e) = stmts[0].0 {
                e
            } else {
                let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
                self.table.pod.push_expr(
                    ExprView::Block {
                        stmt_start,
                        stmt_len: stmt_len as u16,
                        tail: ExprId::NONE,
                    },
                    blk_sp,
                )
            }
        } else {
            let tail = if let Some((StmtView::Expr(tail_e), _)) = stmts.last().copied() {
                stmts.pop();
                tail_e
            } else {
                ExprId::NONE
            };
            let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
            self.table.pod.push_expr(
                ExprView::Block {
                    stmt_start,
                    stmt_len: stmt_len as u16,
                    tail,
                },
                blk_sp,
            )
        };
        (expr, blk_sp.end)
    }

    pub(super) fn parse_match_expr(&mut self, kw_tok: Token) -> ExprId {
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        let scrutinee = self.parse_sub_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expect(TokenKind::LBrace, "`{`");
        let mut arms: Vec<MatchArm> = Vec::new();
        let mut arm_mut_masks: Vec<u8> = Vec::new();
        let mut arm_ref_masks: Vec<u8> = Vec::new();
        let mut arm_type_hints: Vec<(ExprId, Option<TypeId>)> = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let pat_start = self.peek().span.start;
            let mut enum_name = SymbolId::NONE;
            let mut variant_name = SymbolId::NONE;
            let mut is_wildcard = false;
            let mut bindings = [SymbolId::NONE; 8];
            let mut binding_count = 0u8;
            let mut arm_mut_mask = 0u8;
            let mut arm_ref_mask = 0u8;

            match self.peek().kind {
                TokenKind::Ident if self.peek_lex() == "_" => {
                    self.advance();
                    is_wildcard = true;
                }
                TokenKind::IntLit(v) => {
                    self.advance();
                    variant_name = self.table.symbols.intern(&v.to_string());
                }
                TokenKind::Minus => {
                    self.advance();
                    if let TokenKind::IntLit(v) = self.peek().kind {
                        self.advance();
                        variant_name = self.table.symbols.intern(&(-v).to_string());
                    }
                }
                TokenKind::Ident => {
                    let (mut en, vn, bds, cnt, mm, rm) = self.parse_enum_pattern();
                    if en != SymbolId::NONE && self.lookup_enum(en).is_none() {
                        let en_str = self.table.symbols.resolve(en).to_string();
                        if let Some((_, ed)) = self.lookup_enum_by_name(&en_str) {
                            en = ed.name;
                        } else if let Some((ExprView::Var(ssym), _)) =
                            self.table.pod.expr_node(scrutinee)
                        {
                            if let Some(&eidx) = self.local_enums.get(&ssym) {
                                if let Some(ed) = self.table.enums.get(eidx) {
                                    en = ed.name;
                                }
                            }
                        }
                    }
                    enum_name = self.resolve_scrutinee_concrete_enum(scrutinee, en);
                    variant_name = vn;
                    bindings = bds;
                    binding_count = cnt;
                    arm_mut_mask = mm;
                    arm_ref_mask = rm;
                }
                _ => {
                    self.advance();
                    is_wildcard = true;
                }
            }

            self.expect(TokenKind::FatArrow, "`=>`");
            let mut saved_arm_bind = Vec::new();
            let arm_bind_infos = if !is_wildcard && binding_count > 0 {
                self.infer_arm_binding_types(
                    scrutinee,
                    enum_name,
                    variant_name,
                    binding_count as usize,
                )
            } else {
                Vec::new()
            };
            for bi in 0..(binding_count as usize).min(bindings.len()) {
                if bindings[bi] != SymbolId::NONE {
                    let (pty, is_bor_payload) = arm_bind_infos
                        .get(bi)
                        .copied()
                        .unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (arm_ref_mask & (1u8 << bi)) != 0;
                    let is_borrowed =
                        (is_bor_payload || is_ref_bind) && !self.is_copy_type_syntax(pty);
                    saved_arm_bind.push(self.save_and_bind_iter_var_borrowed(
                        bindings[bi],
                        pty,
                        is_borrowed,
                    ));
                }
            }
            let (body, arm_end) = if self.peek().kind == TokenKind::LBrace {
                self.parse_brace_block_expr()
            } else if self.peek().kind == TokenKind::KwReturn {
                let rtok = self.advance();
                let (val, end) = if matches!(
                    self.peek().kind,
                    TokenKind::Comma | TokenKind::RBrace | TokenKind::Semi
                ) {
                    (
                        self.table.pod.push_expr(ExprView::IntLit(0), rtok.span),
                        rtok.span.end,
                    )
                } else {
                    let e = self.parse_sub_expr(0);
                    let end = self.span_of(e).end;
                    (e, end)
                };
                let sp = Span::new(rtok.span.start, end);
                let (stmt_start, stmt_len) =
                    self.table.pod.push_stmts(&[(StmtView::Return(val), sp)]);
                let blk = self.table.pod.push_expr(
                    ExprView::Block {
                        stmt_start,
                        stmt_len: stmt_len as u16,
                        tail: ExprId::NONE,
                    },
                    sp,
                );
                (blk, end)
            } else {
                let e = self.parse_sub_expr(0);
                let end = self.span_of(e).end;
                (e, end)
            };
            let arm_body_ty = self.resolve_expr_type(body).or_else(|| {
                let body_leaf = match self.table.pod.expr_node(body).map(|(v, _)| v) {
                    Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                    _ => body,
                };
                if let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(body_leaf) {
                    let cnt = (binding_count as usize).min(bindings.len());
                    if let Some(bi) = (0..cnt).find(|&i| bindings[i] == bsym) {
                        return arm_bind_infos
                            .get(bi)
                            .map(|&(t, _)| t)
                            .filter(|&t| t != TypeId::UNKNOWN);
                    }
                }
                None
            });
            arm_type_hints.push((body, arm_body_ty));
            self.restore_iter_var_bindings(saved_arm_bind);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }

            arms.push(MatchArm {
                enum_name,
                variant_name,
                is_wildcard,
                bindings,
                binding_count,
                body,
                span: Span::new(pat_start, arm_end),
            });
            arm_mut_masks.push(arm_mut_mask);
            arm_ref_masks.push(arm_ref_mask);
        }

        let rb = self.expect(TokenKind::RBrace, "`}`");
        let full_span = Span::new(kw_tok.span.start, rb.span.end);
        let (arm_start, arm_count) = self
            .table
            .pod
            .push_match_arms_with_muts_and_refs(&arms, &arm_mut_masks, &arm_ref_masks);
        let match_eid = self.table.pod.push_expr(
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            },
            full_span,
        );
        self.record_match_hint_from_arm_types(match_eid, &arm_type_hints);
        match_eid
    }

    pub(super) fn parse_array_literal_expr(&mut self, tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::RBracket {
            let rb = self.advance();
            return self.table.pod.push_expr(
                ExprView::ArrayLit { list_start: 0, list_len: 0 },
                Span::new(tok.span.start, rb.span.end),
            );
        }
        let first = self.parse_sub_expr(0);
        if self.peek().kind == TokenKind::Semi {
            self.advance();
            let prev_exp_float = self.expected_float_ty;
            let prev_exp_int = self.expected_int_ty;
            self.expected_float_ty = None;
            self.expected_int_ty = None;
            let (n_tok, n_idx) = self.advance_idx();
            self.expected_float_ty = prev_exp_float;
            self.expected_int_ty = prev_exp_int;
            let count = match n_tok.kind {
                TokenKind::IntLit(n) if n > 0 => n as usize,
                TokenKind::Ident => {
                    let s = self.intern_at(n_idx);
                    self.const_values.get(&s).copied().unwrap_or(1).max(1) as usize
                }
                _ => 1,
            };
            let rb = self.expect(TokenKind::RBracket, "`]`");
            let items = vec![first; count];
            let (list_start, list_len) = self.table.pod.push_expr_list(&items);
            return self.table.pod.push_expr(
                ExprView::ArrayLit { list_start, list_len },
                Span::new(tok.span.start, rb.span.end),
            );
        }
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        if self.expected_float_ty.is_none() && self.resolve_expr_type(first) == Some(TypeId::F32) {
            self.expected_float_ty = Some(TypeId::F32);
        }
        if self.expected_int_ty.is_none() {
            self.expected_int_ty = self
                .resolve_expr_type(first)
                .filter(|&t| Self::is_64bit_int_ty(t));
        }
        let mut items = vec![first];
        while self.peek().kind == TokenKind::Comma {
            self.advance();
            if self.peek().kind == TokenKind::RBracket {
                break;
            }
            let el = self.parse_sub_expr(0);
            if self.expected_float_ty.is_none() && self.resolve_expr_type(el) == Some(TypeId::F32) {
                self.expected_float_ty = Some(TypeId::F32);
            }
            if self.expected_int_ty.is_none() {
                self.expected_int_ty = self
                    .resolve_expr_type(el)
                    .filter(|&t| Self::is_64bit_int_ty(t));
            }
            items.push(el);
        }
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        if items
            .iter()
            .any(|&it| self.resolve_expr_type(it) == Some(TypeId::F32))
        {
            for it in &mut items {
                *it = self.retype_unsuffixed_float_to_f32(*it);
            }
        } else if let Some(t64) = items
            .iter()
            .find_map(|&it| self.resolve_expr_type(it).filter(|&t| Self::is_64bit_int_ty(t)))
        {
            for it in &mut items {
                *it = self.retype_unsuffixed_int_to_64(*it, t64);
            }
        }
        let rb = self.expect(TokenKind::RBracket, "`]`");
        self.unify_array_lit_enum_elems(&mut items);
        let (list_start, list_len) = self.table.pod.push_expr_list(&items);
        self.table.pod.push_expr(
            ExprView::ArrayLit { list_start, list_len },
            Span::new(tok.span.start, rb.span.end),
        )
    }

    pub(super) fn parse_named_composite_init(
        &mut self,
        resolved_ident: &str,
        mut sym: SymbolId,
        tok_span: Span,
    ) -> Option<ExprId> {
        if self.lookup_struct_by_name(resolved_ident).is_none()
            && self.generic_templates.contains_key(resolved_ident)
        {
            let (provided, rb) = self.parse_struct_field_inits(None);
            let param_cnt = self
                .generic_templates
                .get(resolved_ident)
                .map(|t| t.type_params.len())
                .unwrap_or(1);
            let mut inferred_args = Vec::with_capacity(param_cnt);
            for idx in 0..param_cnt {
                let ty_name = provided
                    .get(idx)
                    .map(|&(_, eid)| self.infer_expr_type_src(eid))
                    .unwrap_or_else(|| "i32".to_string());
                inferred_args.push(ty_name);
            }
            if let Some(mangled) = self.ensure_monomorphized(resolved_ident, &inferred_args) {
                sym = self.table.symbols.intern(&mangled);
            }
            if let Some((sidx, def)) = self.lookup_struct(sym) {
                let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                let field_types: Vec<(SymbolId, TypeId)> = def
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(fi, f)| {
                        let fty = if f.ty.is_dyn_trait() {
                            if let Some(bk) = self.table.struct_field_borrow(sidx, fi) {
                                TypeId::ref_of_elem(f.ty, bk)
                            } else {
                                f.ty
                            }
                        } else {
                            f.ty
                        };
                        (f.name, fty)
                    })
                    .collect();
                let coerced_provided: Vec<(SymbolId, ExprId)> = provided
                    .into_iter()
                    .map(|(f_sym, val)| {
                        let coerced = if let Some(&(_, fty)) =
                            field_types.iter().find(|&&(k, _)| k == f_sym)
                        {
                            self.coerce_expr_for_expected_ty(val, fty, self.span_of(val))
                        } else {
                            val
                        };
                        (f_sym, coerced)
                    })
                    .collect();
                return Some(build_ordered_struct_init(
                    &mut self.table,
                    sym,
                    &expected,
                    &coerced_provided,
                    tok_span,
                    Span::new(tok_span.start, rb.span.end),
                ));
            }
            return None;
        }
        if let Some((_, def)) = self.lookup_struct_by_name(resolved_ident) {
            let struct_sym = def.name;
            let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
            return Some(self.parse_struct_init_body(struct_sym, &expected, tok_span));
        }
        if let Some((uidx, udef)) = self.lookup_union_by_name(resolved_ident) {
            let union_sym = udef.name;
            return Some(self.parse_union_init_body(uidx, union_sym, tok_span));
        }
        None
    }

    pub(super) fn parse_struct_init_body(
        &mut self,
        struct_sym: SymbolId,
        expected: &[SymbolId],
        start_span: Span,
    ) -> ExprId {
        let field_types: Vec<(SymbolId, TypeId)> = self
            .lookup_struct(struct_sym)
            .map(|(sidx, sd)| {
                sd.fields
                    .iter()
                    .enumerate()
                    .map(|(fi, f)| {
                        let fty = if f.ty.is_dyn_trait() {
                            if let Some(bk) = self.table.struct_field_borrow(sidx, fi) {
                                TypeId::ref_of_elem(f.ty, bk)
                            } else {
                                f.ty
                            }
                        } else {
                            f.ty
                        };
                        (f.name, fty)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (provided, rb) = self.parse_struct_field_inits(Some(&field_types));
        build_ordered_struct_init(
            &mut self.table,
            struct_sym,
            expected,
            &provided,
            start_span,
            Span::new(start_span.start, rb.span.end),
        )
    }

    pub(super) fn parse_closure_expr(
        &mut self,
        start_span: Span,
        empty_pipes: bool,
        is_move: bool,
    ) -> ExprId {
        let expected_sig = self.expected_fn_sig.take();
        let outer_locals = self.collect_outer_scope_locals();
        let scope_snap = self.snapshot_scope();

        let mut params = Vec::new();
        if !empty_pipes {
            let mut param_idx = 0usize;
            while !self.is_eof() && self.peek().kind != TokenKind::Pipe {
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let (_, p_idx) = self.expect_idx(TokenKind::Ident, "closure parameter");
                let p_sym = self.intern_at(p_idx);
                let p_ty = if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    self.parse_elem_type_preserving_borrow()
                } else if let Some((ref exp_params, _)) = expected_sig {
                    exp_params.get(param_idx).copied().unwrap_or(TypeId::I32)
                } else {
                    TypeId::I32
                };
                self.register_closure_param_in_scope(p_sym, p_ty);
                params.push((p_sym, p_ty));
                param_idx += 1;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::Pipe, "`|`");
        }

        let explicit_return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            Some(self.parse_elem_type_preserving_borrow())
        } else {
            expected_sig
                .as_ref()
                .map(|(_, exp_ret)| *exp_ret)
                .filter(|ty| *ty != TypeId::UNKNOWN)
        };

        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let (mut body_stmts, end_pos) = if self.peek().kind == TokenKind::LBrace {
            let block_hook = self.parse_stmt_block;
            let (stmts, sp) = block_hook(self);
            (stmts, sp.end)
        } else {
            let body_e = self.parse_sub_expr(0);
            let e_sp = self.span_of(body_e);
            let mut stmts = std::mem::take(&mut self.pending_stmts);
            stmts.push((crate::core::pod_ast::StmtView::Return(body_e), e_sp));
            (stmts, e_sp.end)
        };
        if !self.pending_stmts.is_empty() {
            let mut extra = std::mem::take(&mut self.pending_stmts);
            extra.append(&mut body_stmts);
            body_stmts = extra;
        }
        self.pending_stmts = saved_pending;

        let return_ty =
            explicit_return_ty.unwrap_or_else(|| self.infer_closure_return_ty(&body_stmts));
        self.restore_scope(scope_snap);

        let cid = self.synth_counter;
        self.synth_counter += 1;
        let full_sp = Span::new(start_span.start, end_pos);
        let (binding, init_expr) = self.synthesize_closure(
            cid,
            params,
            return_ty,
            body_stmts,
            &outer_locals,
            is_move,
            full_sp,
        );
        self.last_closure_expr = Some((init_expr, binding));
        init_expr
    }

    pub(super) fn parse_vec_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        let close_kind = match self.advance().kind {
            TokenKind::LParen => TokenKind::RParen,
            TokenKind::LBrace => TokenKind::RBrace,
            _ => TokenKind::RBracket,
        };
        let new_callee = self.table.symbols.intern("Vec::new");
        let init_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: new_callee,
                list_start: 0,
                arg_count: 0,
            },
            kw_tok.span,
        );
        let mut elems = Vec::new();
        let mut repeat_spec: Option<(ExprId, ExprId)> = None;
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        if self.peek().kind != close_kind {
            let first = self.parse_sub_expr(0);
            if self.peek().kind == TokenKind::Semi {
                self.advance();
                self.expected_float_ty = None;
                self.expected_int_ty = None;
                repeat_spec = Some((first, self.parse_sub_expr(0)));
            } else {
                if self.expected_float_ty.is_none()
                    && self.resolve_expr_type(first) == Some(TypeId::F32)
                {
                    self.expected_float_ty = Some(TypeId::F32);
                }
                if self.expected_int_ty.is_none() {
                    self.expected_int_ty = self
                        .resolve_expr_type(first)
                        .filter(|&t| Self::is_64bit_int_ty(t));
                }
                elems.push(first);
                while self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == close_kind {
                        break;
                    }
                    let el = self.parse_sub_expr(0);
                    if self.expected_float_ty.is_none()
                        && self.resolve_expr_type(el) == Some(TypeId::F32)
                    {
                        self.expected_float_ty = Some(TypeId::F32);
                    }
                    if self.expected_int_ty.is_none() {
                        self.expected_int_ty = self
                            .resolve_expr_type(el)
                            .filter(|&t| Self::is_64bit_int_ty(t));
                    }
                    elems.push(el);
                }
            }
        }
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        let rb = self.expect(close_kind, "closing `vec!` delimiter");
        let full_sp = Span::new(kw_tok.span.start, rb.span.end);
        let elem_ty = if repeat_spec
            .is_some_and(|(v, _)| self.resolve_expr_type(v) == Some(TypeId::F32))
            || elems
                .iter()
                .any(|&v| self.resolve_expr_type(v) == Some(TypeId::F32))
        {
            for el in &mut elems {
                *el = self.retype_unsuffixed_float_to_f32(*el);
            }
            TypeId::F32
        } else if let Some(t64) = repeat_spec
            .and_then(|(v, _)| self.resolve_expr_type(v).filter(|&t| Self::is_64bit_int_ty(t)))
            .or_else(|| {
                elems
                    .iter()
                    .find_map(|&v| self.resolve_expr_type(v).filter(|&t| Self::is_64bit_int_ty(t)))
            })
        {
            for el in &mut elems {
                *el = self.retype_unsuffixed_int_to_64(*el, t64);
            }
            t64
        } else {
            repeat_spec
                .and_then(|(v, _)| self.resolve_elem_expr_type_preserving_borrow(v))
                .or_else(|| {
                    elems
                        .first()
                        .and_then(|&v| self.resolve_elem_expr_type_preserving_borrow(v))
                })
                .unwrap_or(TypeId::I32)
        };
        let vec_sym = self.fresh_synth_sym("vec_lit");
        self.vec_vars.insert(vec_sym, elem_ty);
        self.pending_stmts.push((
            StmtView::Let {
                name: vec_sym,
                mutable: true,
                ty: TypeId::vec_of(elem_ty),
                init: init_call,
            },
            full_sp,
        ));
        if let Some((val_e, cnt_e)) = repeat_spec {
            let (i_s, c_s, e_s) = (
                self.fresh_synth_sym("vr_i"),
                self.fresh_synth_sym("vr_c"),
                self.fresh_synth_sym("vr_e"),
            );
            let z = self.table.pod.push_expr(ExprView::IntLit(0), kw_tok.span);
            let push_st = emit_vec_push_stmt(&mut self.table, vec_sym, val_e, kw_tok.span);
            emit_for_range_loop(
                &mut self.table,
                i_s,
                c_s,
                e_s,
                z,
                cnt_e,
                false,
                vec![push_st],
                kw_tok.span,
                full_sp,
                &mut self.pending_stmts,
            );
        } else {
            for el in elems {
                let eff_el = if elem_ty.is_dyn_fat_ptr() {
                    self.coerce_expr_to_dyn(el, elem_ty, self.span_of(el))
                } else {
                    el
                };
                let st = emit_vec_push_stmt(&mut self.table, vec_sym, eff_el, kw_tok.span);
                self.pending_stmts.push(st);
            }
        }
        self.table.pod.push_expr(ExprView::Var(vec_sym), full_sp)
    }

    pub(in crate::syntax) fn resolve_scrutinee_concrete_enum(
        &self,
        scrutinee: ExprId,
        parsed_enum: SymbolId,
    ) -> SymbolId {
        let Some(ty) = self.resolve_expr_type(scrutinee) else {
            return parsed_enum;
        };
        let TypeKind::Enum(eidx) = ty.classify() else {
            return parsed_enum;
        };
        let Some(edef) = self.table.enums.get(eidx) else {
            return parsed_enum;
        };
        let scrut_sym = edef.name;
        if parsed_enum == SymbolId::NONE {
            return scrut_sym;
        }
        let parsed_name = self.table.symbols.resolve(parsed_enum);
        let scrut_name = self.table.symbols.resolve(scrut_sym);
        if (parsed_name == "Option"
            && (scrut_name == "Option" || scrut_name.starts_with("__Option_")))
            || (parsed_name == "Result"
                && (scrut_name == "Result" || scrut_name.starts_with("__Result_")))
            || (parsed_name == "Poll"
                && (scrut_name == "Poll" || scrut_name.starts_with("__Poll_")))
        {
            return scrut_sym;
        }
        parsed_enum
    }
}
