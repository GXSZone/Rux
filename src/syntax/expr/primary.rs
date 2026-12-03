//! Primary, path, borrow, struct-init, `match`, `if`, closure, and `vec!`
//! expression parsers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `generics`, `macro_exp::legacy_builtin`, `sugar`, `state`, `parser`, and `types`
//! (invoking Pratt recursion via `self.parse_expr_hook` to avoid cycles with `postfix`).

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{build_closure_items, collect_closure_free_vars};
use crate::syntax::lexer::{parse_f32_bits_from_lexeme, Token, TokenKind};
use crate::syntax::macro_exp::legacy_builtin::unescape_rust_str;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{
    build_ordered_struct_init, emit_for_range_loop, emit_vec_push_stmt, ensure_builtin_enum,
    normalize_std_path, resolve_prelude_variant,
};

impl<'a> PodParser<'a> {
    pub(super) fn parse_sub_expr(&mut self, min_prec: u8) -> ExprId {
        let hook = self.parse_expr_hook;
        hook(self, min_prec)
    }

    fn parse_brace_block_expr(&mut self) -> (ExprId, u32) {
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

    fn parse_match_expr(&mut self, kw_tok: Token) -> ExprId {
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
                    let pool_idx = self.table.cold.intern_int64(bits);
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
                    let pool_idx = self.table.cold.intern_float(bits);
                    self.table.pod.push_expr(
                        ExprView::FloatLit {
                            is_f64: false,
                            pool_idx,
                        },
                        tok.span,
                    )
                } else if suffix.is_none() && self.expected_float_ty == Some(TypeId::F32) {
                    let f32_bits = parse_f32_bits_from_lexeme(self.lex_at(tok_idx));
                    let pool_idx = self.table.cold.intern_float(f32_bits);
                    self.table.pod.push_expr(
                        ExprView::FloatLit {
                            is_f64: false,
                            pool_idx,
                        },
                        tok.span,
                    )
                } else {
                    let pool_idx = self.table.cold.intern_float(bits);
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
                self.parse_closure_expr(tok, tok.kind == TokenKind::PipePipe)
            }
            TokenKind::KwMove => {
                let is_or = self.peek().kind == TokenKind::PipePipe;
                let pipe_tok = self.advance();
                self.parse_closure_expr(pipe_tok, is_or)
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
            TokenKind::Ident | TokenKind::KwUnion => self.parse_ident_or_path_expr(tok, tok_idx),
            _ => self.table.pod.push_expr(ExprView::IntLit(0), tok.span),
        }
    }

    fn parse_array_literal_expr(&mut self, tok: Token) -> ExprId {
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

    fn parse_subslice_end_expr(
        &mut self,
        base_expr: ExprId,
        inclusive: bool,
        dd_span: Span,
    ) -> ExprId {
        if self.peek().kind == TokenKind::RBracket {
            self.table
                .pod
                .push_expr(ExprView::SliceLen(base_expr), dd_span)
        } else {
            let raw_end = self.parse_sub_expr(0);
            if inclusive {
                let one = self.table.pod.push_expr(ExprView::IntLit(1), dd_span);
                let esp = self.span_of(raw_end);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Add,
                        lhs: raw_end,
                        rhs: one,
                    },
                    Span::new(esp.start, dd_span.end.max(esp.end)),
                )
            } else {
                raw_end
            }
        }
    }

    pub(super) fn parse_bracket_range_or_index(
        &mut self,
        base_expr: ExprId,
        span_start: u32,
        lbr_span: Span,
    ) -> Result<ExprId, (ExprId, Token)> {
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        let res = self.parse_bracket_range_or_index_inner(base_expr, span_start, lbr_span);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        res
    }

    fn parse_bracket_range_or_index_inner(
        &mut self,
        base_expr: ExprId,
        span_start: u32,
        lbr_span: Span,
    ) -> Result<ExprId, (ExprId, Token)> {
        if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
            let dd = self.advance();
            let inclusive = dd.kind == TokenKind::DotDotEq;
            let start = self.table.pod.push_expr(ExprView::IntLit(0), lbr_span);
            let end = self.parse_subslice_end_expr(base_expr, inclusive, dd.span);
            let rb = self.expect(TokenKind::RBracket, "`]`");
            return Ok(self.table.pod.push_expr(
                ExprView::SubSlice {
                    base: base_expr,
                    start,
                    end,
                },
                Span::new(span_start, rb.span.end),
            ));
        }
        let first = self.parse_sub_expr(0);
        if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
            let dd = self.advance();
            let inclusive = dd.kind == TokenKind::DotDotEq;
            let end = self.parse_subslice_end_expr(base_expr, inclusive, dd.span);
            let rb = self.expect(TokenKind::RBracket, "`]`");
            return Ok(self.table.pod.push_expr(
                ExprView::SubSlice {
                    base: base_expr,
                    start: first,
                    end,
                },
                Span::new(span_start, rb.span.end),
            ));
        }
        let rb = self.expect(TokenKind::RBracket, "`]`");
        Err((first, rb))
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
        if kind == BorrowKind::Shared
            && (self.peek().kind != TokenKind::Ident
                || matches!(self.peek_n(1).kind, TokenKind::ColonColon | TokenKind::LParen))
        {
            return self.parse_sub_expr(11);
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
        let pfx = if base_enum == "Option" {
            "__Option_"
        } else {
            "__Result_"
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
                    } else if variant == "Ok" {
                        self.ensure_result_enum(pty, TypeId::I32)
                    } else {
                        self.ensure_result_enum(TypeId::I32, pty)
                    };
                    return self.table.enums[eidx].name;
                }
            }
        }
        let eidx = ensure_builtin_enum(&mut self.table, base_enum);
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
        if raw_ident == "format"
            && self.peek().kind == TokenKind::Bang
            && self.peek_n(1).kind == TokenKind::LParen
        {
            return self.parse_format_macro_expr(tok);
        }
        if raw_ident == "vec"
            && self.peek().kind == TokenKind::Bang
            && self.peek_n(1).kind == TokenKind::LBracket
        {
            return self.parse_vec_macro_expr(tok);
        }
        if let Some(lowered) = self.try_lower_atomic_unqualified(&raw_ident, tok.span) {
            return lowered;
        }
        let mut resolved_ident: String = if raw_ident == "Self" {
            self.current_impl
                .as_ref()
                .map(|(_, _, n)| n.clone())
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
                if exp.starts_with(&pfx) {
                    resolved_ident = exp.clone();
                }
            }
        } else if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            explicit_targs = self.parse_angle_type_args();
        }
        let mut sym = self.table.symbols.intern(&resolved_ident);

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

            if final_segs.len() == 2 {
                if matches!(final_segs[0].as_str(), "Option" | "Result") {
                    let base_str = final_segs[0].clone();
                    let var_str = final_segs[1].clone();
                    let sub_sym = self.table.symbols.intern(&var_str);
                    let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), last_end)
                    };
                    let enum_sym =
                        self.resolve_contextual_prelude_enum(&base_str, &var_str, &payloads);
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
                if let Some((_, ed)) = self.lookup_enum_by_name(&final_segs[0]) {
                    let enum_sym = ed.name;
                    let sub_sym = self.table.symbols.intern(&final_segs[1]);
                    let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), last_end)
                    };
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
            }

            let joined_raw = final_segs.join("::");
            let expanded = if final_segs.len() >= 2 {
                if let Some(prefix_alias) = self.use_aliases.get(&final_segs[0]) {
                    format!("{}::{}", prefix_alias, final_segs[1..].join("::"))
                } else {
                    joined_raw
                }
            } else {
                joined_raw
            };
            let joined = normalize_std_path(&expanded, &self.std_fn_aliases);
            self.ensure_builtin_call_result_enums(&joined);
            if let Some(lowered) =
                self.try_lower_atomic_path_expr(&joined, &explicit_targs, tok.span, last_end)
            {
                return lowered;
            }
            if self.peek().kind == TokenKind::LParen {
                let mut expected_params = self.lookup_fn_param_types(&joined, false);
                if expected_params.is_empty() {
                    expected_params = self.expected_params_for_intrinsic(&joined, &explicit_targs);
                }
                let (args, end_p) = self.parse_paren_args_with_expected(&expected_params);
                let call_sp = Span::new(tok.span.start, end_p);
                if let Some(intrinsic) =
                    self.try_lower_intrinsic_call(&joined, &explicit_targs, &args, call_sp)
                {
                    return intrinsic;
                }
                let final_name = self
                    .try_monomorphize_fn_call(&joined, &explicit_targs, &args)
                    .unwrap_or(joined);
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
            let qual_sym = self.table.symbols.intern(&joined);
            if self.peek().kind == TokenKind::LBrace {
                if let Some((_, def)) = self.lookup_struct_by_name(&joined) {
                    let struct_sym = def.name;
                    let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                    return self.parse_struct_init_body(struct_sym, &expected, tok.span);
                }
                if let Some((uidx, udef)) = self.lookup_union_by_name(&joined) {
                    let union_sym = udef.name;
                    return self.parse_union_init_body(uidx, union_sym, tok.span);
                }
            }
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
            let expected_params = if self.closure_vars.contains_key(&sym) {
                Vec::new()
            } else {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                let norm = normalize_std_path(&target_name, &self.std_fn_aliases);
                let mut params = self.lookup_fn_param_types(&norm, false);
                if params.is_empty() {
                    params = self.expected_params_for_intrinsic(&target_name, &explicit_targs);
                }
                params
            };
            let (mut args, end_p) = self.parse_paren_args_with_expected(&expected_params);
            let call_sp = Span::new(tok.span.start, end_p);
            if !self.closure_vars.contains_key(&sym) {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                if let Some(intrinsic) =
                    self.try_lower_intrinsic_call(&target_name, &explicit_targs, &args, call_sp)
                {
                    return intrinsic;
                }
            }
            let callee_sym = if let Some(cbind) = self.closure_vars.get(&sym).cloned() {
                if cbind.env_struct_idx.is_some() {
                    let recv = self.table.pod.push_expr(ExprView::Var(sym), tok.span);
                    args.insert(0, recv);
                }
                self.table.symbols.intern(&cbind.fn_name)
            } else {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                let mono_name = self
                    .try_monomorphize_fn_call(&target_name, &explicit_targs, &args)
                    .unwrap_or(target_name);
                let norm_callee = normalize_std_path(&mono_name, &self.std_fn_aliases);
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
            if self.lookup_struct_by_name(&resolved_ident).is_none()
                && self.generic_templates.contains_key(&resolved_ident)
            {
                let (provided, rb) = self.parse_struct_field_inits(None);
                let param_cnt = self
                    .generic_templates
                    .get(&resolved_ident)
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
                if let Some(mangled) = self.ensure_monomorphized(&resolved_ident, &inferred_args) {
                    sym = self.table.symbols.intern(&mangled);
                }
                if let Some((_, def)) = self.lookup_struct(sym) {
                    let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                    return build_ordered_struct_init(
                        &mut self.table,
                        sym,
                        &expected,
                        &provided,
                        tok.span,
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
            } else if let Some((_, def)) = self.lookup_struct_by_name(&resolved_ident) {
                let struct_sym = def.name;
                let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                return self.parse_struct_init_body(struct_sym, &expected, tok.span);
            } else if let Some((uidx, udef)) = self.lookup_union_by_name(&resolved_ident) {
                let union_sym = udef.name;
                return self.parse_union_init_body(uidx, union_sym, tok.span);
            }
        }

        if let Some(&(bits, cty)) = self.const_int64_values.get(&sym) {
            return self.push_int64_expr(bits, cty, tok.span);
        }
        if let Some(&cval) = self.const_values.get(&sym) {
            return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
        }
        if !self.mod_stack.is_empty() {
            let qual_sym = self.table.symbols.intern(&self.qualify_in_mod(&resolved_ident));
            if let Some(&(bits, cty)) = self.const_int64_values.get(&qual_sym) {
                return self.push_int64_expr(bits, cty, tok.span);
            }
            if let Some(&cval) = self.const_values.get(&qual_sym) {
                return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
            }
        }
        self.table.pod.push_expr(ExprView::Var(sym), tok.span)
    }

    fn parse_struct_init_body(
        &mut self,
        struct_sym: SymbolId,
        expected: &[SymbolId],
        start_span: Span,
    ) -> ExprId {
        let field_types: Vec<(SymbolId, TypeId)> = self
            .lookup_struct(struct_sym)
            .map(|(_, sd)| sd.fields.iter().map(|f| (f.name, f.ty)).collect())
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
        self.table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == fn_name)
            .map(|f| f.params.iter().skip(skip).map(|&(_, ty)| ty).collect())
            .unwrap_or_default()
    }

    fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (parsed_enum_name, variant_name, bindings, binding_count, mut_mask, ref_mask) =
                self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let prev_exp_float = self.expected_float_ty;
            let prev_exp_int = self.expected_int_ty;
            self.expected_float_ty = None;
            self.expected_int_ty = None;
            let scrutinee = self.parse_sub_expr(0);
            self.expected_float_ty = prev_exp_float;
            self.expected_int_ty = prev_exp_int;
            let enum_name = self.resolve_scrutinee_concrete_enum(scrutinee, parsed_enum_name);
            let bind_infos =
                self.infer_arm_binding_types(scrutinee, enum_name, variant_name, binding_count as usize);
            let mut saved_bind = Vec::new();
            for bi in 0..(binding_count as usize).min(bindings.len()) {
                if bindings[bi] != SymbolId::NONE {
                    let (bind_ty, is_bor_payload) = bind_infos
                        .get(bi)
                        .copied()
                        .unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                    let bind_borrowed =
                        (is_bor_payload || is_ref_bind) && !self.is_copy_type_syntax(bind_ty);
                    saved_bind.push(self.save_and_bind_iter_var_borrowed(
                        bindings[bi],
                        bind_ty,
                        bind_borrowed,
                    ));
                }
            }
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
            let arms = [
                MatchArm {
                    enum_name,
                    variant_name,
                    is_wildcard: false,
                    bindings,
                    binding_count,
                    body: then_expr,
                    span: Span::new(pat_start, rb_then_end),
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 8],
                    binding_count: 0,
                    body: else_expr,
                    span: Span::new(rb_then_end, end_pos),
                },
            ];
            let (arm_start, arm_count) = self
                .table
                .pod
                .push_match_arms_with_muts_and_refs(&arms, &[mut_mask, 0], &[ref_mask, 0]);
            let match_eid = self.table.pod.push_expr(
                ExprView::Match {
                    scrutinee,
                    arm_start,
                    arm_count,
                },
                Span::new(kw_tok.span.start, end_pos),
            );
            self.record_match_hint_from_arm_types(match_eid, &[(then_expr, then_ty), (else_expr, else_ty)]);
            return match_eid;
        }
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        let cond = self.parse_sub_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expect(TokenKind::LBrace, "`{`");
        let then_expr = self.parse_sub_expr(0);
        let rb_then = self.expect(TokenKind::RBrace, "`}`");
        let mut else_expr = ExprId::NONE;
        let mut has_else = false;
        let mut end_pos = rb_then.span.end;
        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                let next_kw = self.advance();
                else_expr = self.parse_if_expr(next_kw);
                has_else = true;
                end_pos = self.span_of(else_expr).end;
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                else_expr = self.parse_sub_expr(0);
                has_else = true;
                end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
            }
        }
        self.table.pod.push_expr(
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            },
            Span::new(kw_tok.span.start, end_pos),
        )
    }

    fn parse_closure_expr(&mut self, start_tok: Token, empty_pipes: bool) -> ExprId {
        let mut params = Vec::new();
        let mut newly_added_params = Vec::new();
        if !empty_pipes {
            while !self.is_eof() && self.peek().kind != TokenKind::Pipe {
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let (_, p_idx) = self.expect_idx(TokenKind::Ident, "closure parameter");
                let p_sym = self.intern_at(p_idx);
                let p_ty = if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    self.parse_type()
                } else {
                    TypeId::I32
                };
                if self.scoped_scalars.insert(p_sym) {
                    newly_added_params.push(p_sym);
                }
                params.push((p_sym, p_ty));
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::Pipe, "`|`");
        }
        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            self.parse_type()
        } else {
            TypeId::I32
        };

        let (body_stmts, end_pos) = if self.peek().kind == TokenKind::LBrace {
            let block_hook = self.parse_stmt_block;
            let (stmts, sp) = block_hook(self);
            (stmts, sp.end)
        } else {
            let body_e = self.parse_sub_expr(0);
            let e_sp = self.span_of(body_e);
            (vec![(crate::core::pod_ast::StmtView::Return(body_e), e_sp)], e_sp.end)
        };
        for p in newly_added_params {
            self.scoped_scalars.remove(&p);
        }

        let free_vars = collect_closure_free_vars(
            &self.table,
            &body_stmts,
            &params,
            &self.scoped_scalars,
        );
        let cid = self.synth_counter;
        self.synth_counter += 1;
        let full_sp = Span::new(start_tok.span.start, end_pos);
        let (binding, init_expr) = build_closure_items(
            &mut self.table,
            cid,
            params,
            return_ty,
            body_stmts,
            free_vars,
            full_sp,
        );
        self.last_closure_expr = Some((init_expr, binding));
        init_expr
    }

    fn parse_vec_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        self.advance(); // `[`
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
        if self.peek().kind != TokenKind::RBracket {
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
                    if self.peek().kind == TokenKind::RBracket {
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
        let rb = self.expect(TokenKind::RBracket, "`]`");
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
                let st = emit_vec_push_stmt(&mut self.table, vec_sym, el, kw_tok.span);
                self.pending_stmts.push(st);
            }
        }
        self.table.pod.push_expr(ExprView::Var(vec_sym), full_sp)
    }
}
