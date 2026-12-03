//! Statement parser (`let`, `for`, `while`, `if`, `loop`, `return`, `const`)
//! for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `macro_exp`,
//! `sugar`, `state`, `parser`, `types`, `expr`, and `lvalue` (never referencing `items` upward).

mod lvalue;

use crate::core::pod_ast::{ConstDef, ExprView, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::expr::iter_fuse::{
    emit_for_collection_loop, emit_for_hashmap_loop, emit_for_iter_stages_loop, ForHashMapLoopSpec,
    ForIterChainSpec, IterSourceKind, IterStage,
};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macro_exp::legacy_builtin::{eval_const_expr, eval_const_expr64};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_vec_push_stmt, emit_while_let_loop};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "constant name");
        let short_sym = self.intern_at(name_idx);
        let qual_name = self.qualify_in_mod(self.lex_at(name_idx));
        let qual_sym = self.table.symbols.intern(&qual_name);
        let mut const_ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            const_ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let prev_exp_int = self.expected_int_ty;
        self.expected_int_ty = Self::is_64bit_int_ty(const_ty).then_some(const_ty);
        let expr = self.parse_expr(0);
        self.expected_int_ty = prev_exp_int;
        let semi = self.expect(TokenKind::Semi, "`;`");
        if Self::is_64bit_int_ty(const_ty) {
            let bits = eval_const_expr64(
                &self.table,
                &self.const_values,
                &self.const_int64_values,
                expr,
            );
            self.const_int64_values.insert(short_sym, (bits, const_ty));
            self.const_int64_values.insert(qual_sym, (bits, const_ty));
            self.table.constants.push(ConstDef {
                name: qual_sym,
                value: bits as i32,
                span: Span::new(kw.span.start, semi.span.end),
            });
            return;
        }
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(short_sym, val);
        self.const_values.insert(qual_sym, val);
        self.table.constants.push(ConstDef {
            name: qual_sym,
            value: val,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    pub(in crate::syntax) fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
        match self.peek().kind {
            TokenKind::Semi => {
                self.advance();
            }
            TokenKind::LBrace => {
                let (items, blk_span) = self.parse_stmt_vec();
                let then_len = items.len() as u16;
                let (then_start, _) = self.table.pod.push_stmts(&items);
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), blk_span);
                out.push((
                    StmtView::IfStmt {
                        cond,
                        then_start,
                        then_len,
                        else_len: 0,
                    },
                    blk_span,
                ));
            }
            TokenKind::KwPrint | TokenKind::KwPrintln => {
                let kw = self.advance();
                let newline = kw.kind == TokenKind::KwPrintln;
                self.expand_print_macro(kw, newline, out);
            }
            TokenKind::KwLoop => {
                let kw = self.advance();
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), kw.span);
                let (items, blk_span) = self.parse_stmt_vec();
                let (body_start, body_len) = self.table.pod.push_stmts(&items);
                out.push((
                    StmtView::While {
                        cond,
                        body_start,
                        body_len,
                    },
                    Span::new(kw.span.start, blk_span.end),
                ));
            }
            TokenKind::KwFor => self.parse_for_stmt(out),
            TokenKind::KwWhile => self.parse_while_stmt(out),
            TokenKind::KwIf => self.parse_if_stmt(out),
            TokenKind::KwLet => self.parse_let_stmt(out),
            TokenKind::KwBreak => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Break, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwContinue => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Continue, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwReturn => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::Semi {
                    let semi = self.advance();
                    let zero = self.table.pod.push_expr(ExprView::IntLit(0), kw.span);
                    out.push((
                        StmtView::Return(zero),
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }
                let prev_exp_float = self.expected_float_ty;
                let prev_exp_int = self.expected_int_ty;
                let prev_exp_ptr = self.expected_ptr_ty;
                let prev_exp_atomic = self.expected_atomic_ty;
                let prev_exp_transmute = self.expected_transmute_ty;
                self.expected_float_ty = if self.current_return_ty == TypeId::F32 {
                    Some(TypeId::F32)
                } else {
                    None
                };
                self.expected_int_ty = Self::is_64bit_int_ty(self.current_return_ty)
                    .then_some(self.current_return_ty);
                self.expected_ptr_ty = self
                    .current_return_ty
                    .is_raw_ptr()
                    .then_some(self.current_return_ty);
                self.expected_atomic_ty = self
                    .current_return_ty
                    .atomic_info()
                    .is_some()
                    .then_some(self.current_return_ty);
                self.expected_transmute_ty = (self.current_return_ty != TypeId::UNKNOWN
                    && self.current_return_ty != TypeId::UNIT)
                    .then_some(self.current_return_ty);
                let val = self.parse_expr(0);
                self.expected_float_ty = prev_exp_float;
                self.expected_int_ty = prev_exp_int;
                self.expected_ptr_ty = prev_exp_ptr;
                self.expected_atomic_ty = prev_exp_atomic;
                self.expected_transmute_ty = prev_exp_transmute;
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.extend(self.pending_stmts.drain(..));
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, semi.span.end),
                ));
            }
            TokenKind::Star => self.parse_deref_assign_stmt(out),
            TokenKind::LParen => self.parse_paren_lvalue_or_expr_stmt(out),
            TokenKind::Ident | TokenKind::KwUnion => self.parse_ident_stmt(out),
            _ => self.parse_tail_or_expr_stmt(out),
        }
    }

    fn parse_for_pattern_ident(&mut self) -> (SymbolId, Span) {
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        let (tok, tok_idx) = self.expect_idx(TokenKind::Ident, "loop variable");
        let sym = if self.lex_at(tok_idx) == "_" {
            SymbolId::NONE
        } else {
            self.intern_at(tok_idx)
        };
        (sym, tok.span)
    }

    fn parse_for_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        let (tuple_pat, single_sym, var_span) = if self.peek().kind == TokenKind::LParen {
            let lp = self.advance();
            let (a_sym, _) = self.parse_for_pattern_ident();
            self.expect(TokenKind::Comma, "`,`");
            let (b_sym, _) = self.parse_for_pattern_ident();
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
            let rp = self.expect(TokenKind::RParen, "`)`");
            (Some((a_sym, b_sym)), b_sym, Span::new(lp.span.start, rp.span.end))
        } else {
            let (v_sym, v_sp) = self.parse_for_pattern_ident();
            let eff = if v_sym == SymbolId::NONE {
                self.fresh_synth_sym("for_unused")
            } else {
                v_sym
            };
            (None, eff, v_sp)
        };
        self.expect(TokenKind::KwIn, "`in`");

        let prev_allow_for = self.allow_for_iter;
        self.allow_for_iter = true;
        self.pending_for_iter = None;
        let start_or_coll = self.parse_expr(0);
        self.allow_for_iter = prev_allow_for;
        out.extend(self.pending_stmts.drain(..));

        if let Some(chain) = self.pending_for_iter.take() {
            if self.peek().kind == TokenKind::LBrace {
                let mut stages: Vec<IterStage> = chain
                    .stages_raw
                    .iter()
                    .map(|&(tag, sym, ex, ty)| match tag {
                        0 => IterStage::Copied,
                        1 => IterStage::Enumerate { idx_sym: sym },
                        2 => IterStage::Filter {
                            elem_sym: sym,
                            pred_expr: ex,
                        },
                        4 => IterStage::BindEnumIdx { idx_sym: sym },
                        _ => IterStage::Map {
                            elem_sym: sym,
                            map_expr: ex,
                            out_ty: ty,
                        },
                    })
                    .collect();

                let (opt_idx_sym, bind_sym) = match tuple_pat {
                    Some((a_sym, b_sym)) => (
                        (a_sym != SymbolId::NONE).then_some(a_sym),
                        if b_sym == SymbolId::NONE {
                            self.fresh_synth_sym("for_unused")
                        } else {
                            b_sym
                        },
                    ),
                    None => (None, single_sym),
                };

                let bind_borrowed =
                    !chain.is_slice && !self.is_copy_type_syntax(chain.elem_ty);
                let mut saved = vec![self.save_and_bind_iter_var_borrowed(
                    bind_sym,
                    chain.elem_ty,
                    bind_borrowed,
                )];
                if let Some(user_idx) = opt_idx_sym {
                    if chain.enum_idx_sym.is_some() {
                        stages.push(IterStage::BindEnumIdx { idx_sym: user_idx });
                    }
                    saved.push(self.save_and_bind_iter_var(user_idx, TypeId::I32));
                }

                let (user_body, blk_span) = self.parse_stmt_vec();
                self.restore_iter_var_bindings(saved);

                let source_kind = if chain.is_slice {
                    IterSourceKind::Slice
                } else if let Some(arr_len) = chain.array_len {
                    IterSourceKind::Array(chain.elem_ty, arr_len)
                } else if let Some(TypeKind::Vec(et)) =
                    self.resolve_expr_type(chain.coll_expr).map(|t| t.classify())
                {
                    IterSourceKind::Vec(et)
                } else {
                    IterSourceKind::Vec(chain.elem_ty)
                };

                let coll_sym = match self.table.pod.expr_node(chain.coll_expr).map(|(v, _)| v) {
                    Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
                    _ => {
                        let tmp = self.fresh_synth_sym("for_src");
                        let cty = match source_kind {
                            IterSourceKind::Slice => TypeId::BYTES,
                            IterSourceKind::Vec(et) => TypeId::vec_of(et),
                            IterSourceKind::Array(elem_ty, n) => TypeId::array_of(elem_ty, n),
                        };
                        out.push((
                            StmtView::Let {
                                name: tmp,
                                mutable: false,
                                ty: cty,
                                init: chain.coll_expr,
                            },
                            var_span,
                        ));
                        tmp
                    }
                };

                let idx_sym = self.fresh_synth_sym("for_idx");
                let cur_sym = self.fresh_synth_sym("for_cur");
                let end_sym = self.fresh_synth_sym("for_end");
                let item_sym = self.fresh_synth_sym("for_item");
                emit_for_iter_stages_loop(
                    &mut self.table,
                    ForIterChainSpec {
                        coll_sym,
                        source_kind,
                        idx_sym,
                        cur_sym,
                        end_sym,
                        item_sym,
                        bind_sym,
                        stages,
                        user_body,
                        var_span,
                        full_span: Span::new(kw.span.start, blk_span.end),
                    },
                    out,
                );
                return;
            }
        }

        if self.peek().kind == TokenKind::LBrace && self.is_map_expr(start_or_coll) {
            let (key_ty, val_ty) = match self.resolve_expr_type(start_or_coll).map(|t| t.classify()) {
                Some(TypeKind::Map(k, v)) => (k, v),
                _ => (TypeId::I32, TypeId::I32),
            };
            let map_sym = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
                Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
                _ => {
                    let tmp = self.fresh_synth_sym("for_map");
                    out.push((
                        StmtView::Let {
                            name: tmp,
                            mutable: false,
                            ty: TypeId::map_of(key_ty, val_ty),
                            init: start_or_coll,
                        },
                        var_span,
                    ));
                    tmp
                }
            };
            let (k_sym, v_sym) = match tuple_pat {
                Some((k, v)) => (k, v),
                None => (single_sym, SymbolId::NONE),
            };
            let mut saved = Vec::new();
            if k_sym != SymbolId::NONE {
                let k_borrowed = !self.is_copy_type_syntax(key_ty);
                saved.push(self.save_and_bind_iter_var_borrowed(k_sym, key_ty, k_borrowed));
            }
            if v_sym != SymbolId::NONE {
                let v_borrowed = !self.is_copy_type_syntax(val_ty);
                saved.push(self.save_and_bind_iter_var_borrowed(v_sym, val_ty, v_borrowed));
            }
            let (user_body, blk_span) = self.parse_stmt_vec();
            self.restore_iter_var_bindings(saved);
            let cur_sym = self.fresh_synth_sym("hm_cur");
            let cap_sym = self.fresh_synth_sym("hm_cap");
            let slot_idx_sym = self.fresh_synth_sym("hm_slot");
            emit_for_hashmap_loop(
                &mut self.table,
                ForHashMapLoopSpec {
                    map_sym,
                    cur_sym,
                    cap_sym,
                    slot_idx_sym,
                    k_sym,
                    v_sym,
                    key_ty,
                    val_ty,
                    user_body,
                    var_span,
                    full_span: Span::new(kw.span.start, blk_span.end),
                },
                out,
            );
            return;
        }

        if self.peek().kind == TokenKind::LBrace {
            let var_sym = single_sym;
            let coll_sym = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
                Some(ExprView::Borrow { target, .. } | ExprView::Var(target)) => target,
                _ => {
                    let tmp = self.fresh_synth_sym("for_coll");
                    let cty = self
                        .resolve_expr_type(start_or_coll)
                        .unwrap_or(TypeId::VEC_I32);
                    out.push((
                        StmtView::Let {
                            name: tmp,
                            mutable: false,
                            ty: cty,
                            init: start_or_coll,
                        },
                        var_span,
                    ));
                    tmp
                }
            };
            let idx_sym = self.fresh_synth_sym("for_idx");
            let cur_sym = self.fresh_synth_sym("for_cur");
            let end_sym = self.fresh_synth_sym("for_end");
            let is_slice = self.slice_vars.contains(&coll_sym) || self.is_slice_expr(start_or_coll);
            let arr_info = if is_slice {
                None
            } else {
                self.array_vars
                    .get(&coll_sym)
                    .map(|&n| (TypeId::I32, n))
                    .or_else(|| {
                        self.scalar_var_types
                            .get(&coll_sym)
                            .and_then(|t| match t.classify() {
                                TypeKind::Array(elem, n) => Some((elem, n as u32)),
                                TypeKind::ArrayI32(n) => Some((TypeId::I32, n as u32)),
                                _ => None,
                            })
                    })
                    .or_else(|| self.is_array_expr(start_or_coll))
            };
            let elem_ty = if is_slice {
                TypeId::I32
            } else if let Some((ety, _)) = arr_info {
                ety
            } else {
                self.vec_vars
                    .get(&coll_sym)
                    .copied()
                    .or_else(|| match self.resolve_expr_type(start_or_coll)?.classify() {
                        TypeKind::Vec(et) => Some(et),
                        _ => None,
                    })
                    .unwrap_or(TypeId::I32)
            };
            let source_kind = if is_slice {
                IterSourceKind::Slice
            } else if let Some((_, n)) = arr_info {
                IterSourceKind::Array(elem_ty, n)
            } else {
                IterSourceKind::Vec(elem_ty)
            };
            let var_borrowed = !is_slice && !self.is_copy_type_syntax(elem_ty);
            let saved = vec![self.save_and_bind_iter_var_borrowed(var_sym, elem_ty, var_borrowed)];
            let (user_body, blk_span) = self.parse_stmt_vec();
            self.restore_iter_var_bindings(saved);
            emit_for_collection_loop(
                &mut self.table,
                coll_sym,
                source_kind,
                var_sym,
                idx_sym,
                cur_sym,
                end_sym,
                user_body,
                var_span,
                Span::new(kw.span.start, blk_span.end),
                out,
            );
            return;
        }

        let inclusive = if self.peek().kind == TokenKind::DotDotEq {
            self.advance();
            true
        } else {
            self.expect(TokenKind::DotDot, "`..`");
            false
        };
        let end_expr = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        let cur_sym = self.fresh_synth_sym("for_cur");
        let end_sym = self.fresh_synth_sym("for_end");
        let (user_body, blk_span) = self.parse_stmt_vec();
        emit_for_range_loop(
            &mut self.table,
            single_sym,
            cur_sym,
            end_sym,
            start_or_coll,
            end_expr,
            inclusive,
            user_body,
            var_span,
            Span::new(kw.span.start, blk_span.end),
            out,
        );
    }

    fn parse_while_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (parsed_enum_sym, var_sym, binds, b_cnt, mut_mask, ref_mask) =
                self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let saved_pending = std::mem::take(&mut self.pending_stmts);
            let scrut_expr = self.parse_expr(0);
            let scrut_pending = std::mem::replace(&mut self.pending_stmts, saved_pending);
            let enum_sym = self.resolve_scrutinee_concrete_enum(scrut_expr, parsed_enum_sym);
            let bind_infos =
                self.infer_arm_binding_types(scrut_expr, enum_sym, var_sym, b_cnt as usize);
            let mut saved = Vec::new();
            for bi in 0..(b_cnt as usize).min(binds.len()) {
                if binds[bi] != SymbolId::NONE {
                    let (pty, is_bor) = bind_infos.get(bi).copied().unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                    let bor = (is_bor || is_ref_bind) && !self.is_copy_type_syntax(pty);
                    saved.push(self.save_and_bind_iter_var_borrowed(binds[bi], pty, bor));
                }
            }
            let saved_scope = self.save_lexical_scope();
            let (user_body, blk_span) = self.parse_stmt_vec();
            self.restore_lexical_scope(saved_scope);
            self.restore_iter_var_bindings(saved);
            let cont_sym = self.fresh_synth_sym("wlet_cont");
            let pat_span = Span::new(pat_start, blk_span.end);
            emit_while_let_loop(
                &mut self.table,
                cont_sym,
                scrut_pending,
                scrut_expr,
                enum_sym,
                var_sym,
                binds,
                b_cnt,
                mut_mask,
                ref_mask,
                user_body,
                pat_span,
                kw.span,
                Span::new(kw.span.start, blk_span.end),
                out,
            );
            return;
        }
        let cond = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        let (items, blk_span) = self.parse_stmt_vec();
        let (body_start, body_len) = self.table.pod.push_stmts(&items);
        out.push((
            StmtView::While {
                cond,
                body_start,
                body_len,
            },
            Span::new(kw.span.start, blk_span.end),
        ));
    }

    fn stmts_to_block_expr(&mut self, stmts: Vec<(StmtView, Span)>, sp: Span) -> ExprId {
        if stmts.is_empty() {
            return self.table.pod.push_expr(ExprView::IntLit(0), sp);
        }
        if stmts.len() == 1 {
            if let StmtView::Expr(e) = stmts[0].0 {
                if matches!(
                    self.table.pod.expr_node(e).map(|(v, _)| v),
                    Some(ExprView::Match { .. })
                ) {
                    return e;
                }
            }
        }
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
        self.table.pod.push_expr(
            ExprView::Block {
                stmt_start,
                stmt_len: stmt_len as u16,
                tail: ExprId::NONE,
            },
            sp,
        )
    }

    fn parse_if_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (parsed_enum_sym, var_sym, binds, b_cnt, mut_mask, ref_mask) =
                self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let scrut_expr = self.parse_expr(0);
            out.extend(self.pending_stmts.drain(..));
            let enum_sym = self.resolve_scrutinee_concrete_enum(scrut_expr, parsed_enum_sym);
            let bind_infos =
                self.infer_arm_binding_types(scrut_expr, enum_sym, var_sym, b_cnt as usize);
            let mut saved_if_bind = Vec::new();
            for bi in 0..(b_cnt as usize).min(binds.len()) {
                if binds[bi] != SymbolId::NONE {
                    let (pat_ty, is_bor) = bind_infos.get(bi).copied().unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                    let bor = (is_bor || is_ref_bind) && !self.is_copy_type_syntax(pat_ty);
                    saved_if_bind.push(self.save_and_bind_iter_var_borrowed(binds[bi], pat_ty, bor));
                }
            }
            let saved_scope = self.save_lexical_scope();
            let (then_items, then_span) = self.parse_stmt_vec();
            self.restore_lexical_scope(saved_scope);
            self.restore_iter_var_bindings(saved_if_bind);
            let then_body = self.stmts_to_block_expr(then_items, then_span);
            let mut end_pos = then_span.end;
            let else_body = if self.peek().kind == TokenKind::KwElse {
                self.advance();
                let saved_else = self.save_lexical_scope();
                let (else_items, else_span) = if self.peek().kind == TokenKind::KwIf {
                    let mut nested = Vec::new();
                    self.parse_stmt_into(&mut nested);
                    let sp_end = nested.last().map(|x| x.1.end).unwrap_or(then_span.end);
                    (nested, Span::new(kw.span.start, sp_end))
                } else {
                    self.parse_stmt_vec()
                };
                self.restore_lexical_scope(saved_else);
                end_pos = else_span.end;
                self.stmts_to_block_expr(else_items, else_span)
            } else {
                self.table.pod.push_expr(ExprView::IntLit(0), then_span)
            };
            let arms = [
                MatchArm {
                    enum_name: enum_sym,
                    variant_name: var_sym,
                    is_wildcard: false,
                    bindings: binds,
                    binding_count: b_cnt,
                    body: then_body,
                    span: Span::new(pat_start, then_span.end),
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 8],
                    binding_count: 0,
                    body: else_body,
                    span: Span::new(then_span.start, end_pos),
                },
            ];
            let (arm_start, arm_count) = self
                .table
                .pod
                .push_match_arms_with_muts_and_refs(&arms, &[mut_mask, 0], &[ref_mask, 0]);
            let full_sp = Span::new(kw.span.start, end_pos);
            let match_e = self.table.pod.push_expr(
                ExprView::Match {
                    scrutinee: scrut_expr,
                    arm_start,
                    arm_count,
                },
                full_sp,
            );
            out.push((StmtView::Expr(match_e), full_sp));
            return;
        }
        let cond = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        let (mut then_items, then_span) = self.parse_stmt_vec();
        let then_len = then_items.len() as u16;
        let mut else_len = 0u16;
        let mut end_pos = then_span.end;
        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            let (else_items, else_span) = if self.peek().kind == TokenKind::KwIf {
                let mut nested = Vec::new();
                self.parse_stmt_into(&mut nested);
                let sp_end = nested.last().map(|x| x.1.end).unwrap_or(then_span.end);
                (nested, Span::new(kw.span.start, sp_end))
            } else {
                self.parse_stmt_vec()
            };
            else_len = else_items.len() as u16;
            end_pos = else_span.end;
            then_items.extend(else_items);
        }
        let (then_start, _) = self.table.pod.push_stmts(&then_items);
        out.push((
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            },
            Span::new(kw.span.start, end_pos),
        ));
    }

    fn parse_tuple_binding_ident(&mut self) -> (bool, SymbolId) {
        let m = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            true
        } else {
            false
        };
        let (_, t_idx) = self.expect_idx(TokenKind::Ident, "tuple binding variable");
        let s = if self.lex_at(t_idx) == "_" {
            SymbolId::NONE
        } else {
            self.intern_at(t_idx)
        };
        (m, s)
    }

    fn parse_tuple_let_stmt(&mut self, kw: Token, out: &mut Vec<(StmtView, Span)>) {
        self.advance(); // `(`
        let (mut_a, sym_a) = self.parse_tuple_binding_ident();
        self.expect(TokenKind::Comma, "`,`");
        let (mut_b, sym_b) = self.parse_tuple_binding_ident();
        if self.peek().kind == TokenKind::Comma {
            self.advance();
        }
        self.expect(TokenKind::RParen, "`)`");

        let mut ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let init = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        let semi = self.expect(TokenKind::Semi, "`;`");

        let sidx_opt = match ty.classify() {
            TypeKind::Struct(s) => Some(s),
            _ => self.infer_expr_struct_idx(init),
        };
        let (tup_ty, f0_ty, f1_ty) = if let Some(sidx) = sidx_opt {
            let f0 = self
                .table
                .structs
                .get(sidx)
                .and_then(|d| d.fields.first())
                .map(|f| f.ty)
                .unwrap_or(TypeId::I32);
            let f1 = self
                .table
                .structs
                .get(sidx)
                .and_then(|d| d.fields.get(1))
                .map(|f| f.ty)
                .unwrap_or(TypeId::I32);
            (TypeId::struct_type(sidx as u32), f0, f1)
        } else {
            (ty, TypeId::I32, TypeId::I32)
        };

        let tup_sym = self.fresh_synth_sym("tup");
        if let TypeKind::Struct(sidx) = tup_ty.classify() {
            self.local_structs.insert(tup_sym, sidx);
        }
        let full_sp = Span::new(kw.span.start, semi.span.end);
        out.push((
            StmtView::Let {
                name: tup_sym,
                mutable: false,
                ty: tup_ty,
                init,
            },
            full_sp,
        ));

        for (mut_flag, sym, f_name, f_ty) in [
            (mut_a, sym_a, "_0", f0_ty),
            (mut_b, sym_b, "_1", f1_ty),
        ] {
            if sym == SymbolId::NONE {
                continue;
            }
            let f_sym = self.table.symbols.intern(f_name);
            let base_e = self.table.pod.push_expr(ExprView::Var(tup_sym), full_sp);
            let fa = self.table.pod.push_expr(
                ExprView::FieldAccess {
                    base: base_e,
                    field: f_sym,
                },
                full_sp,
            );
            let eff_ty = self.register_let_binding_types(sym, f_ty, fa);
            out.push((
                StmtView::Let {
                    name: sym,
                    mutable: mut_flag,
                    ty: eff_ty,
                    init: fa,
                },
                full_sp,
            ));
        }
    }

    fn parse_let_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.peek().kind == TokenKind::LParen {
            self.parse_tuple_let_stmt(kw, out);
            return;
        }
        let mut mutable = false;
        if self.peek().kind == TokenKind::KwMut {
            mutable = true;
            self.advance();
        }
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "variable name");
        let name = self.intern_at(name_idx);
        let mut ty = TypeId::UNKNOWN;
        let mut let_borrow = None;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let (parsed_ty, parsed_borrow) = self.parse_type_with_borrow();
            ty = parsed_ty;
            let_borrow = parsed_borrow;
        }
        self.expect(TokenKind::Eq, "`=`");

        if self.peek().kind == TokenKind::Ident
            && self.peek_lex() == "vec"
            && self.peek_n(1).kind == TokenKind::Bang
            && self.peek_n(2).kind == TokenKind::LBracket
        {
            let m_tok = self.advance();
            self.advance();
            self.advance();
            let new_callee = self.table.symbols.intern("Vec::new");
            let init_call = self.table.pod.push_expr(
                ExprView::Call {
                    callee: new_callee,
                    list_start: 0,
                    arg_count: 0,
                },
                m_tok.span,
            );
            let prev_exp_float = self.expected_float_ty;
            let prev_exp_int = self.expected_int_ty;
            self.expected_float_ty = match ty.classify() {
                TypeKind::Vec(TypeId::F32) => Some(TypeId::F32),
                _ => None,
            };
            self.expected_int_ty = match ty.classify() {
                TypeKind::Vec(e) if Self::is_64bit_int_ty(e) => Some(e),
                _ => None,
            };
            let mut elems = Vec::new();
            let mut repeat_spec: Option<(ExprId, ExprId)> = None;
            if self.peek().kind != TokenKind::RBracket {
                let first = self.parse_expr(0);
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    self.expected_float_ty = None;
                    self.expected_int_ty = None;
                    repeat_spec = Some((first, self.parse_expr(0)));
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
                        let el = self.parse_expr(0);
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
            self.expect(TokenKind::RBracket, "`]`");
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.extend(self.pending_stmts.drain(..));
            let elem_ty = match ty.classify() {
                TypeKind::Vec(e) => e,
                _ => {
                    let has_f32 = repeat_spec
                        .is_some_and(|(v, _)| self.resolve_expr_type(v) == Some(TypeId::F32))
                        || elems
                            .iter()
                            .any(|&v| self.resolve_expr_type(v) == Some(TypeId::F32));
                    if has_f32 {
                        for el in &mut elems {
                            *el = self.retype_unsuffixed_float_to_f32(*el);
                        }
                        TypeId::F32
                    } else if let Some(t64) = repeat_spec
                        .and_then(|(v, _)| {
                            self.resolve_expr_type(v)
                                .filter(|&t| Self::is_64bit_int_ty(t))
                        })
                        .or_else(|| {
                            elems.iter().find_map(|&v| {
                                self.resolve_expr_type(v)
                                    .filter(|&t| Self::is_64bit_int_ty(t))
                            })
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
                    }
                }
            };
            self.vec_vars.insert(name, elem_ty);
            let vec_ty = TypeId::vec_of(elem_ty);
            let full_sp = Span::new(kw.span.start, semi.span.end);
            let need_mut_tmp = !mutable && (repeat_spec.is_some() || !elems.is_empty());
            let build_sym = if need_mut_tmp {
                self.fresh_synth_sym("vec_init")
            } else {
                name
            };
            out.push((
                StmtView::Let {
                    name: build_sym,
                    mutable: mutable || need_mut_tmp,
                    ty: vec_ty,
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
                let z = self.table.pod.push_expr(ExprView::IntLit(0), m_tok.span);
                let push_st = emit_vec_push_stmt(&mut self.table, build_sym, val_e, m_tok.span);
                emit_for_range_loop(
                    &mut self.table,
                    i_s,
                    c_s,
                    e_s,
                    z,
                    cnt_e,
                    false,
                    vec![push_st],
                    m_tok.span,
                    full_sp,
                    out,
                );
            } else {
                for el in elems {
                    out.push(emit_vec_push_stmt(&mut self.table, build_sym, el, m_tok.span));
                }
            }
            if need_mut_tmp {
                let tmp_v = self.table.pod.push_expr(ExprView::Var(build_sym), full_sp);
                out.push((
                    StmtView::Let {
                        name,
                        mutable: false,
                        ty: vec_ty,
                        init: tmp_v,
                    },
                    full_sp,
                ));
            }
            return;
        }

        if self.peek().kind == TokenKind::KwMove
            && !matches!(self.peek_n(1).kind, TokenKind::Pipe | TokenKind::PipePipe)
        {
            self.advance();
            let (src_tok, src_idx) = self.expect_idx(TokenKind::Ident, "moved variable");
            let source = self.intern_at(src_idx);
            if let Some(&sidx) = self.local_structs.get(&source) {
                self.local_structs.insert(name, sidx);
            }
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_sp = Span::new(kw.span.start, semi.span.end);
            if mutable {
                let src_expr = self.table.pod.push_expr(ExprView::Var(source), src_tok.span);
                let eff_ty = self.register_let_binding_types(name, ty, src_expr);
                out.push((
                    StmtView::Let {
                        name,
                        mutable: true,
                        ty: eff_ty,
                        init: src_expr,
                    },
                    full_sp,
                ));
            } else {
                out.push((StmtView::Move { source, dest: name }, full_sp));
            }
            return;
        }

        let prev_expected = self.expected_struct_name.take();
        match ty.classify() {
            TypeKind::Struct(sidx) => {
                if let Some(sd) = self.table.structs.get(sidx) {
                    self.expected_struct_name =
                        Some(self.table.symbols.resolve(sd.name).to_string());
                }
            }
            TypeKind::Enum(eidx) => {
                if let Some(ed) = self.table.enums.get(eidx) {
                    self.expected_struct_name =
                        Some(self.table.symbols.resolve(ed.name).to_string());
                }
            }
            _ => {}
        }
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        let prev_exp_ptr = self.expected_ptr_ty;
        let prev_exp_atomic = self.expected_atomic_ty;
        let prev_exp_transmute = self.expected_transmute_ty;
        self.expected_float_ty = match ty.classify() {
            TypeKind::Primitive(_) if ty == TypeId::F32 => Some(TypeId::F32),
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) if elem == TypeId::F32 => {
                Some(TypeId::F32)
            }
            _ => None,
        };
        self.expected_int_ty = match ty.classify() {
            TypeKind::Primitive(_) if Self::is_64bit_int_ty(ty) => Some(ty),
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) if Self::is_64bit_int_ty(elem) => {
                Some(elem)
            }
            _ => None,
        };
        self.expected_ptr_ty = ty.is_raw_ptr().then_some(ty);
        self.expected_atomic_ty = ty.atomic_info().is_some().then_some(ty);
        self.expected_transmute_ty = (ty != TypeId::UNKNOWN).then_some(ty);
        let init = self.parse_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expected_ptr_ty = prev_exp_ptr;
        self.expected_atomic_ty = prev_exp_atomic;
        self.expected_transmute_ty = prev_exp_transmute;
        self.expected_struct_name = prev_expected;
        out.extend(self.pending_stmts.drain(..));

        if ty == TypeId::UNKNOWN {
            if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(init) {
                if let Some(ret_ty) = self
                    .table
                    .functions
                    .iter()
                    .find(|f| f.name == callee)
                    .map(|f| f.return_ty)
                {
                    if ret_ty != TypeId::UNKNOWN && ret_ty != TypeId::UNIT {
                        ty = ret_ty;
                    }
                }
            }
        }

        if let Some((c_eid, c_bind)) = self.last_closure_expr.take() {
            if c_eid == init {
                self.closure_vars.insert(name, c_bind.clone());
                if let Some(sidx) = c_bind.env_struct_idx {
                    self.local_structs.insert(name, sidx);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::struct_type(sidx as u32);
                    }
                } else if ty == TypeId::UNKNOWN {
                    ty = TypeId::I32;
                }
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::Let {
                        name,
                        mutable,
                        ty,
                        init,
                    },
                    Span::new(kw.span.start, semi.span.end),
                ));
                return;
            }
        }

        let init_node = self.table.pod.expr_node(init).map(|(v, _)| v);
        let is_inferred_ref_alias = ty == TypeId::UNKNOWN
            && (self.expr_is_borrowed_projection(init)
                || match init_node {
                    Some(ExprView::Var(src_sym)) => self.ref_params.contains(&src_sym),
                    Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => true,
                    _ => false,
                });
        if let_borrow.is_some() || is_inferred_ref_alias {
            self.ref_params.insert(name);
            let eff_bk = let_borrow
                .or_else(|| self.infer_expr_borrow_hint(init))
                .unwrap_or(BorrowKind::Shared);
            self.ref_param_kinds.insert(name, eff_bk);
            let reg_ty = self.register_let_binding_types(name, ty, init);
            if matches!(
                reg_ty,
                TypeId::BYTES | TypeId::STR | TypeId::REF_I32 | TypeId::MUT_REF_I32
            ) || reg_ty.is_explicit_ref()
            {
                ty = reg_ty;
            } else {
                ty = TypeId::UNKNOWN;
            }
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.push((
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init,
                },
                Span::new(kw.span.start, semi.span.end),
            ));
            return;
        }

        if let Some(ExprView::Var(src_sym)) = init_node {
            if !self.ref_params.contains(&src_sym) {
                if let Some(&sidx) = self.local_structs.get(&src_sym) {
                    self.local_structs.insert(name, sidx);
                    if !mutable
                        && !self.table.structs.get(sidx).map(|d| d.is_copy).unwrap_or(false)
                    {
                        let semi = self.expect(TokenKind::Semi, "`;`");
                        out.push((
                            StmtView::Move {
                                source: src_sym,
                                dest: name,
                            },
                            Span::new(kw.span.start, semi.span.end),
                        ));
                        return;
                    }
                }
            }
        }

        self.ref_params.remove(&name);
        self.ref_param_kinds.remove(&name);
        ty = self.register_let_binding_types(name, ty, init);
        if let Some(bk) = ty.borrow_kind() {
            self.ref_param_kinds.insert(name, bk);
        }
        let semi = self.expect(TokenKind::Semi, "`;`");
        out.push((
            StmtView::Let {
                name,
                mutable,
                ty,
                init,
            },
            Span::new(kw.span.start, semi.span.end),
        ));
    }

    fn expr_is_borrowed_projection(&self, mut expr_id: ExprId) -> bool {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
                Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => return true,
                Some(ExprView::Call { callee, .. })
                    if self.table.symbols.resolve(callee) == "__elem_borrow" =>
                {
                    return true;
                }
                Some(
                    ExprView::FieldAccess { base, .. }
                    | ExprView::SliceIndex { base, .. }
                    | ExprView::Deref(base),
                ) => {
                    expr_id = base;
                }
                _ => return false,
            }
        }
        false
    }


    pub(in crate::syntax) fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let lb = self.expect(TokenKind::LBrace, "`{`");
        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let mut items = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.parse_stmt_into(&mut items);
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        let mut seen_shadow = std::collections::HashSet::new();
        for (st, _) in items.iter_mut().rev() {
            if let StmtView::Let { name, ty, init, .. } = st {
                if seen_shadow.insert(*name) {
                    if *ty == TypeId::VEC_I32 {
                        let is_new_vec = matches!(
                            self.table.pod.expr_node(*init).map(|(v, _)| v),
                            Some(ExprView::Call { callee, .. })
                                if matches!(self.table.symbols.resolve(callee), "Vec::new" | "Vec::with_capacity")
                        );
                        if is_new_vec {
                            if let Some(&refined_elem) = self.vec_vars.get(name) {
                                if refined_elem != TypeId::I32 && refined_elem != TypeId::UNKNOWN {
                                    *ty = TypeId::vec_of(refined_elem);
                                }
                            }
                        }
                    } else if self.inferred_let_vars.contains(name)
                        && self.untyped_vec_links.contains_key(name)
                    {
                        if let Some(&refined_elem) = self.vec_vars.get(name) {
                            if refined_elem != TypeId::I32 && refined_elem != TypeId::UNKNOWN {
                                let vty = TypeId::vec_of(refined_elem);
                                *ty = match ty.borrow_kind() {
                                    Some(bk) => TypeId::ref_of_elem(vty, bk),
                                    None => vty,
                                };
                            }
                        } else if let Some(&refined_ty) = self.scalar_var_types.get(name) {
                            if refined_ty != TypeId::UNKNOWN && refined_ty != *ty {
                                *ty = refined_ty;
                            }
                        }
                    }
                }
            }
        }
        self.pending_stmts = saved_pending;
        (items, Span::new(lb.span.start, rb.span.end))
    }
}
