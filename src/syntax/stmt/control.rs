//! Control-flow statement parsers (`for`, `while`, `if`, `if let`, `while let`)
//! for `rux::syntax`.

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::expr::iter_fuse::{
    emit_for_collection_loop, emit_for_hashmap_loop, emit_for_iter_stages_loop, ForHashMapLoopSpec,
    ForIterChainSpec, IterSourceKind, IterStage,
};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_while_let_loop};

impl<'a> PodParser<'a> {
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

    pub(super) fn parse_for_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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

                let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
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
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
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
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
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
        let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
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

    pub(super) fn parse_while_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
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
        let (items, blk_span) = self.parse_non_tail_stmt_vec();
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

    pub(super) fn parse_if_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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
}
