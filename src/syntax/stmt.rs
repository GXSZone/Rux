//! Statement parser (`let`, `for`, `while`, `if`, `loop`, `return`, `const`, `print!`,
//! and `assert*!` macro expansions) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `macros`,
//! `sugar`, `state`, `types`, `iter`, `parser`, and `expr` (never referencing `items` upward).

use crate::core::pod_ast::{ConstDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::iter::{
    emit_for_collection_loop, emit_for_hashmap_loop, emit_for_iter_stages_loop, ForHashMapLoopSpec,
    ForIterChainSpec, IterSourceKind, IterStage,
};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macros::{
    emit_formatted_prints, eval_const_expr, expr_may_have_side_effect, unescape_rust_str,
    PrintHoistAction,
};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{
    build_assert_eq_stmt, build_assert_ne_stmt, build_assert_stmt, emit_for_range_loop,
    emit_vec_push_stmt, emit_while_let_loop,
};

impl<'a> PodParser<'a> {
    pub(super) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let name_tok = self.expect(TokenKind::Ident, "constant name");
        let raw_name = name_tok.lexeme(self.source);
        let short_sym = self.intern_tok(name_tok);
        let qual_name = self.qualify_in_mod(raw_name);
        let qual_sym = self.table.symbols.intern(&qual_name);
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let _ = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let expr = self.parse_expr(0);
        let semi = self.expect(TokenKind::Semi, "`;`");
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(short_sym, val);
        self.const_values.insert(qual_sym, val);
        self.table.constants.push(ConstDef {
            name: qual_sym,
            value: val,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    fn is_agg_type_syntax(&self, ty: TypeId) -> bool {
        ty.strip_ref() == TypeId::STRING
            || matches!(
                ty.classify(),
                TypeKind::Struct(_)
                    | TypeKind::Enum(_)
                    | TypeKind::Vec(_)
                    | TypeKind::Map(_, _)
                    | TypeKind::ArrayI32(_)
                    | TypeKind::Array(_, _)
            )
    }

    fn classify_print_hoist_action(&self, arg: ExprId) -> PrintHoistAction {
        let Some((view, _)) = self.table.pod.expr_node(arg) else {
            return PrintHoistAction::Skip;
        };
        if matches!(
            view,
            ExprView::Tombstone
                | ExprView::IntLit(_)
                | ExprView::BoolLit(_)
                | ExprView::StrLit(_)
                | ExprView::ByteStrLit(_)
        ) {
            return PrintHoistAction::Skip;
        }
        if expr_may_have_side_effect(&self.table, arg, 0)
            || matches!(
                view,
                ExprView::Binary { .. } | ExprView::SliceLen(_) | ExprView::SubSlice { .. }
            )
        {
            return PrintHoistAction::Direct;
        }
        match view {
            ExprView::Var(sym) => {
                if self.ref_params.contains(&sym) {
                    return PrintHoistAction::Direct;
                }
                match self.resolve_expr_type(arg) {
                    Some(ty) if self.is_copy_type_syntax(ty) => PrintHoistAction::Direct,
                    Some(TypeId::STRING) => PrintHoistAction::BorrowVar(sym),
                    _ => PrintHoistAction::Skip,
                }
            }
            ExprView::FieldAccess { .. }
            | ExprView::ArrayIndex { .. }
            | ExprView::SliceIndex { .. }
            | ExprView::Deref(_) => {
                if self
                    .resolve_expr_type(arg)
                    .is_some_and(|ty| self.is_copy_type_syntax(ty))
                {
                    PrintHoistAction::Direct
                } else {
                    PrintHoistAction::Skip
                }
            }
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                ..
            }
            | ExprView::BorrowField {
                kind: BorrowKind::Shared,
                ..
            } => {
                if self
                    .resolve_expr_type(arg)
                    .is_some_and(|ty| self.is_agg_type_syntax(ty))
                {
                    PrintHoistAction::Direct
                } else {
                    PrintHoistAction::Skip
                }
            }
            _ => PrintHoistAction::Skip,
        }
    }

    fn classify_print_hoist_actions(&self, args: &[ExprId]) -> Vec<PrintHoistAction> {
        args.iter()
            .map(|&arg| self.classify_print_hoist_action(arg))
            .collect()
    }

    pub(super) fn expand_print_macro(
        &mut self,
        kw: Token,
        newline: bool,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if self.peek().kind == TokenKind::Bang {
            self.advance();
        }
        self.expect(TokenKind::LParen, "`(`");

        if self.peek().kind == TokenKind::RParen {
            let rp = self.advance();
            let semi = self.expect(TokenKind::Semi, "`;`");
            let empty_sym = self.table.symbols.intern("");
            let empty_expr = self.table.pod.push_expr(ExprView::StrLit(empty_sym), kw.span);
            out.push((
                StmtView::Print {
                    value: empty_expr,
                    newline,
                },
                Span::new(kw.span.start, semi.span.end.max(rp.span.end)),
            ));
            return;
        }

        if self.peek().kind == TokenKind::StrLit {
            let fmt_tok = self.advance();
            let fmt_str = unescape_rust_str(fmt_tok.lexeme(self.source));
            let mut fmt_args = Vec::new();
            while self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
                fmt_args.push(self.parse_expr(0));
            }
            self.expect(TokenKind::RParen, "`)`");
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.extend(self.pending_stmts.drain(..));
            let full_span = Span::new(kw.span.start, semi.span.end);
            let hoist_actions = self.classify_print_hoist_actions(&fmt_args);
            emit_formatted_prints(
                &mut self.table,
                &mut self.synth_counter,
                &fmt_str,
                fmt_tok.span,
                full_span,
                fmt_args,
                &hoist_actions,
                newline,
                out,
            );
            return;
        }

        let val = self.parse_expr(0);
        self.expect(TokenKind::RParen, "`)`");
        let semi = self.expect(TokenKind::Semi, "`;`");
        out.extend(self.pending_stmts.drain(..));
        out.push((
            StmtView::Print {
                value: val,
                newline,
            },
            Span::new(kw.span.start, semi.span.end),
        ));
    }

    fn skip_assert_trailing_args(&mut self) {
        if self.peek().kind == TokenKind::Comma {
            self.advance();
            let mut depth = 0usize;
            while !self.is_eof() {
                match self.peek().kind {
                    TokenKind::LParen => {
                        depth += 1;
                        self.advance();
                    }
                    TokenKind::RParen if depth == 0 => break,
                    TokenKind::RParen => {
                        depth -= 1;
                        self.advance();
                    }
                    _ => {
                        self.advance();
                    }
                }
            }
        }
    }

    fn consume_optional_macro_semi(&mut self, fallback_end: u32) -> u32 {
        if self.peek().kind == TokenKind::Semi {
            self.advance().span.end
        } else if self.peek().kind != TokenKind::RBrace {
            self.expect(TokenKind::Semi, "`;`").span.end
        } else {
            fallback_end
        }
    }

    fn parse_assert_macro(
        &mut self,
        kw: Token,
        macro_name: &str,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        self.advance(); // `!`
        self.expect(TokenKind::LParen, "`(`");
        let line = self
            .source
            .get(..kw.span.start as usize)
            .map_or(1, |s| s.bytes().filter(|&b| b == b'\n').count() as i32 + 1);
        let stmt = match macro_name {
            "assert" => {
                let cond = self.parse_expr(0);
                self.skip_assert_trailing_args();
                let rp = self.expect(TokenKind::RParen, "`)`");
                let end_pos = self.consume_optional_macro_semi(rp.span.end);
                build_assert_stmt(
                    &mut self.table,
                    cond,
                    line,
                    kw.span,
                    Span::new(kw.span.start, end_pos),
                )
            }
            "assert_eq" => {
                let lhs = self.parse_expr(0);
                self.expect(TokenKind::Comma, "`,`");
                let rhs = self.parse_expr(0);
                self.skip_assert_trailing_args();
                let rp = self.expect(TokenKind::RParen, "`)`");
                let end_pos = self.consume_optional_macro_semi(rp.span.end);
                build_assert_eq_stmt(
                    &mut self.table,
                    lhs,
                    rhs,
                    line,
                    kw.span,
                    Span::new(kw.span.start, end_pos),
                )
            }
            _ => {
                let lhs = self.parse_expr(0);
                self.expect(TokenKind::Comma, "`,`");
                let rhs = self.parse_expr(0);
                self.skip_assert_trailing_args();
                let rp = self.expect(TokenKind::RParen, "`)`");
                let end_pos = self.consume_optional_macro_semi(rp.span.end);
                build_assert_ne_stmt(
                    &mut self.table,
                    lhs,
                    rhs,
                    line,
                    kw.span,
                    Span::new(kw.span.start, end_pos),
                )
            }
        };
        out.extend(self.pending_stmts.drain(..));
        out.push(stmt);
    }

    pub(super) fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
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
                let val = self.parse_expr(0);
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.extend(self.pending_stmts.drain(..));
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, semi.span.end),
                ));
            }
            TokenKind::Star => self.parse_deref_assign_stmt(out),
            TokenKind::LParen => self.parse_paren_lvalue_or_expr_stmt(out),
            TokenKind::Ident => self.parse_ident_stmt(out),
            _ => self.parse_tail_or_expr_stmt(out),
        }
    }

    fn parse_for_pattern_ident(&mut self) -> (SymbolId, Span) {
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        let tok = self.expect(TokenKind::Ident, "loop variable");
        let sym = if tok.lexeme(self.source) == "_" {
            SymbolId::NONE
        } else {
            self.intern_tok(tok)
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
        let t = self.expect(TokenKind::Ident, "tuple binding variable");
        let s = if t.lexeme(self.source) == "_" {
            SymbolId::NONE
        } else {
            self.intern_tok(t)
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
        let name_tok = self.expect(TokenKind::Ident, "variable name");
        let name = self.intern_tok(name_tok);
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
            && self.peek().lexeme(self.source) == "vec"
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
            let mut elems = Vec::new();
            let mut repeat_spec: Option<(ExprId, ExprId)> = None;
            if self.peek().kind != TokenKind::RBracket {
                let first = self.parse_expr(0);
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    repeat_spec = Some((first, self.parse_expr(0)));
                } else {
                    elems.push(first);
                    while self.peek().kind == TokenKind::Comma {
                        self.advance();
                        if self.peek().kind == TokenKind::RBracket {
                            break;
                        }
                        elems.push(self.parse_expr(0));
                    }
                }
            }
            self.expect(TokenKind::RBracket, "`]`");
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.extend(self.pending_stmts.drain(..));
            let elem_ty = match ty.classify() {
                TypeKind::Vec(e) => e,
                _ => repeat_spec
                    .and_then(|(v, _)| self.resolve_elem_expr_type_preserving_borrow(v))
                    .or_else(|| {
                        elems
                            .first()
                            .and_then(|&v| self.resolve_elem_expr_type_preserving_borrow(v))
                    })
                    .unwrap_or(TypeId::I32),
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
            let src_tok = self.expect(TokenKind::Ident, "moved variable");
            let source = self.intern_tok(src_tok);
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
        let init = self.parse_expr(0);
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
            if matches!(reg_ty, TypeId::BYTES | TypeId::STR | TypeId::REF_I32 | TypeId::MUT_REF_I32) {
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

    fn is_valid_deref_lvalue(&self, mut expr: ExprId) -> bool {
        let mut saw_deref = false;
        for _ in 0..32 {
            let Some((view, _)) = self.table.pod.expr_node(expr) else {
                return false;
            };
            match view {
                ExprView::Deref(inner) => {
                    saw_deref = true;
                    expr = inner;
                }
                ExprView::FieldAccess { base, .. } | ExprView::SliceIndex { base, .. } => {
                    expr = base;
                }
                ExprView::ArrayIndex { .. } | ExprView::Var(_) => return saw_deref,
                _ => return false,
            }
        }
        false
    }

    fn clone_lvalue_expr(&mut self, expr: ExprId) -> ExprId {
        let Some((view, sp)) = self.table.pod.expr_node(expr) else {
            return expr;
        };
        let cloned = match view {
            ExprView::Deref(inner) => ExprView::Deref(self.clone_lvalue_expr(inner)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess {
                base: self.clone_lvalue_expr(base),
                field,
            },
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
                base: self.clone_lvalue_expr(base),
                index,
            },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex { base, index },
            ExprView::Var(sym) => ExprView::Var(sym),
            _ => return expr,
        };
        self.table.pod.push_expr(cloned, sp)
    }

    fn parse_paren_lvalue_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let saved_pending_len = self.pending_stmts.len();
        let start_span = self.peek().span;

        let lhs = self.parse_expr(0);
        if self.errors.len() == saved_err_len
            && matches!(
                self.peek().kind,
                TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
            )
            && self.is_valid_deref_lvalue(lhs)
        {
            let op_tok = self.advance();
            let rhs = self.parse_expr(0);
            out.extend(self.pending_stmts.drain(..));
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_sp = Span::new(start_span.start, semi.span.end);
            if let Some((ExprView::Deref(inner), _)) = self.table.pod.expr_node(lhs) {
                if let Some((ExprView::Var(target), inner_sp)) = self.table.pod.expr_node(inner) {
                    let value = match op_tok.kind {
                        TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                            let ptr_var = self.table.pod.push_expr(ExprView::Var(target), inner_sp);
                            let deref_lhs = self
                                .table
                                .pod
                                .push_expr(ExprView::Deref(ptr_var), self.span_of(lhs));
                            let bop = match op_tok.kind {
                                TokenKind::PlusEq => BinaryOp::Add,
                                TokenKind::MinusEq => BinaryOp::Sub,
                                _ => BinaryOp::Mul,
                            };
                            self.table.pod.push_expr(
                                ExprView::Binary {
                                    op: bop,
                                    lhs: deref_lhs,
                                    rhs,
                                },
                                Span::new(start_span.start, self.span_of(rhs).end),
                            )
                        }
                        _ => rhs,
                    };
                    out.push((StmtView::DerefAssign { target, value }, full_sp));
                    return;
                }
            }
            let value = match op_tok.kind {
                TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                    let lhs_read = self.clone_lvalue_expr(lhs);
                    let bop = match op_tok.kind {
                        TokenKind::PlusEq => BinaryOp::Add,
                        TokenKind::MinusEq => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op: bop,
                            lhs: lhs_read,
                            rhs,
                        },
                        Span::new(start_span.start, self.span_of(rhs).end),
                    )
                }
                _ => rhs,
            };
            out.push((
                StmtView::PathFieldAssign {
                    target_expr: lhs,
                    value,
                },
                full_sp,
            ));
            return;
        }

        self.pending_stmts.truncate(saved_pending_len);
        self.errors.truncate(saved_err_len);
        self.cursor = saved_cursor;
        self.parse_tail_or_expr_stmt(out);
    }

    fn parse_deref_assign_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        if self.peek_n(1).kind != TokenKind::Ident {
            self.parse_paren_lvalue_or_expr_stmt(out);
            return;
        }
        let st = self.advance();
        let ptr_tok = self.expect(TokenKind::Ident, "pointer variable");
        let target = self.intern_tok(ptr_tok);
        let mut segs: Vec<(bool, SymbolId, ExprId, Span)> = Vec::new();
        while !self.is_eof() {
            if self.peek().kind == TokenKind::Dot
                && matches!(self.peek_n(1).kind, TokenKind::Ident | TokenKind::IntLit(_))
            {
                self.advance();
                let f_tok = self.advance();
                let field = match f_tok.kind {
                    TokenKind::IntLit(tup_idx) => {
                        self.table.symbols.intern(&format!("_{}", tup_idx))
                    }
                    _ => self.intern_tok(f_tok),
                };
                segs.push((false, field, ExprId::NONE, f_tok.span));
            } else if self.peek().kind == TokenKind::LBracket {
                self.advance();
                let idx_expr = self.parse_expr(0);
                let rb = self.expect(TokenKind::RBracket, "`]`");
                segs.push((true, SymbolId::NONE, idx_expr, rb.span));
            } else {
                break;
            }
        }
        let assign_op = self.advance();
        let rhs = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        if segs.is_empty() {
            let value = match assign_op.kind {
                TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                    let ptr_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                    let deref_lhs = self.table.pod.push_expr(ExprView::Deref(ptr_var), ptr_tok.span);
                    let bop = match assign_op.kind {
                        TokenKind::PlusEq => BinaryOp::Add,
                        TokenKind::MinusEq => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op: bop,
                            lhs: deref_lhs,
                            rhs,
                        },
                        Span::new(st.span.start, self.span_of(rhs).end),
                    )
                }
                _ => rhs,
            };
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.push((
                StmtView::DerefAssign { target, value },
                Span::new(st.span.start, semi.span.end),
            ));
        } else {
            let inner = self.build_lvalue_expr(target, ptr_tok.span, &segs);
            let lspan = Span::new(st.span.start, self.span_of(inner).end);
            let target_expr = self.table.pod.push_expr(ExprView::Deref(inner), lspan);
            let value = match assign_op.kind {
                TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                    let inner_r = self.build_lvalue_expr(target, ptr_tok.span, &segs);
                    let deref_lhs = self.table.pod.push_expr(ExprView::Deref(inner_r), lspan);
                    let bop = match assign_op.kind {
                        TokenKind::PlusEq => BinaryOp::Add,
                        TokenKind::MinusEq => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op: bop,
                            lhs: deref_lhs,
                            rhs,
                        },
                        Span::new(st.span.start, self.span_of(rhs).end),
                    )
                }
                _ => rhs,
            };
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.push((
                StmtView::PathFieldAssign { target_expr, value },
                Span::new(st.span.start, semi.span.end),
            ));
        }
    }

    fn build_lvalue_expr(
        &mut self,
        base: SymbolId,
        base_span: Span,
        segs: &[(bool, SymbolId, ExprId, Span)],
    ) -> ExprId {
        let mut cur = self.table.pod.push_expr(ExprView::Var(base), base_span);
        for (si, &(is_idx, fld, idx_e, end_sp)) in segs.iter().enumerate() {
            cur = if is_idx {
                if si == 0 && !self.slice_vars.contains(&base) {
                    self.table.pod.push_expr(
                        ExprView::ArrayIndex { base, index: idx_e },
                        Span::new(base_span.start, end_sp.end),
                    )
                } else {
                    self.table.pod.push_expr(
                        ExprView::SliceIndex {
                            base: cur,
                            index: idx_e,
                        },
                        Span::new(base_span.start, end_sp.end),
                    )
                }
            } else {
                self.table.pod.push_expr(
                    ExprView::FieldAccess {
                        base: cur,
                        field: fld,
                    },
                    Span::new(base_span.start, end_sp.end),
                )
            };
        }
        cur
    }

    fn parse_ident_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        if self.peek_n(1).kind == TokenKind::Bang {
            let macro_name = self.peek().lexeme(self.source).to_string();
            if matches!(macro_name.as_str(), "assert" | "assert_eq" | "assert_ne") {
                let kw = self.advance();
                self.parse_assert_macro(kw, &macro_name, out);
                return;
            }
        }

        let next_k = self.peek_n(1).kind;
        if matches!(
            next_k,
            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
        ) {
            let t_tok = self.advance();
            let target = self.intern_tok(t_tok);
            let op_tok = self.advance();
            let rhs = self.parse_expr(0);
            out.extend(self.pending_stmts.drain(..));
            let value =
                self.fold_compound_rhs(op_tok.kind, ExprView::Var(target), t_tok.span, rhs);
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.push((
                StmtView::Assign { target, value },
                Span::new(t_tok.span.start, semi.span.end),
            ));
            return;
        }

        if matches!(next_k, TokenKind::Dot | TokenKind::LBracket) {
            let saved_cursor = self.cursor;
            let saved_err_len = self.errors.len();
            let saved_pending_len = self.pending_stmts.len();

            let b_tok = self.advance();
            let base = self.intern_tok(b_tok);
            let mut segs: Vec<(bool, SymbolId, ExprId, Span)> = Vec::new();
            let mut valid_lvalue = true;

            while !self.is_eof() {
                if self.peek().kind == TokenKind::Dot {
                    if matches!(
                        self.peek_n(1).kind,
                        TokenKind::Ident | TokenKind::IntLit(_)
                    ) {
                        if self.peek_n(2).kind == TokenKind::LParen
                            || (self.peek_n(2).kind == TokenKind::ColonColon
                                && self.peek_n(3).kind == TokenKind::Lt)
                        {
                            valid_lvalue = false;
                            break;
                        }
                        self.advance();
                        let f_tok = self.advance();
                        let field = match f_tok.kind {
                            TokenKind::IntLit(tup_idx) => {
                                self.table.symbols.intern(&format!("_{}", tup_idx))
                            }
                            _ => self.intern_tok(f_tok),
                        };
                        segs.push((false, field, ExprId::NONE, f_tok.span));
                    } else {
                        valid_lvalue = false;
                        break;
                    }
                } else if self.peek().kind == TokenKind::LBracket {
                    self.advance();
                    if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
                        valid_lvalue = false;
                        break;
                    }
                    let idx_expr = self.parse_expr(0);
                    if self.peek().kind != TokenKind::RBracket {
                        valid_lvalue = false;
                        break;
                    }
                    let rb = self.advance();
                    segs.push((true, SymbolId::NONE, idx_expr, rb.span));
                } else {
                    break;
                }
            }

            if valid_lvalue
                && !segs.is_empty()
                && matches!(
                    self.peek().kind,
                    TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                )
            {
                let op_tok = self.advance();
                let rhs = self.parse_expr(0);
                out.extend(self.pending_stmts.drain(..));
                let semi = self.expect(TokenKind::Semi, "`;`");
                let full_sp = Span::new(b_tok.span.start, semi.span.end);

                if segs.len() == 1 {
                    let (is_idx, field, index, fsp) = segs[0];
                    if is_idx {
                        let value = if op_tok.kind == TokenKind::Eq {
                            rhs
                        } else {
                            self.fold_compound_rhs(
                                op_tok.kind,
                                ExprView::ArrayIndex { base, index },
                                b_tok.span,
                                rhs,
                            )
                        };
                        out.push((
                            StmtView::IndexAssign { base, index, value },
                            full_sp,
                        ));
                        return;
                    }
                    let value = if op_tok.kind == TokenKind::Eq {
                        rhs
                    } else {
                        let base_expr = self.table.pod.push_expr(ExprView::Var(base), b_tok.span);
                        self.fold_compound_rhs(
                            op_tok.kind,
                            ExprView::FieldAccess {
                                base: base_expr,
                                field,
                            },
                            Span::new(b_tok.span.start, fsp.end),
                            rhs,
                        )
                    };
                    out.push((StmtView::FieldAssign { base, field, value }, full_sp));
                    return;
                }

                let target_expr = self.build_lvalue_expr(base, b_tok.span, &segs);
                let value = if op_tok.kind == TokenKind::Eq {
                    rhs
                } else {
                    let lhs_read = self.build_lvalue_expr(base, b_tok.span, &segs);
                    let bop = match op_tok.kind {
                        TokenKind::PlusEq => BinaryOp::Add,
                        TokenKind::MinusEq => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    let sp = Span::new(b_tok.span.start, self.span_of(rhs).end);
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op: bop,
                            lhs: lhs_read,
                            rhs,
                        },
                        sp,
                    )
                };
                out.push((StmtView::PathFieldAssign { target_expr, value }, full_sp));
                return;
            }

            self.pending_stmts.truncate(saved_pending_len);
            self.errors.truncate(saved_err_len);
            self.cursor = saved_cursor;
        }

        self.parse_tail_or_expr_stmt(out);
    }

    fn parse_tail_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let expr = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        if matches!(
            self.peek().kind,
            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
        ) {
            let eq_tok = self.advance();
            self.errors.push(crate::syntax::state::ParseError {
                message: format!(
                    "Invalid or unsupported assignment target before `{}`",
                    eq_tok.lexeme(self.source)
                ),
                span: eq_tok.span,
            });
            let _ = self.parse_expr(0);
            self.pending_stmts.clear();
            if self.peek().kind == TokenKind::Semi {
                self.advance();
            }
            return;
        }
        let sp = self.span_of(expr);
        if self.peek().kind == TokenKind::Semi {
            let semi = self.advance();
            if let Some((
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                _,
            )) = self.table.pod.expr_node(expr)
            {
                if self.table.symbols.resolve(callee) == "process_exit" && arg_count >= 1 {
                    let code_expr = self.table.pod.expr_list(list_start, arg_count)[0];
                    out.push((
                        StmtView::Return(code_expr),
                        Span::new(sp.start, semi.span.end),
                    ));
                    return;
                }
            }
            out.push((StmtView::Expr(expr), Span::new(sp.start, semi.span.end)));
        } else if self.current_return_ty == TypeId::UNIT
            || self.in_expr_block
            || self.peek().kind != TokenKind::RBrace
        {
            out.push((StmtView::Expr(expr), sp));
        } else {
            out.push((StmtView::Return(expr), sp));
        }
    }

    pub(super) fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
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
