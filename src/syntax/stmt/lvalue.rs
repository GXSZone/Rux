//! Assignment and L-value parsing (deref, field, index, path-field, and tail
//! expression statements) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `macro_exp`, `state`, `parser`, and `expr` (never referencing `stmt::mod`).

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{ParseError, PodParser};

impl<'a> PodParser<'a> {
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

    pub(super) fn parse_paren_lvalue_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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

    pub(super) fn parse_deref_assign_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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

    pub(super) fn parse_ident_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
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

    pub(super) fn parse_tail_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let expr = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        if matches!(
            self.peek().kind,
            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
        ) {
            let eq_tok = self.advance();
            self.errors.push(ParseError {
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

}
