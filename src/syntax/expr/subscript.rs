//! Bracket range/subslice and index dispatch helpers for `rux::syntax::expr`.

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, Span};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::PodParser;

impl<'a> PodParser<'a> {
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
}
