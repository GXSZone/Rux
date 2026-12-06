//! Bracket range/subslice and index dispatch helpers for `rux::syntax::expr`.

use crate::core::pod_ast::{ExprView, MatchArm};
use crate::core::{BinaryOp, ExprId, Span, SymbolId};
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
        let prev_in_paren = self.in_paren_args;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        self.in_paren_args = 0;
        let res = self.parse_bracket_range_or_index_inner(base_expr, span_start, lbr_span);
        self.in_paren_args = prev_in_paren;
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

    /// Parses an `if` / `if let` / `else if` expression chain into `ExprView::If` or `Match`.
    pub(super) fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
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
