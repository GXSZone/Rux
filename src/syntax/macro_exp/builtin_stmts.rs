//! Built-in statement/expression macro expansion (`print!`, `println!`,
//! `assert!`, `assert_eq!`, `assert_ne!`, and `format!`) for `rux::syntax`.

use super::legacy_builtin::{
    emit_format_string_builder, emit_formatted_prints, expr_may_have_side_effect, unescape_rust_str,
    PrintHoistAction,
};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{build_assert_eq_stmt, build_assert_ne_stmt, build_assert_stmt};

impl<'a> PodParser<'a> {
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
                | ExprView::Int64Lit { .. }
                | ExprView::FloatLit { .. }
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

    pub(in crate::syntax) fn expand_print_macro(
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

        let parse_expr = self.parse_expr_hook;
        if self.peek().kind == TokenKind::StrLit {
            let (fmt_tok, fmt_idx) = self.advance_idx();
            let fmt_str = unescape_rust_str(self.lex_at(fmt_idx));
            let mut fmt_args = Vec::new();
            while self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
                fmt_args.push(parse_expr(self, 0));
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

        let val = parse_expr(self, 0);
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

    pub(in crate::syntax) fn parse_assert_macro(
        &mut self,
        kw: Token,
        macro_name: &str,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let parse_expr = self.parse_expr_hook;
        self.advance(); // `!`
        self.expect(TokenKind::LParen, "`(`");
        let line = self
            .source
            .get(..kw.span.start as usize)
            .map_or(1, |s| s.bytes().filter(|&b| b == b'\n').count() as i32 + 1);
        let stmt = match macro_name {
            "assert" => {
                let cond = parse_expr(self, 0);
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
                let lhs = parse_expr(self, 0);
                self.expect(TokenKind::Comma, "`,`");
                let rhs = parse_expr(self, 0);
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
                let lhs = parse_expr(self, 0);
                self.expect(TokenKind::Comma, "`,`");
                let rhs = parse_expr(self, 0);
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

    pub(in crate::syntax) fn parse_format_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        let parse_expr = self.parse_expr_hook;
        self.advance(); // `!`
        self.expect(TokenKind::LParen, "`(`");
        let (fmt_str, fmt_span) = if self.peek().kind == TokenKind::StrLit {
            let (ft, ft_idx) = self.advance_idx();
            (unescape_rust_str(self.lex_at(ft_idx)), ft.span)
        } else {
            (String::new(), kw_tok.span)
        };
        let mut raw_args = Vec::new();
        while self.peek().kind == TokenKind::Comma {
            self.advance();
            if self.peek().kind == TokenKind::RParen {
                break;
            }
            raw_args.push(parse_expr(self, 0));
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        let full_sp = Span::new(kw_tok.span.start, rp.span.end);

        let mut typed_args = Vec::with_capacity(raw_args.len());
        for arg in raw_args {
            let view = self.table.pod.expr_node(arg).map(|(v, _)| v);
            let is_str_lit = matches!(view, Some(ExprView::StrLit(_) | ExprView::ByteStrLit(_)));
            let is_trim_call = matches!(
                view,
                Some(ExprView::Call { callee, .. }) if self.table.symbols.resolve(callee) == "__rux_str_trim"
            );
            if is_str_lit {
                typed_args.push((arg, true));
            } else if self.is_string_expr(arg) || self.is_slice_expr(arg) || is_trim_call {
                match view {
                    Some(ExprView::Var(s)) if self.string_vars.contains(&s) => {
                        let borrowed = self.table.pod.push_expr(
                            ExprView::Borrow {
                                kind: BorrowKind::Shared,
                                target: s,
                            },
                            fmt_span,
                        );
                        typed_args.push((borrowed, true));
                    }
                    Some(ExprView::BorrowField { base, field, .. }) => {
                        let bvar = self.table.pod.push_expr(ExprView::Var(base), fmt_span);
                        let fa = self.table.pod.push_expr(
                            ExprView::FieldAccess { base: bvar, field },
                            fmt_span,
                        );
                        typed_args.push((fa, true));
                    }
                    _ => {
                        typed_args.push((arg, true));
                    }
                }
            } else {
                typed_args.push((arg, false));
            }
        }

        let tmp_sym = self.fresh_synth_sym("fmt");
        emit_format_string_builder(
            &mut self.table,
            &fmt_str,
            fmt_span,
            full_sp,
            &typed_args,
            tmp_sym,
            &mut self.pending_stmts,
        );
        self.string_vars.insert(tmp_sym);
        self.table.pod.push_expr(ExprView::Var(tmp_sym), full_sp)
    }
}
