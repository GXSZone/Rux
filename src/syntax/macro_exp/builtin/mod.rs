//! Built-in statement/expression macro expansion (`print!`, `println!`,
//! `assert!`, `assert_eq!`, `assert_ne!`, and `format!`) for `rux::syntax`.

pub mod env;
pub(in crate::syntax) mod legacy;

use legacy::{expr_may_have_side_effect, PrintHoistAction};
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

    pub(in crate::syntax) fn classify_print_hoist_for_format(&self, arg: ExprId) -> PrintHoistAction {
        self.classify_print_hoist_action(arg)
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
        self.parse_assert_macro_inner(kw, macro_name, true, out);
    }

    pub(in crate::syntax) fn parse_assert_macro_expr(
        &mut self,
        kw: Token,
        macro_name: &str,
    ) -> ExprId {
        let mut stmts = Vec::new();
        self.parse_assert_macro_inner(kw, macro_name, false, &mut stmts);
        let sp = stmts
            .last()
            .map(|&(_, s)| Span::new(kw.span.start, s.end))
            .unwrap_or(kw.span);
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
        self.table.pod.push_expr(
            crate::core::pod_ast::ExprView::Block {
                stmt_start,
                stmt_len: stmt_len as u16,
                tail: crate::core::ExprId::NONE,
            },
            sp,
        )
    }

    fn parse_assert_macro_inner(
        &mut self,
        kw: Token,
        macro_name: &str,
        consume_semi: bool,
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
                let end_pos = if consume_semi { self.consume_optional_macro_semi(rp.span.end) } else { rp.span.end };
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
                let end_pos = if consume_semi { self.consume_optional_macro_semi(rp.span.end) } else { rp.span.end };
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
                let end_pos = if consume_semi { self.consume_optional_macro_semi(rp.span.end) } else { rp.span.end };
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
}
