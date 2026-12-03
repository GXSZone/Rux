//! Parsers and lowering helpers for Wave A2 `unsafe { ... }` blocks, `&raw const`/`&raw mut`,
//! `union` literal initialization, `size_of`/`align_of`, and `core::ptr::null`/`null_mut`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `state`, and `types`.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::{ParseError, PodParser};

impl<'a> PodParser<'a> {
    pub(super) fn parse_unsafe_block_expr(&mut self, kw_tok: Token) -> ExprId {
        let prev_in_expr_block = self.in_expr_block;
        self.in_expr_block = true;
        let saved_scope = self.save_lexical_scope();
        let block_hook = self.parse_stmt_block;
        let (mut stmts, blk_sp) = block_hook(self);
        self.restore_lexical_scope(saved_scope);
        self.in_expr_block = prev_in_expr_block;

        let blk_expr = if stmts.is_empty() {
            self.table.pod.push_expr(
                ExprView::Block {
                    stmt_start: 0,
                    stmt_len: 0,
                    tail: ExprId::NONE,
                },
                blk_sp,
            )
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
        self.table.pod.push_expr(
            ExprView::UnsafeBlock(blk_expr),
            Span::new(kw_tok.span.start, blk_sp.end),
        )
    }

    pub(super) fn parse_raw_addr_of_expr(&mut self, amp_tok: Token) -> ExprId {
        self.advance(); // `raw`
        let is_mut = match self.peek().kind {
            TokenKind::KwMut => {
                self.advance();
                true
            }
            TokenKind::KwConst => {
                self.advance();
                false
            }
            _ => false,
        };
        let prev_stop = self.stop_postfix_at_as;
        self.stop_postfix_at_as = true;
        let expr_hook = self.parse_expr_hook;
        let target = expr_hook(self, 11);
        self.stop_postfix_at_as = prev_stop;
        let end = self.span_of(target).end.max(amp_tok.span.end);
        self.table.pod.push_expr(
            ExprView::RawAddrOf { is_mut, target },
            Span::new(amp_tok.span.start, end),
        )
    }

    pub(super) fn parse_struct_field_inits(
        &mut self,
        expected_fields: Option<&[(SymbolId, TypeId)]>,
    ) -> (Vec<(SymbolId, ExprId)>, Token) {
        self.advance();
        let expr_hook = self.parse_expr_hook;
        let mut provided = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "field initializer");
            let f_sym = self.intern_at(f_idx);
            let val = if self.peek().kind == TokenKind::Colon {
                self.advance();
                let prev_exp_float = self.expected_float_ty;
                let prev_exp_int = self.expected_int_ty;
                let prev_exp_ptr = self.expected_ptr_ty;
                let prev_exp_atomic = self.expected_atomic_ty;
                let field_ty = expected_fields.and_then(|fs| {
                    fs.iter().find(|&&(k, _)| k == f_sym).map(|&(_, ty)| ty)
                });
                self.expected_float_ty = if field_ty == Some(TypeId::F32) {
                    Some(TypeId::F32)
                } else {
                    None
                };
                self.expected_int_ty = field_ty.filter(|&t| Self::is_64bit_int_ty(t));
                self.expected_ptr_ty = field_ty.filter(|t| t.is_raw_ptr());
                self.expected_atomic_ty = field_ty.filter(|t| t.atomic_info().is_some());
                let v = expr_hook(self, 0);
                self.expected_float_ty = prev_exp_float;
                self.expected_int_ty = prev_exp_int;
                self.expected_ptr_ty = prev_exp_ptr;
                self.expected_atomic_ty = prev_exp_atomic;
                v
            } else {
                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
            };
            provided.push((f_sym, val));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (provided, rb)
    }

    pub(super) fn parse_union_init_body(
        &mut self,
        uidx: usize,
        union_sym: SymbolId,
        start_span: Span,
    ) -> ExprId {
        let field_types: Vec<(SymbolId, TypeId)> = self
            .table
            .cold
            .union_def(uidx)
            .map(|ud| ud.fields.iter().map(|f| (f.name, f.ty)).collect())
            .unwrap_or_default();
        let (provided, rb) = self.parse_struct_field_inits(Some(&field_types));
        let full_span = Span::new(start_span.start, rb.span.end);
        if provided.len() != 1 {
            self.errors.push(ParseError {
                message: "union literal must initialize exactly one field".to_string(),
                span: full_span,
            });
        }
        let (field, value) = provided.into_iter().next().unwrap_or_else(|| {
            let fallback_f = field_types
                .first()
                .map(|&(f, _)| f)
                .unwrap_or(SymbolId::NONE);
            let zero = self.table.pod.push_expr(ExprView::IntLit(0), full_span);
            (fallback_f, zero)
        });
        self.table.pod.push_expr(
            ExprView::UnionInit {
                union_name: union_sym,
                field,
                value,
            },
            full_span,
        )
    }

    pub(super) fn try_lower_intrinsic_call(
        &mut self,
        full_name: &str,
        explicit_targs: &[String],
        args: &[ExprId],
        span: Span,
    ) -> Option<ExprId> {
        if args.is_empty()
            && explicit_targs.len() == 1
            && matches!(
                full_name,
                "size_of" | "mem::size_of" | "core::mem::size_of" | "std::mem::size_of"
            )
        {
            let ty = self.parse_type_from_str(&explicit_targs[0]);
            return Some(self.table.pod.push_expr(ExprView::SizeOf(ty), span));
        }
        if args.is_empty()
            && explicit_targs.len() == 1
            && matches!(
                full_name,
                "align_of" | "mem::align_of" | "core::mem::align_of" | "std::mem::align_of"
            )
        {
            let ty = self.parse_type_from_str(&explicit_targs[0]);
            return Some(self.table.pod.push_expr(ExprView::AlignOf(ty), span));
        }
        if args.is_empty()
            && matches!(
                full_name,
                "core::ptr::null"
                    | "ptr::null"
                    | "std::ptr::null"
                    | "core::ptr::null_mut"
                    | "ptr::null_mut"
                    | "std::ptr::null_mut"
            )
        {
            let is_mut = full_name.ends_with("_mut");
            if explicit_targs.len() == 1 {
                let inner = self.parse_type_from_str(&explicit_targs[0]);
                let ptr_ty = TypeId::raw_ptr_of(inner, is_mut);
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), span);
                return Some(
                    self.table
                        .pod
                        .push_expr(ExprView::Cast { expr: zero, ty: ptr_ty }, span),
                );
            }
            if let Some(exp_ty) = self.expected_ptr_ty.filter(|t| t.is_raw_ptr()) {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), span);
                return Some(
                    self.table
                        .pod
                        .push_expr(ExprView::Cast { expr: zero, ty: exp_ty }, span),
                );
            }
            let callee = self.table.symbols.intern(if is_mut {
                "core::ptr::null_mut"
            } else {
                "core::ptr::null"
            });
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start: 0,
                    arg_count: 0,
                },
                span,
            ));
        }
        None
    }
}
