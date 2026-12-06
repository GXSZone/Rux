//! Assignment and L-value parsing (deref, field, index, path-field, and tail
//! expression statements) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `macro_exp`, `state`, `parser`, and `expr` (never referencing `stmt::mod`).

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{ParseError, PodParser};
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    fn parse_rhs_with_expected_lhs_ty(&mut self, lhs_ty: Option<TypeId>) -> ExprId {
        let prev_float = self.expected_float_ty;
        let prev_int = self.expected_int_ty;
        let prev_ptr = self.expected_ptr_ty;
        let prev_transmute = self.expected_transmute_ty;
        self.expected_float_ty = if lhs_ty == Some(TypeId::F32) {
            Some(TypeId::F32)
        } else {
            None
        };
        self.expected_int_ty = lhs_ty.filter(|&t| Self::is_64bit_int_ty(t));
        self.expected_ptr_ty = lhs_ty.filter(|t| t.is_raw_ptr());
        self.expected_transmute_ty = lhs_ty.filter(|&t| t != TypeId::UNKNOWN);
        let rhs = self.parse_expr(0);
        self.expected_float_ty = prev_float;
        self.expected_int_ty = prev_int;
        self.expected_ptr_ty = prev_ptr;
        self.expected_transmute_ty = prev_transmute;
        if let Some(target_ty) = lhs_ty {
            return self.coerce_expr_for_expected_ty(rhs, target_ty, self.span_of(rhs));
        }
        rhs
    }

    fn build_compound_value(
        &mut self,
        op_kind: TokenKind,
        lhs_read: ExprId,
        rhs: ExprId,
        start_pos: u32,
    ) -> ExprId {
        let Some(raw_bop) = Self::compound_binop_for_token(op_kind) else {
            return rhs;
        };
        let lhs_ty = self.resolve_expr_type(lhs_read);
        let eff_rhs = if lhs_ty == Some(TypeId::F32) {
            self.retype_unsuffixed_float_to_f32(rhs)
        } else if let Some(t) = lhs_ty.filter(|&t| Self::is_64bit_int_ty(t)) {
            self.retype_unsuffixed_int_to_64(rhs, t)
        } else {
            rhs
        };
        let bop = self.resolve_unsigned_binop(raw_bop, lhs_read, eff_rhs);
        self.table.pod.push_expr(
            ExprView::Binary {
                op: bop,
                lhs: lhs_read,
                rhs: eff_rhs,
            },
            Span::new(start_pos, self.span_of(eff_rhs).end),
        )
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
                    if self.resolve_expr_type(inner).is_some_and(|t| t.is_raw_ptr())
                        || matches!(
                            self.table.pod.expr_node(inner).map(|(v, _)| v),
                            Some(
                                ExprView::Call { .. }
                                    | ExprView::Cast { .. }
                                    | ExprView::RawAddrOf { .. }
                                    | ExprView::Deref(_)
                            )
                        )
                    {
                        return true;
                    }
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

    fn is_raw_deref_lvalue(&self, mut expr: ExprId) -> bool {
        for _ in 0..32 {
            let Some((view, _)) = self.table.pod.expr_node(expr) else {
                return false;
            };
            match view {
                ExprView::Deref(inner) => {
                    if let Some(ty) = self.resolve_expr_type(inner) {
                        if ty.is_raw_ptr() {
                            return true;
                        }
                        if ty.is_explicit_ref() {
                            return false;
                        }
                    }
                    if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(inner) {
                        if self.ref_params.contains(&sym) {
                            return false;
                        }
                        return self
                            .resolve_sym_type_with_overrides(sym, &HashMap::new())
                            .is_some_and(|t| t.is_raw_ptr());
                    }
                    return !matches!(
                        self.table.pod.expr_node(inner).map(|(v, _)| v),
                        Some(ExprView::ArrayIndex { .. })
                    );
                }
                ExprView::FieldAccess { base, .. } | ExprView::SliceIndex { base, .. } => {
                    expr = base;
                }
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
            && Self::is_assign_or_compound_token(self.peek().kind)
            && self.is_valid_deref_lvalue(lhs)
        {
            let op_tok = self.advance();
            let lhs_ty = self.resolve_expr_type(lhs);
            let rhs = self.parse_rhs_with_expected_lhs_ty(lhs_ty);
            out.extend(self.pending_stmts.drain(..));
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_sp = Span::new(start_span.start, semi.span.end);
            let is_raw = self.is_raw_deref_lvalue(lhs);
            if !is_raw {
                if let Some((ExprView::Deref(inner), _)) = self.table.pod.expr_node(lhs) {
                    if let Some((ExprView::Var(target), inner_sp)) =
                        self.table.pod.expr_node(inner)
                    {
                        let value = if Self::compound_binop_for_token(op_tok.kind).is_some() {
                            let ptr_var =
                                self.table.pod.push_expr(ExprView::Var(target), inner_sp);
                            let deref_lhs = self
                                .table
                                .pod
                                .push_expr(ExprView::Deref(ptr_var), self.span_of(lhs));
                            self.build_compound_value(
                                op_tok.kind,
                                deref_lhs,
                                rhs,
                                start_span.start,
                            )
                        } else {
                            rhs
                        };
                        out.push((StmtView::DerefAssign { target, value }, full_sp));
                        return;
                    }
                }
            }
            let value = if Self::compound_binop_for_token(op_tok.kind).is_some() {
                let lhs_read = self.clone_lvalue_expr(lhs);
                self.build_compound_value(op_tok.kind, lhs_read, rhs, start_span.start)
            } else {
                rhs
            };
            if is_raw {
                out.push((
                    StmtView::RawDerefAssign {
                        ptr_expr: lhs,
                        value,
                    },
                    full_sp,
                ));
            } else {
                out.push((
                    StmtView::PathFieldAssign {
                        target_expr: lhs,
                        value,
                    },
                    full_sp,
                ));
            }
            return;
        }

        self.pending_stmts.truncate(saved_pending_len);
        self.errors.truncate(saved_err_len);
        self.cursor = saved_cursor;
        self.parse_tail_or_expr_stmt(out);
    }

    pub(super) fn parse_deref_assign_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        if !Self::is_ident_like(self.peek_n(1).kind) {
            self.parse_paren_lvalue_or_expr_stmt(out);
            return;
        }
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let saved_pending_len = self.pending_stmts.len();
        let st = self.advance();
        let (ptr_tok, ptr_idx) = self.expect_idx(TokenKind::Ident, "pointer variable");
        let target = self.intern_at(ptr_idx);
        let mut segs: Vec<(bool, SymbolId, ExprId, Span)> = Vec::new();
        while !self.is_eof() {
            if self.peek().kind == TokenKind::Dot
                && matches!(self.peek_n(1).kind, TokenKind::Ident | TokenKind::IntLit(_))
            {
                if self.peek_n(1).kind == TokenKind::Ident && self.peek_n(2).kind == TokenKind::LParen
                {
                    break;
                }
                self.advance();
                let (f_tok, f_idx) = self.advance_idx();
                let field = match f_tok.kind {
                    TokenKind::IntLit(tup_idx) => {
                        self.table.symbols.intern(&format!("_{}", tup_idx))
                    }
                    _ => self.intern_at(f_idx),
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
        if !Self::is_assign_or_compound_token(self.peek().kind) {
            self.pending_stmts.truncate(saved_pending_len);
            self.errors.truncate(saved_err_len);
            self.cursor = saved_cursor;
            self.parse_paren_lvalue_or_expr_stmt(out);
            return;
        }
        let assign_op = self.advance();
        let target_sym_ty = self.resolve_sym_type_with_overrides(target, &HashMap::new());
        let guard_info = target_sym_ty.and_then(|t| self.sync_guard_struct_info(t));
        let is_raw_ptr = target_sym_ty.is_some_and(|t| t.is_raw_ptr());
        let target_ty = if let Some((_, inner_ty)) = guard_info {
            Some(inner_ty)
        } else {
            target_sym_ty.map(|t| {
                if let Some((inner, _)) = t.strip_one_raw_ptr() {
                    inner
                } else {
                    t.strip_ref()
                }
            })
        };
        let rhs = self.parse_rhs_with_expected_lhs_ty(if segs.is_empty() { target_ty } else { None });
        out.extend(self.pending_stmts.drain(..));
        if segs.is_empty() {
            if let Some((guard_pfx, _)) = guard_info {
                let g_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                let value = if Self::compound_binop_for_token(assign_op.kind).is_some() {
                    let g_read = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                    let lhs_val = self.push_recv_call(&format!("{}::get", guard_pfx), g_read, &[], ptr_tok.span);
                    self.build_compound_value(assign_op.kind, lhs_val, rhs, st.span.start)
                } else {
                    rhs
                };
                let semi = self.expect(TokenKind::Semi, "`;`");
                let full_sp = Span::new(st.span.start, semi.span.end);
                let set_call = self.push_recv_call(&format!("{}::set", guard_pfx), g_var, &[value], full_sp);
                out.push((StmtView::Expr(set_call), full_sp));
                return;
            }
            let value = if Self::compound_binop_for_token(assign_op.kind).is_some() {
                let ptr_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                let deref_lhs = self.table.pod.push_expr(ExprView::Deref(ptr_var), ptr_tok.span);
                self.build_compound_value(assign_op.kind, deref_lhs, rhs, st.span.start)
            } else {
                rhs
            };
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_sp = Span::new(st.span.start, semi.span.end);
            if is_raw_ptr {
                let ptr_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                let deref_lhs = self
                    .table
                    .pod
                    .push_expr(ExprView::Deref(ptr_var), Span::new(st.span.start, ptr_tok.span.end));
                out.push((
                    StmtView::RawDerefAssign {
                        ptr_expr: deref_lhs,
                        value,
                    },
                    full_sp,
                ));
            } else {
                out.push((StmtView::DerefAssign { target, value }, full_sp));
            }
        } else {
            let inner = self.build_lvalue_expr(target, ptr_tok.span, &segs);
            let inner_ty = self.resolve_expr_type(inner);
            let is_raw_expr = inner_ty.is_some_and(|t| t.is_raw_ptr());
            let lspan = Span::new(st.span.start, self.span_of(inner).end);
            let target_expr = self.table.pod.push_expr(ExprView::Deref(inner), lspan);
            let value = if Self::compound_binop_for_token(assign_op.kind).is_some() {
                let inner_r = self.build_lvalue_expr(target, ptr_tok.span, &segs);
                let deref_lhs = self.table.pod.push_expr(ExprView::Deref(inner_r), lspan);
                self.build_compound_value(assign_op.kind, deref_lhs, rhs, st.span.start)
            } else {
                rhs
            };
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_sp = Span::new(st.span.start, semi.span.end);
            if is_raw_expr {
                out.push((
                    StmtView::RawDerefAssign {
                        ptr_expr: target_expr,
                        value,
                    },
                    full_sp,
                ));
            } else {
                out.push((
                    StmtView::PathFieldAssign { target_expr, value },
                    full_sp,
                ));
            }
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
            let macro_name = self.peek_lex().to_string();
            if matches!(macro_name.as_str(), "assert" | "assert_eq" | "assert_ne") {
                let kw = self.advance();
                self.parse_assert_macro(kw, &macro_name, out);
                return;
            }
            if matches!(macro_name.as_str(), "eprint" | "eprintln") {
                let kw = self.advance();
                let newline = macro_name == "eprintln";
                self.expand_upgraded_print_macro(kw, newline, true, out);
                return;
            }
            if macro_name == "thread_local" {
                let hook = self.parse_mono_items;
                self.parse_thread_local_macro(hook);
                return;
            }
        }

        let next_k = self.peek_n(1).kind;
        if Self::is_assign_or_compound_token(next_k) {
            let (t_tok, t_idx) = self.advance_idx();
            let target = self.intern_at(t_idx);
            let op_tok = self.advance();
            let target_ty = self
                .resolve_sym_type_with_overrides(target, &HashMap::new())
                .map(|t| t.strip_ref());
            let rhs = self.parse_rhs_with_expected_lhs_ty(target_ty);
            out.extend(self.pending_stmts.drain(..));
            let value =
                self.fold_compound_rhs(op_tok.kind, ExprView::Var(target), t_tok.span, rhs);
            if op_tok.kind == TokenKind::Eq && self.inferred_let_vars.contains(&target) {
                if let Some(crate::core::TypeKind::Enum(new_eidx)) = self.resolve_expr_type(value).map(|t| t.classify()) {
                    let new_name = self.table.symbols.resolve(self.table.enums[new_eidx].name);
                    let is_mono_builtin = new_name.starts_with("__Option_")
                        || new_name.starts_with("__Result_")
                        || new_name.starts_with("__Poll_");
                    let cur_is_bare = self.local_enums.get(&target).is_some_and(|&ce| {
                        matches!(
                            self.table.symbols.resolve(self.table.enums[ce].name),
                            "Option" | "Result" | "Poll"
                        )
                    });
                    if is_mono_builtin && cur_is_bare {
                        self.local_enums.insert(target, new_eidx);
                        self.scalar_var_types
                            .insert(target, TypeId::enum_type(new_eidx as u32));
                    }
                }
            }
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

            let (b_tok, b_idx) = self.advance_idx();
            let base = self.intern_at(b_idx);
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
                        let (f_tok, f_idx) = self.advance_idx();
                        let field = match f_tok.kind {
                            TokenKind::IntLit(tup_idx) => {
                                self.table.symbols.intern(&format!("_{}", tup_idx))
                            }
                            _ => self.intern_at(f_idx),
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
                && Self::is_assign_or_compound_token(self.peek().kind)
            {
                let op_tok = self.advance();
                let lvalue_probe = self.build_lvalue_expr(base, b_tok.span, &segs);
                let lvalue_ty = self.resolve_expr_type(lvalue_probe);
                let rhs = self.parse_rhs_with_expected_lhs_ty(lvalue_ty);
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
                    self.build_compound_value(op_tok.kind, lhs_read, rhs, b_tok.span.start)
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
        let prev_transmute = self.expected_transmute_ty;
        if !self.in_expr_block
            && self.expected_transmute_ty.is_none()
            && self.current_return_ty != TypeId::UNKNOWN
            && self.current_return_ty != TypeId::UNIT
        {
            self.expected_transmute_ty = Some(self.current_return_ty);
        }
        let expr = self.parse_expr(0);
        self.expected_transmute_ty = prev_transmute;
        out.extend(self.pending_stmts.drain(..));
        if Self::is_assign_or_compound_token(self.peek().kind) {
            let (eq_tok, eq_idx) = self.advance_idx();
            let bad_op = self.lex_at(eq_idx).to_string();
            self.errors.push(ParseError {
                message: format!("Invalid or unsupported assignment target before `{}`", bad_op),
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
            if self.peek().kind == TokenKind::RBrace {
                self.last_stmt_is_unsemi_expr = true;
            }
            out.push((StmtView::Expr(expr), sp));
        } else {
            let ret_expr = if self.current_return_ty != TypeId::UNKNOWN {
                self.coerce_expr_for_expected_ty(expr, self.current_return_ty, sp)
            } else {
                expr
            };
            out.push((StmtView::Return(ret_expr), sp));
        }
    }

}
