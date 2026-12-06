//! Pratt expression driver and postfix operator loop for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, `parser`, `types`, `super::iter_chain`, and `super::primary`.

use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, Span, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{build_short_circuit_expr, token_binop_prec};

#[derive(Clone, Copy)]
enum PrefixOpKind {
    Bang,
    Minus,
    Star,
}

#[derive(Clone, Copy)]
enum InfixOpKind {
    ShortOr,
    ShortAnd,
    Range { inclusive: bool },
    Bin(BinaryOp),
}

#[derive(Clone)]
enum ExprFrame {
    Prefix {
        kind: PrefixOpKind,
        tok_span: Span,
    },
    Paren {
        open_span: Span,
        outer_min_prec: u8,
    },
    TupleElems {
        open_span: Span,
        elems: Vec<ExprId>,
        outer_min_prec: u8,
    },
    Infix {
        lhs: ExprId,
        op: InfixOpKind,
        op_span: Span,
        outer_min_prec: u8,
        outer_expected_float_ty: Option<TypeId>,
        outer_expected_int_ty: Option<TypeId>,
    },
}

enum ParseStep {
    ParseOperand { min_prec: u8 },
    AfterPostfix { expr: ExprId, min_prec: u8 },
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_expr(&mut self, initial_min_prec: u8) -> ExprId {
        let mut stack: Vec<ExprFrame> = Vec::new();
        let mut step = ParseStep::ParseOperand {
            min_prec: initial_min_prec,
        };

        loop {
            match step {
                ParseStep::ParseOperand { min_prec } => {
                    loop {
                        match self.peek().kind {
                            TokenKind::Bang => {
                                let t = self.advance();
                                stack.push(ExprFrame::Prefix {
                                    kind: PrefixOpKind::Bang,
                                    tok_span: t.span,
                                });
                            }
                            TokenKind::Minus => {
                                let t = self.advance();
                                stack.push(ExprFrame::Prefix {
                                    kind: PrefixOpKind::Minus,
                                    tok_span: t.span,
                                });
                            }
                            TokenKind::Star => {
                                let t = self.advance();
                                stack.push(ExprFrame::Prefix {
                                    kind: PrefixOpKind::Star,
                                    tok_span: t.span,
                                });
                            }
                            TokenKind::Amp
                                if self.peek_n(1).kind != TokenKind::KwMut
                                    && (self.peek_n(1).kind != TokenKind::Ident
                                        || matches!(
                                            self.peek_n(2).kind,
                                            TokenKind::ColonColon | TokenKind::LParen
                                        )) =>
                            {
                                self.advance();
                            }
                            _ => break,
                        }
                    }

                    if self.peek().kind == TokenKind::LParen
                        && self.peek_n(1).kind != TokenKind::RParen
                    {
                        let open_tok = self.advance();
                        stack.push(ExprFrame::Paren {
                            open_span: open_tok.span,
                            outer_min_prec: min_prec,
                        });
                        step = ParseStep::ParseOperand { min_prec: 0 };
                        continue;
                    }

                    let atom = self.parse_atom_no_prefix_no_paren();
                    step = ParseStep::AfterPostfix {
                        expr: atom,
                        min_prec,
                    };
                }
                ParseStep::AfterPostfix {
                    mut expr,
                    mut min_prec,
                } => {
                    expr = self.apply_postfix_loop(expr);
                    while let Some(ExprFrame::Prefix { kind, tok_span }) = stack.last().cloned() {
                        stack.pop();
                        expr = self.wrap_prefix_op(kind, tok_span, expr);
                    }

                    let next_step: ParseStep;
                    loop {
                        let cur = self.peek();
                        let simple_infix = if matches!(cur.kind, TokenKind::DotDot | TokenKind::DotDotEq)
                            && 1 >= min_prec
                            && (self.in_paren_args > 0
                                || stack.iter().any(|f| matches!(f, ExprFrame::Paren { .. })))
                            && !matches!(
                                self.peek_n(1).kind,
                                TokenKind::RParen
                                    | TokenKind::RBracket
                                    | TokenKind::Comma
                                    | TokenKind::Semi
                            )
                        {
                            Some((InfixOpKind::Range { inclusive: cur.kind == TokenKind::DotDotEq }, 2))
                        } else if cur.kind == TokenKind::PipePipe && 1 >= min_prec {
                            Some((InfixOpKind::ShortOr, 2))
                        } else if cur.kind == TokenKind::AmpAmp && 2 >= min_prec {
                            Some((InfixOpKind::ShortAnd, 3))
                        } else {
                            None
                        };
                        if let Some((op, next_min)) = simple_infix {
                            self.advance();
                            let outer_exp = self.expected_float_ty;
                            let outer_exp_int = self.expected_int_ty;
                            self.expected_float_ty = None;
                            self.expected_int_ty = None;
                            stack.push(ExprFrame::Infix {
                                lhs: expr,
                                op,
                                op_span: cur.span,
                                outer_min_prec: min_prec,
                                outer_expected_float_ty: outer_exp,
                                outer_expected_int_ty: outer_exp_int,
                            });
                            next_step = ParseStep::ParseOperand { min_prec: next_min };
                            break;
                        }
                        if let Some((op, prec)) = token_binop_prec(cur.kind) {
                            if prec >= min_prec {
                                self.advance();
                                let outer_exp = self.expected_float_ty;
                                let outer_exp_int = self.expected_int_ty;
                                let lhs_ty = self.resolve_expr_type(expr);
                                self.expected_float_ty = if lhs_ty == Some(TypeId::F32) {
                                    Some(TypeId::F32)
                                } else if self.expr_contains_unsuffixed_float(expr) {
                                    outer_exp
                                } else {
                                    None
                                };
                                self.expected_int_ty = if lhs_ty.is_some_and(Self::is_64bit_int_ty) {
                                    lhs_ty
                                } else if self.expr_contains_unsuffixed_int(expr) {
                                    outer_exp_int
                                } else {
                                    None
                                };
                                stack.push(ExprFrame::Infix {
                                    lhs: expr,
                                    op: InfixOpKind::Bin(op),
                                    op_span: cur.span,
                                    outer_min_prec: min_prec,
                                    outer_expected_float_ty: outer_exp,
                                    outer_expected_int_ty: outer_exp_int,
                                });
                                next_step = ParseStep::ParseOperand { min_prec: prec + 1 };
                                break;
                            }
                        }

                        match stack.pop() {
                            None => return expr,
                            Some(ExprFrame::Infix {
                                lhs,
                                op,
                                op_span,
                                outer_min_prec,
                                outer_expected_float_ty,
                                outer_expected_int_ty,
                            }) => {
                                self.expected_float_ty = outer_expected_float_ty;
                                self.expected_int_ty = outer_expected_int_ty;
                                let mut lhs_eff = lhs;
                                let mut rhs_eff = expr;
                                if matches!(op, InfixOpKind::Bin(_)) {
                                    let lty = self.resolve_expr_type(lhs_eff);
                                    let rty = self.resolve_expr_type(rhs_eff);
                                    if lty == Some(TypeId::F32) && rty == Some(TypeId::F64) {
                                        rhs_eff = self.retype_unsuffixed_float_to_f32(rhs_eff);
                                    } else if rty == Some(TypeId::F32) && lty == Some(TypeId::F64) {
                                        lhs_eff = self.retype_unsuffixed_float_to_f32(lhs_eff);
                                    } else if let Some(lt) = lty.filter(|&t| Self::is_64bit_int_ty(t)) {
                                        if rty.is_none_or(|t| !Self::is_64bit_int_ty(t)) {
                                            rhs_eff = self.retype_unsuffixed_int_to_64(rhs_eff, lt);
                                        }
                                    } else if let Some(rt) = rty.filter(|&t| Self::is_64bit_int_ty(t)) {
                                        if lty.is_none_or(|t| !Self::is_64bit_int_ty(t)) {
                                            lhs_eff = self.retype_unsuffixed_int_to_64(lhs_eff, rt);
                                        }
                                    }
                                }
                                let sp =
                                    Span::new(self.span_of(lhs_eff).start, self.span_of(rhs_eff).end);
                                expr = match op {
                                    InfixOpKind::ShortOr => build_short_circuit_expr(
                                        &mut self.table,
                                        true,
                                        lhs_eff,
                                        rhs_eff,
                                        op_span,
                                        sp,
                                    ),
                                    InfixOpKind::ShortAnd => build_short_circuit_expr(
                                        &mut self.table,
                                        false,
                                        lhs_eff,
                                        rhs_eff,
                                        op_span,
                                        sp,
                                    ),
                                    InfixOpKind::Range { inclusive } => {
                                        let cal = self.table.symbols.intern(if inclusive { "__rux_range_inclusive" } else { "__rux_range" });
                                        let (ls, ac) = self.table.pod.push_expr_list(&[lhs_eff, rhs_eff]);
                                        self.table.pod.push_expr(ExprView::Call { callee: cal, list_start: ls, arg_count: ac }, sp)
                                    }
                                    InfixOpKind::Bin(bop) => {
                                        if let Some(lang_call) =
                                            self.try_lower_lang_binop(bop, lhs_eff, rhs_eff, sp)
                                        {
                                            lang_call
                                        } else {
                                            let op =
                                                self.resolve_unsigned_binop(bop, lhs_eff, rhs_eff);
                                            self.table.pod.push_expr(
                                                ExprView::Binary {
                                                    op,
                                                    lhs: lhs_eff,
                                                    rhs: rhs_eff,
                                                },
                                                sp,
                                            )
                                        }
                                    }
                                };
                                min_prec = outer_min_prec;
                            }
                            Some(ExprFrame::Paren {
                                open_span,
                                outer_min_prec,
                            }) => {
                                if self.peek().kind == TokenKind::Comma {
                                    self.advance();
                                    if self.peek().kind == TokenKind::RParen {
                                        let rp = self.advance();
                                        let tup_expr = self.build_tuple_literal(
                                            vec![expr],
                                            Span::new(open_span.start, rp.span.end),
                                        );
                                        next_step = ParseStep::AfterPostfix {
                                            expr: tup_expr,
                                            min_prec: outer_min_prec,
                                        };
                                        break;
                                    }
                                    self.expected_float_ty = None;
                                    self.expected_int_ty = None;
                                    stack.push(ExprFrame::TupleElems {
                                        open_span,
                                        elems: vec![expr],
                                        outer_min_prec,
                                    });
                                    next_step = ParseStep::ParseOperand { min_prec: 0 };
                                    break;
                                }
                                self.expect(TokenKind::RParen, "`)`");
                                next_step = ParseStep::AfterPostfix {
                                    expr,
                                    min_prec: outer_min_prec,
                                };
                                break;
                            }
                            Some(ExprFrame::TupleElems {
                                open_span,
                                mut elems,
                                outer_min_prec,
                            }) => {
                                elems.push(expr);
                                if self.peek().kind == TokenKind::Comma {
                                    self.advance();
                                    if self.peek().kind != TokenKind::RParen {
                                        self.expected_float_ty = None;
                                        self.expected_int_ty = None;
                                        stack.push(ExprFrame::TupleElems {
                                            open_span,
                                            elems,
                                            outer_min_prec,
                                        });
                                        next_step = ParseStep::ParseOperand { min_prec: 0 };
                                        break;
                                    }
                                }
                                let rp = self.expect(TokenKind::RParen, "`)`");
                                let tup_expr = self.build_tuple_literal(
                                    elems,
                                    Span::new(open_span.start, rp.span.end),
                                );
                                next_step = ParseStep::AfterPostfix {
                                    expr: tup_expr,
                                    min_prec: outer_min_prec,
                                };
                                break;
                            }
                            Some(ExprFrame::Prefix { kind, tok_span }) => {
                                expr = self.wrap_prefix_op(kind, tok_span, expr);
                            }
                        }
                    }

                    step = next_step;
                }
            }
        }
    }

    fn expr_contains_unsuffixed_float(&self, expr: ExprId) -> bool {
        if self.unsuffixed_floats.contains_key(&expr) {
            return true;
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::UnaryNeg(inner)) => self.expr_contains_unsuffixed_float(inner),
            _ => false,
        }
    }

    fn expr_contains_unsuffixed_int(&self, expr: ExprId) -> bool {
        if self.unsuffixed_ints.contains(&expr) {
            return true;
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::UnaryNeg(inner)) => self.expr_contains_unsuffixed_int(inner),
            _ => false,
        }
    }

    fn wrap_prefix_op(&mut self, kind: PrefixOpKind, tok_span: Span, rhs: ExprId) -> ExprId {
        let sp = Span::new(tok_span.start, self.span_of(rhs).end);
        match kind {
            PrefixOpKind::Bang => {
                if let Some(rty) = self.resolve_expr_type(rhs).map(|t| t.strip_ref()).filter(|t| t.is_integer()) {
                    let is_unsuf = self.unsuffixed_ints.contains(&rhs);
                    let neg_one = self.table.pod.push_expr(ExprView::IntLit(-1), tok_span);
                    let mask = if rty == TypeId::I32 { neg_one }
                        else if Self::is_64bit_int_ty(rty) { self.push_int64_expr(u64::MAX, rty, tok_span) }
                        else { self.table.pod.push_expr(ExprView::Cast { expr: neg_one, ty: rty }, tok_span) };
                    let eid = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitXor, lhs: rhs, rhs: mask }, sp);
                    if is_unsuf { self.unsuffixed_ints.insert(eid); }
                    eid
                } else {
                    let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok_span);
                    self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: rhs, rhs: zero }, sp)
                }
            }
            PrefixOpKind::Minus => match self.table.pod.expr_node(rhs) {
                Some((ExprView::IntLit(v), _)) => {
                    let is_unsuf = self.unsuffixed_ints.remove(&rhs);
                    let eid = self.table.pod.push_expr(ExprView::IntLit(v.wrapping_neg()), sp);
                    if is_unsuf {
                        self.unsuffixed_ints.insert(eid);
                    }
                    eid
                }
                Some((ExprView::Int64Lit { is_unsigned, pool_idx }, _)) => {
                    let bits = self.table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(0);
                    let is_unsuf = self.unsuffixed_ints.remove(&rhs);
                    if is_unsuf
                        && bits == 0x8000_0000
                        && !self.expected_int_ty.is_some_and(Self::is_64bit_int_ty)
                    {
                        let eid = self.table.pod.push_expr(ExprView::IntLit(i32::MIN), sp);
                        self.unsuffixed_ints.insert(eid);
                        return eid;
                    }
                    let neg_pool = self.table.cold.intern_const64(Const64Kind::Int, bits.wrapping_neg());
                    let eid = self.table.pod.push_expr(
                        ExprView::Int64Lit {
                            is_unsigned,
                            pool_idx: neg_pool,
                        },
                        sp,
                    );
                    if is_unsuf {
                        self.unsuffixed_ints.insert(eid);
                    }
                    eid
                }
                Some((ExprView::Cast { expr: inner, ty }, _)) if Self::is_64bit_int_ty(ty) => {
                    if let Some((ExprView::Int64Lit { is_unsigned, pool_idx }, _)) =
                        self.table.pod.expr_node(inner)
                    {
                        let bits = self.table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(0);
                        let neg_pool = self.table.cold.intern_const64(Const64Kind::Int, bits.wrapping_neg());
                        let new_inner = self.table.pod.push_expr(
                            ExprView::Int64Lit {
                                is_unsigned,
                                pool_idx: neg_pool,
                            },
                            sp,
                        );
                        return self
                            .table
                            .pod
                            .push_expr(ExprView::Cast { expr: new_inner, ty }, sp);
                    }
                    self.table.pod.push_expr(ExprView::UnaryNeg(rhs), sp)
                }
                _ => self.table.pod.push_expr(ExprView::UnaryNeg(rhs), sp),
            },
            PrefixOpKind::Star => {
                if let Some((guard_pfx, _)) = self
                    .resolve_expr_type(rhs)
                    .and_then(|t| self.sync_guard_struct_info(t))
                {
                    return self.push_recv_call(&format!("{}::get", guard_pfx), rhs, &[], sp);
                }
                if let Some(arc_pfx) = self.resolve_expr_type(rhs).and_then(|t| {
                    let TypeKind::Struct(sidx) = t.strip_ref().classify() else {
                        return None;
                    };
                    let sname = self.table.symbols.resolve(self.table.structs.get(sidx)?.name);
                    (sname == "std::sync::Arc"
                        || sname.starts_with("std::sync::Arc_")
                        || sname == "Arc"
                        || sname.starts_with("Arc_"))
                    .then(|| sname.to_string())
                }) {
                    if self.has_method_or_template(&arc_pfx, "deref_inner") {
                        return self.push_recv_call(&format!("{}::deref_inner", arc_pfx), rhs, &[], sp);
                    }
                }
                self.table.pod.push_expr(ExprView::Deref(rhs), sp)
            }
        }
    }

    fn build_tuple_literal(&mut self, mut elems: Vec<ExprId>, sp: Span) -> ExprId {
        let exp_elems: Option<Vec<TypeId>> = self
            .expected_transmute_ty
            .and_then(|t| t.tuple_idx())
            .and_then(|i| self.table.cold.tuple_meta(i))
            .map(|m| m.elem_types.clone());
        let mut elem_types = Vec::with_capacity(elems.len());
        for (idx, el) in elems.iter_mut().enumerate() {
            if let Some(exp_ty) = exp_elems.as_ref().and_then(|v| v.get(idx).copied()) {
                *el = self.coerce_expr_for_expected_ty(*el, exp_ty, sp);
            }
            let el = *el;
            let mut ty = self.resolve_elem_expr_type_preserving_borrow(el).unwrap_or_else(|| {
                let base = self.infer_expr_type_hint(el);
                if let Some(bk) = self.infer_expr_borrow_hint(el) {
                    TypeId::ref_of_elem(base, bk)
                } else {
                    base
                }
            });
            if let Some((ExprView::Borrow { kind, target }, _)) = self.table.pod.expr_node(el) {
                if let Some(inner_bk) = self.ref_param_kinds.get(&target).copied() {
                    let inner = self
                        .resolve_expr_type(el)
                        .unwrap_or(TypeId::I32);
                    let target_ty = if inner.is_explicit_ref() {
                        inner
                    } else {
                        TypeId::ref_of_elem(inner, inner_bk)
                    };
                    ty = TypeId::ref_of_elem(target_ty, kind);
                }
            }
            elem_types.push(ty);
        }
        let tuple_ty = self.intern_tuple_type(elem_types, sp);
        let (list_start, list_len) = self.table.pod.push_expr_list(&elems);
        let eid = self.table.pod.push_expr(
            ExprView::TupleLit {
                list_start,
                list_len,
            },
            sp,
        );
        self.tuple_lit_types.insert(eid, tuple_ty);
        eid
    }

    pub(in crate::syntax) fn apply_postfix_loop(&mut self, mut expr: ExprId) -> ExprId {
        loop {
            match self.peek().kind {
                TokenKind::Question => {
                    let q_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, q_tok.span.end);
                    expr = self.table.pod.push_expr(ExprView::Try(expr), sp);
                }
                TokenKind::KwAs if !self.stop_postfix_at_as => {
                    let as_tok = self.advance();
                    let src_is_float = self.resolve_expr_type(expr).is_some_and(|t| t.is_float());
                    let sign_ext_shift = if src_is_float {
                        None
                    } else {
                        match self.peek_lex() {
                            "i8" => Some(24),
                            "i16" => Some(16),
                            _ => None,
                        }
                    };
                    let target_ty = self.parse_type();
                    let end = self
                        .tokens
                        .get(self.cursor.saturating_sub(1))
                        .map_or(as_tok.span.end, |t| t.span.end);
                    let sp = Span::new(self.span_of(expr).start, end);
                    if target_ty.is_dyn_fat_ptr() {
                        expr = self.coerce_expr_to_dyn(expr, target_ty, sp);
                        continue;
                    }
                    expr = self.table.pod.push_expr(
                        ExprView::Cast {
                            expr,
                            ty: target_ty,
                        },
                        sp,
                    );
                    if let Some(shift) = sign_ext_shift {
                        let sh = self.table.pod.push_expr(ExprView::IntLit(shift), sp);
                        let shl = self.table.pod.push_expr(
                            ExprView::Binary {
                                op: BinaryOp::Shl,
                                lhs: expr,
                                rhs: sh,
                            },
                            sp,
                        );
                        expr = self.table.pod.push_expr(
                            ExprView::Binary {
                                op: BinaryOp::Shr,
                                lhs: shl,
                                rhs: sh,
                            },
                            sp,
                        );
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    if let TokenKind::IntLit(tup_idx) = self.peek().kind {
                        let idx_tok = self.advance();
                        let field = self.table.symbols.intern(&format!("_{}", tup_idx));
                        let sp = Span::new(self.span_of(expr).start, idx_tok.span.end);
                        expr = self
                            .table
                            .pod
                            .push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                        continue;
                    }
                    let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "field or method name");
                    let mname = self.lex_at(f_idx).to_string();
                    if mname == "await"
                        && self.peek().kind != TokenKind::LParen
                        && !(self.peek().kind == TokenKind::ColonColon
                            && self.peek_n(1).kind == TokenKind::Lt)
                    {
                        expr = self.lower_await_postfix(expr, f_tok.span);
                        continue;
                    }
                    let method_targs = if self.peek().kind == TokenKind::ColonColon
                        && self.peek_n(1).kind == TokenKind::Lt
                    {
                        self.advance();
                        self.parse_angle_type_args()
                    } else {
                        Vec::new()
                    };
                    if self.peek().kind == TokenKind::LParen {
                        if let Some((ExprView::Call { callee, .. }, _)) =
                            self.table.pod.expr_node(expr)
                        {
                            if self.table.symbols.resolve(callee) == "__rux_env_args" {
                                let (args, rp_end) = self.parse_paren_args();
                                let sp = Span::new(self.span_of(expr).start, rp_end);
                                if mname == "len" && args.is_empty() {
                                    let argc_sym = self.table.symbols.intern("__rux_cli_argc");
                                    expr = self.table.pod.push_expr(
                                        ExprView::Call {
                                            callee: argc_sym,
                                            list_start: 0,
                                            arg_count: 0,
                                        },
                                        sp,
                                    );
                                    continue;
                                }
                                if mname == "collect" && args.is_empty() {
                                    expr = crate::syntax::sugar::emit_cli_args_collect(
                                        &mut self.table,
                                        &mut self.pending_stmts,
                                        &mut self.vec_vars,
                                        &mut self.synth_counter,
                                        sp,
                                    );
                                    continue;
                                }
                            }
                        }

                        if mname == "contains" {
                            if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(expr) {
                                if matches!(self.table.symbols.resolve(callee), "__rux_range" | "__rux_range_inclusive") {
                                    let (args, rp_end) = self.parse_paren_args();
                                    let sp = Span::new(self.span_of(expr).start, rp_end);
                                    if args.len() == 1 {
                                        if let Some(lowered) = self.try_lower_range_contains(expr, args[0], sp) {
                                            expr = lowered;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        if self.allow_for_iter
                            && mname == "iter"
                            && method_targs.is_empty()
                            && self.peek_n(1).kind == TokenKind::RParen
                            && self.peek_n(2).kind == TokenKind::LBrace
                            && self.is_map_expr(expr)
                        {
                            self.expect(TokenKind::LParen, "`(`");
                            self.expect(TokenKind::RParen, "`)`");
                            return expr;
                        }

                        if mname == "iter"
                            && method_targs.is_empty()
                            && self.peek_n(1).kind == TokenKind::RParen
                        {
                            if let Some(bt_res) = self.try_lower_btreeset_iter_chain(expr) {
                                expr = bt_res;
                                continue;
                            }
                        }

                        if self.allow_for_iter
                            && matches!(mname.as_str(), "chunks_exact" | "iter_mut")
                            && method_targs.is_empty()
                            && self.peek().kind == TokenKind::LParen
                        {
                            if let Some(coll) = self.try_parse_for_chunks_or_zip_pending(expr, &mname) {
                                return coll;
                            }
                        }

                        if matches!(mname.as_str(), "iter" | "enumerate" | "into_iter")
                            && method_targs.is_empty()
                            && self.peek_n(1).kind == TokenKind::RParen
                            && (self.is_vec_expr(expr)
                                || self.is_slice_expr(expr)
                                || self.is_array_expr(expr).is_some())
                        {
                            let starts_enumerated = mname == "enumerate";
                            let is_into_iter = mname == "into_iter";
                            if let Some(fused) =
                                self.try_parse_fused_iter_chain(expr, starts_enumerated, is_into_iter)
                            {
                                expr = fused;
                                continue;
                            }
                            if self.allow_for_iter {
                                if let Some(coll) =
                                    self.parse_for_iter_chain_pending(expr, starts_enumerated, is_into_iter)
                                {
                                    return coll;
                                }
                            }
                        }

                        let dyn_recv_ty = self
                            .resolve_elem_expr_type_preserving_borrow(expr)
                            .or_else(|| self.resolve_expr_type(expr))
                            .and_then(|t| {
                                if t.is_dyn_fat_ptr() {
                                    Some(t)
                                } else if t.is_explicit_ref() && t.strip_one_ref().is_dyn_fat_ptr() {
                                    Some(t.strip_one_ref())
                                } else {
                                    None
                                }
                            });
                        if let Some(d_ty) = dyn_recv_ty {
                            let expected_params =
                                self.dyn_call_expected_params(d_ty, &mname).unwrap_or_default();
                            let (args, rp_end) =
                                self.parse_paren_args_with_expected(&expected_params);
                            let sp = Span::new(self.span_of(expr).start, rp_end);
                            expr = self.lower_dyn_method_call(expr, d_ty, &mname, &args, sp);
                            continue;
                        }

                        let recv_ty = self.resolve_expr_type(expr).map(|t| t.strip_ref());
                        let expected_params = if recv_ty
                            .and_then(|t| t.strip_one_raw_ptr())
                            .is_some()
                            && mname == "write"
                        {
                            vec![recv_ty
                                .and_then(|t| t.strip_one_raw_ptr())
                                .map(|(inner, _)| inner)
                                .unwrap_or(TypeId::I32)]
                        } else if recv_ty == Some(TypeId::F32)
                            && matches!(mname.as_str(), "min" | "max")
                        {
                            vec![TypeId::F32]
                        } else if recv_ty.is_some_and(|t| t.is_integer())
                            && matches!(mname.as_str(), "min" | "max" | "clamp")
                        {
                            let it = recv_ty.unwrap_or(TypeId::I32);
                            if mname == "clamp" { vec![it, it] } else { vec![it] }
                        } else if let Some((inner_ty, _)) = recv_ty.and_then(|t| t.atomic_info()) {
                            match mname.as_str() {
                                "store" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and"
                                | "fetch_or" | "fetch_xor" => vec![inner_ty, TypeId::ORDERING],
                                "compare_exchange" | "compare_exchange_weak" => {
                                    vec![inner_ty, inner_ty, TypeId::ORDERING, TypeId::ORDERING]
                                }
                                _ => Vec::new(),
                            }
                        } else if let Some(sidx) = self.infer_expr_struct_idx(expr) {
                            let sname_opt = self
                                .table
                                .structs
                                .get(sidx)
                                .map(|sd| self.table.symbols.resolve(sd.name).to_string());
                            if let Some(sname) = sname_opt {
                                let _ = self.ensure_trait_default_method_monomorphized(&sname, &mname);
                                let key = format!("{}::{}", sname, mname);
                                self.lookup_fn_param_types(&key, true)
                            } else {
                                Vec::new()
                            }
                        } else if self.is_vec_expr(expr) && matches!(mname.as_str(), "push" | "resize") {
                            if let Some(TypeKind::Vec(elem_ty)) =
                                self.resolve_expr_type(expr).map(|t| t.strip_ref().classify())
                            {
                                if mname == "resize" { vec![TypeId::USIZE, elem_ty] } else { vec![elem_ty] }
                            } else {
                                Vec::new()
                            }
                        } else if matches!(
                            mname.as_str(),
                            "map" | "and_then" | "or_else" | "filter" | "map_or" | "map_or_else"
                            | "unwrap_or_else" | "map_err" | "any" | "all" | "find" | "is_some_and"
                            | "position" | "rposition" | "for_each" | "filter_map" | "flat_map"
                            | "take_while" | "sort_by_key" | "sort_by" | "retain"
                        ) {
                            let rt = self.resolve_expr_type(expr);
                            self.infer_enum_combinator_expected_params(expr, rt, &mname, self.span_of(expr))
                        } else {
                            Vec::new()
                        };
                        let (mut args, rp_end) = self.parse_paren_args_with_expected(&expected_params);
                        self.coerce_args_for_expected_params(&mut args, &expected_params);
                        let sp = Span::new(self.span_of(expr).start, rp_end);

                        if mname == "cast" && args.is_empty() {
                            if let Some((_, is_mut)) =
                                self.resolve_expr_type(expr).and_then(|t| t.strip_one_raw_ptr())
                            {
                                let target_ty = if method_targs.len() == 1 {
                                    let inner = self.parse_type_from_str(&method_targs[0]);
                                    Some(TypeId::raw_ptr_of(inner, is_mut))
                                } else {
                                    self.expected_ptr_ty.filter(|t| t.is_raw_ptr())
                                };
                                if let Some(ty) = target_ty {
                                    expr = self
                                        .table
                                        .pod
                                        .push_expr(ExprView::Cast { expr, ty }, sp);
                                    continue;
                                }
                            }
                        }

                        if let Some(lowered) = self.try_lower_builtin_method_call(
                            expr,
                            &mname,
                            &method_targs,
                            &args,
                            sp,
                        ) {
                            expr = lowered;
                            continue;
                        }
                        if let Some(full_recv_ty) = self.resolve_expr_type(expr) {
                            if let Some(lowered_async) = self.try_lower_async_primitive_method_call(
                                expr,
                                full_recv_ty,
                                &mname,
                                &args,
                                sp,
                            ) {
                                expr = lowered_async;
                                continue;
                            }
                        }
                        if let Some(eq_lowered) =
                            self.try_lower_scalar_eq_method(expr, &mname, &args, sp)
                        {
                            expr = eq_lowered;
                            continue;
                        }

                        let mut struct_prefix = self
                            .infer_expr_struct_idx(expr)
                            .and_then(|sidx| self.table.structs.get(sidx))
                            .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                            .or_else(|| {
                                if self.is_string_expr(expr) {
                                    Some("String".to_string())
                                } else if self.is_vec_expr(expr) {
                                    Some("Vec".to_string())
                                } else if self.is_map_expr(expr) {
                                    Some("HashMap".to_string())
                                } else if self.is_slice_expr(expr) {
                                    Some("str".to_string())
                                } else if self.is_array_expr(expr).is_some()
                                    && matches!(mname.as_str(), "as_ptr" | "as_mut_ptr")
                                {
                                    Some("Array".to_string())
                                } else {
                                    self.resolve_expr_type(expr).and_then(|ty| match ty.classify() {
                                        TypeKind::Enum(eidx) => self
                                            .table
                                            .enums
                                            .get(eidx)
                                            .map(|ed| self.table.symbols.resolve(ed.name).to_string()),
                                        TypeKind::Primitive(lbl)
                                            if (matches!(lbl, "f32" | "f64")
                                                || self.table.imports.is_empty())
                                                && !matches!(
                                                    lbl,
                                                    "?" | "T" | "Custom" | "&i32" | "&mut i32"
                                                ) =>
                                        {
                                            Some(lbl.to_string())
                                        }
                                        TypeKind::RawPtr { .. } => self
                                            .trait_impl_candidates
                                            .iter()
                                            .find(|c| c.target_ty == ty)
                                            .map(|c| c.target_prefix.clone()),
                                        _ => None,
                                    })
                                }
                            })
                            .or_else(|| {
                                let suffix = format!("::{}", mname);
                                if let Some(ref ctx) = self.current_impl {
                                    let cur_name = &ctx.target_name;
                                    let candidate = format!("{}::{}", cur_name, mname);
                                    if self.table.functions.iter().any(|f| {
                                        self.table.symbols.resolve(f.name) == candidate
                                    }) {
                                        return Some(cur_name.clone());
                                    }
                                }
                                let mut matches = self.table.functions.iter().filter_map(|f| {
                                    self.table
                                        .symbols
                                        .resolve(f.name)
                                        .strip_suffix(&suffix)
                                        .map(|s| s.to_string())
                                });
                                let first = matches.next()?;
                                if matches.next().is_none() {
                                    Some(first)
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| "Self".to_string());

                        if (struct_prefix == "std::sync::Arc"
                            || struct_prefix.starts_with("std::sync::Arc_")
                            || struct_prefix == "Arc"
                            || struct_prefix.starts_with("Arc_"))
                            && !self.has_method_or_template(&struct_prefix, &mname)
                            && self.has_method_or_template(&struct_prefix, "deref_inner")
                        {
                            expr = self.push_recv_call(&format!("{}::deref_inner", struct_prefix), expr, &[], sp);
                            if let Some(inner_pfx) = self
                                .infer_expr_struct_idx(expr)
                                .and_then(|sidx| self.table.structs.get(sidx))
                                .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                            {
                                struct_prefix = inner_pfx;
                            }
                        } else {
                            expr = self.try_deref_guard_for_method(expr, &mut struct_prefix, &mname, sp);
                        }

                        let _ = self.ensure_trait_default_method_monomorphized(&struct_prefix, &mname);
                        if mname == "clone"
                            && args.is_empty()
                            && !self.has_method_or_template(&struct_prefix, "clone")
                            && self
                                .resolve_expr_type(expr)
                                .is_some_and(|t| self.is_copy_type_syntax(t))
                        {
                            continue;
                        }
                        let method_key = format!("{}::{}", struct_prefix, mname);
                        let call_name = self
                            .try_monomorphize_fn_call(&method_key, &method_targs, &args)
                            .unwrap_or(method_key);
                        expr = self.push_recv_call(&call_name, expr, &args, sp);
                    } else {
                        let sp = Span::new(self.span_of(expr).start, f_tok.span.end);
                        expr = self.try_deref_guard_for_field(expr, &mname, sp);
                        let field = self.intern_at(f_idx);
                        expr = self.table.pod.push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                    }
                }
                TokenKind::LBracket => {
                    let lbr = self.advance();
                    let base_start = self.span_of(expr).start;
                    let prev_in_paren = self.in_paren_args;
                    self.in_paren_args = 0;
                    let bracket_res = self.parse_bracket_range_or_index(expr, base_start, lbr.span);
                    self.in_paren_args = prev_in_paren;
                    match bracket_res {
                        Ok(sub_expr) => {
                            expr = sub_expr;
                        }
                        Err((index, rb)) => {
                            let sp = Span::new(base_start, rb.span.end);
                            expr = self.lower_index_postfix(expr, index, sp);
                        }
                    }
                }
                TokenKind::LParen => {
                    if let Some((c_eid, c_bind)) = self.last_closure_expr.clone() {
                        if c_eid == expr {
                            self.last_closure_expr = None;
                            let (args, rp_end) = self.parse_paren_args();
                            let sp = Span::new(self.span_of(expr).start, rp_end);
                            let mut full = Vec::with_capacity(1 + args.len());
                            let target_name = if let Some(ref adapter) = c_bind.fn_ptr_adapter {
                                adapter.as_str()
                            } else {
                                if c_bind.env_struct_idx.is_some() {
                                    full.push(expr);
                                }
                                c_bind.fn_name.as_str()
                            };
                            full.extend_from_slice(&args);
                            let callee_sym = self.table.symbols.intern(target_name);
                            let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
                            expr = self.table.pod.push_expr(
                                ExprView::Call {
                                    callee: callee_sym,
                                    list_start,
                                    arg_count,
                                },
                                sp,
                            );
                            continue;
                        }
                    }
                    if let Some(expr_ty) = self.resolve_expr_type(expr) {
                        if let Some(sig_idx) = expr_ty.fn_ptr_idx() {
                            let expected = self
                                .table
                                .cold
                                .fn_ptr_sig(sig_idx)
                                .map(|s| s.param_types.clone())
                                .unwrap_or_default();
                            let (mut args, rp_end) = self.parse_paren_args_with_expected(&expected);
                            self.coerce_args_for_expected_params(&mut args, &expected);
                            let sp = Span::new(self.span_of(expr).start, rp_end);
                            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                            expr = self.table.pod.push_expr(
                                ExprView::FnPtrCall {
                                    fn_expr: expr,
                                    list_start,
                                    arg_count,
                                },
                                sp,
                            );
                            continue;
                        }
                        let closure_call_name = if let Some(cidx) = expr_ty.closure_idx() {
                            self.table.cold.closure_meta(cidx).map(|m| {
                                let nm = if m.call_fn_name != crate::core::SymbolId::NONE {
                                    m.call_fn_name
                                } else if m.call_mut_fn_name != crate::core::SymbolId::NONE {
                                    m.call_mut_fn_name
                                } else {
                                    m.call_once_fn_name
                                };
                                self.table.symbols.resolve(nm).to_string()
                            })
                        } else if let TypeKind::Struct(sidx) = expr_ty.classify() {
                            self.closure_env_by_struct
                                .get(&sidx)
                                .map(|(_, _, nm)| nm.clone())
                        } else {
                            None
                        };
                        if let Some(call_name) = closure_call_name {
                            let (args, rp_end) = self.parse_paren_args();
                            let sp = Span::new(self.span_of(expr).start, rp_end);
                            expr = self.push_recv_call(&call_name, expr, &args, sp);
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        expr
    }

    pub(in crate::syntax) fn sync_guard_struct_info(&self, ty: TypeId) -> Option<(String, TypeId)> {
        let TypeKind::Struct(sidx) = ty.strip_ref().classify() else {
            return None;
        };
        let sd = self.table.structs.get(sidx)?;
        let sname = self.table.symbols.resolve(sd.name);
        let short = sname.rsplit("::").next().unwrap_or(sname);
        let trimmed = short.strip_prefix("__").unwrap_or(short);
        if trimmed.starts_with("MutexGuard")
            || trimmed.starts_with("RwLockReadGuard")
            || trimmed.starts_with("RwLockWriteGuard")
        {
            let inner_ty = sd
                .fields
                .get(1)
                .and_then(|f| f.ty.strip_one_raw_ptr())
                .map(|(inner, _)| inner)
                .unwrap_or(TypeId::I32);
            Some((sname.to_string(), inner_ty))
        } else {
            None
        }
    }
}
