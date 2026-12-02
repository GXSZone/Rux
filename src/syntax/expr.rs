//! Pratt expression parser, postfix/method dispatch, `match`/`if`/closure expressions
//! for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `macros`,
//! `sugar`, `generics`, `state`, `types`, `iter`, and `parser` (never referencing `stmt` or `items`).

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{build_closure_items, collect_closure_free_vars};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macros::{emit_format_string_builder, unescape_rust_str};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{
    build_ordered_struct_init, build_short_circuit_expr, emit_for_range_loop, emit_vec_push_stmt,
    ensure_builtin_enum, normalize_std_path, resolve_prelude_variant, token_binop_prec,
};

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
    Bin(BinaryOp),
}

#[derive(Clone, Copy)]
enum ExprFrame {
    Prefix {
        kind: PrefixOpKind,
        tok_span: Span,
    },
    Paren {
        open_span: Span,
        outer_min_prec: u8,
    },
    TupleSecond {
        open_span: Span,
        first: ExprId,
        outer_min_prec: u8,
    },
    Infix {
        lhs: ExprId,
        op: InfixOpKind,
        op_span: Span,
        outer_min_prec: u8,
    },
}

enum ParseStep {
    ParseOperand { min_prec: u8 },
    AfterPostfix { expr: ExprId, min_prec: u8 },
}

impl<'a> PodParser<'a> {
    pub(super) fn parse_expr(&mut self, initial_min_prec: u8) -> ExprId {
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
                    while let Some(ExprFrame::Prefix { kind, tok_span }) = stack.last().copied() {
                        stack.pop();
                        expr = self.wrap_prefix_op(kind, tok_span, expr);
                    }

                    let next_step: ParseStep;
                    loop {
                        let cur = self.peek();
                        if cur.kind == TokenKind::PipePipe && 1 >= min_prec {
                            self.advance();
                            stack.push(ExprFrame::Infix {
                                lhs: expr,
                                op: InfixOpKind::ShortOr,
                                op_span: cur.span,
                                outer_min_prec: min_prec,
                            });
                            next_step = ParseStep::ParseOperand { min_prec: 2 };
                            break;
                        }
                        if cur.kind == TokenKind::AmpAmp && 2 >= min_prec {
                            self.advance();
                            stack.push(ExprFrame::Infix {
                                lhs: expr,
                                op: InfixOpKind::ShortAnd,
                                op_span: cur.span,
                                outer_min_prec: min_prec,
                            });
                            next_step = ParseStep::ParseOperand { min_prec: 3 };
                            break;
                        }
                        if let Some((op, prec)) = token_binop_prec(cur.kind) {
                            if prec >= min_prec {
                                self.advance();
                                stack.push(ExprFrame::Infix {
                                    lhs: expr,
                                    op: InfixOpKind::Bin(op),
                                    op_span: cur.span,
                                    outer_min_prec: min_prec,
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
                            }) => {
                                let sp = Span::new(self.span_of(lhs).start, self.span_of(expr).end);
                                expr = match op {
                                    InfixOpKind::ShortOr => build_short_circuit_expr(
                                        &mut self.table,
                                        true,
                                        lhs,
                                        expr,
                                        op_span,
                                        sp,
                                    ),
                                    InfixOpKind::ShortAnd => build_short_circuit_expr(
                                        &mut self.table,
                                        false,
                                        lhs,
                                        expr,
                                        op_span,
                                        sp,
                                    ),
                                    InfixOpKind::Bin(bop) => self.table.pod.push_expr(
                                        ExprView::Binary {
                                            op: bop,
                                            lhs,
                                            rhs: expr,
                                        },
                                        sp,
                                    ),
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
                                        self.advance();
                                        next_step = ParseStep::AfterPostfix {
                                            expr,
                                            min_prec: outer_min_prec,
                                        };
                                        break;
                                    }
                                    stack.push(ExprFrame::TupleSecond {
                                        open_span,
                                        first: expr,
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
                            Some(ExprFrame::TupleSecond {
                                open_span,
                                first,
                                outer_min_prec,
                            }) => {
                                if self.peek().kind == TokenKind::Comma {
                                    self.advance();
                                }
                                let rp = self.expect(TokenKind::RParen, "`)`");
                                let tup_expr = self.build_tuple2_literal(
                                    first,
                                    expr,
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

    fn wrap_prefix_op(&mut self, kind: PrefixOpKind, tok_span: Span, rhs: ExprId) -> ExprId {
        let sp = Span::new(tok_span.start, self.span_of(rhs).end);
        match kind {
            PrefixOpKind::Bang => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok_span);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Eq,
                        lhs: rhs,
                        rhs: zero,
                    },
                    sp,
                )
            }
            PrefixOpKind::Minus => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok_span);
                self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Sub,
                        lhs: zero,
                        rhs,
                    },
                    sp,
                )
            }
            PrefixOpKind::Star => self.table.pod.push_expr(ExprView::Deref(rhs), sp),
        }
    }

    fn build_tuple2_literal(&mut self, first: ExprId, second: ExprId, sp: Span) -> ExprId {
        let mut ty_a = self.infer_expr_type_hint(first);
        if let Some((ExprView::Borrow { target, .. }, _)) = self.table.pod.expr_node(first) {
            if let Some(inner_bk) = self.ref_param_kinds.get(&target).copied() {
                ty_a = TypeId::ref_of_elem(ty_a, inner_bk);
            }
        }
        let bor_a = self.infer_expr_borrow_hint(first);
        let mut ty_b = self.infer_expr_type_hint(second);
        if let Some((ExprView::Borrow { target, .. }, _)) = self.table.pod.expr_node(second) {
            if let Some(inner_bk) = self.ref_param_kinds.get(&target).copied() {
                ty_b = TypeId::ref_of_elem(ty_b, inner_bk);
            }
        }
        let bor_b = self.infer_expr_borrow_hint(second);
        let sidx = self.ensure_tuple2_struct_with_borrows(ty_a, bor_a, ty_b, bor_b);
        let struct_name = self.table.structs[sidx].name;
        let (list_start, list_len) = self.table.pod.push_expr_list(&[first, second]);
        self.table.pod.push_expr(
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            },
            sp,
        )
    }

    pub(super) fn apply_postfix_loop(&mut self, mut expr: ExprId) -> ExprId {
        loop {
            match self.peek().kind {
                TokenKind::Question => {
                    let q_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, q_tok.span.end);
                    expr = self.table.pod.push_expr(ExprView::Try(expr), sp);
                }
                TokenKind::KwAs => {
                    self.advance();
                    let ty_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, ty_tok.span.end);
                    if ty_tok.lexeme(self.source) == "u8" {
                        let mask = self.table.pod.push_expr(ExprView::IntLit(0xFF), ty_tok.span);
                        expr = self.table.pod.push_expr(
                            ExprView::Binary {
                                op: BinaryOp::BitAnd,
                                lhs: expr,
                                rhs: mask,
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
                    let f_tok = self.expect(TokenKind::Ident, "field or method name");
                    let mname = f_tok.lexeme(self.source).to_string();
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
                                    expr = self.emit_cli_args_collect(sp);
                                    continue;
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
                            && (self.is_vec_expr(expr)
                                || self.is_slice_expr(expr)
                                || self.is_array_expr(expr).is_some())
                        {
                            if let Some(fused) = self.try_parse_fused_iter_chain(expr) {
                                expr = fused;
                                continue;
                            }
                            if self.allow_for_iter {
                                if let Some(coll) = self.parse_for_iter_chain_pending(expr) {
                                    return coll;
                                }
                            }
                        }

                        let (args, rp_end) = self.parse_paren_args();
                        let sp = Span::new(self.span_of(expr).start, rp_end);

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

                        let struct_prefix = self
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
                                } else {
                                    self.resolve_expr_type(expr).and_then(|ty| match ty.classify() {
                                        TypeKind::Enum(eidx) => self
                                            .table
                                            .enums
                                            .get(eidx)
                                            .map(|ed| self.table.symbols.resolve(ed.name).to_string()),
                                        TypeKind::Primitive(lbl)
                                            if self.table.imports.is_empty()
                                                && !matches!(
                                                    lbl,
                                                    "?" | "T" | "Custom" | "&i32" | "&mut i32"
                                                ) =>
                                        {
                                            Some(lbl.to_string())
                                        }
                                        _ => None,
                                    })
                                }
                            })
                            .or_else(|| {
                                let suffix = format!("::{}", mname);
                                if let Some((_, _, ref cur_name)) = self.current_impl {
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

                        let method_key = format!("{}::{}", struct_prefix, mname);
                        let call_name = self
                            .try_monomorphize_fn_call(&method_key, &method_targs, &args)
                            .unwrap_or(method_key);
                        expr = self.push_recv_call(&call_name, expr, &args, sp);
                    } else {
                        let field = self.intern_tok(f_tok);
                        let sp = Span::new(self.span_of(expr).start, f_tok.span.end);
                        expr = self
                            .table
                            .pod
                            .push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                    }
                }
                TokenKind::LBracket => {
                    let lbr = self.advance();
                    let base_start = self.span_of(expr).start;
                    match self.parse_bracket_range_or_index(expr, base_start, lbr.span) {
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
                            if c_bind.env_struct_idx.is_some() {
                                full.push(expr);
                            }
                            full.extend_from_slice(&args);
                            let callee_sym = self.table.symbols.intern(&c_bind.fn_name);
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
                    break;
                }
                _ => break,
            }
        }
        expr
    }

    fn parse_brace_block_expr(&mut self) -> (ExprId, u32) {
        let prev_in_expr_block = self.in_expr_block;
        self.in_expr_block = true;
        let saved_scope = self.save_lexical_scope();
        let block_hook = self.parse_stmt_block;
        let (mut stmts, blk_sp) = block_hook(self);
        self.restore_lexical_scope(saved_scope);
        self.in_expr_block = prev_in_expr_block;
        let expr = if stmts.is_empty() {
            self.table.pod.push_expr(ExprView::IntLit(0), blk_sp)
        } else if stmts.len() == 1 {
            if let StmtView::Expr(e) = stmts[0].0 {
                e
            } else {
                let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
                self.table.pod.push_expr(
                    ExprView::Block {
                        stmt_start,
                        stmt_len: stmt_len as u16,
                        tail: ExprId::NONE,
                    },
                    blk_sp,
                )
            }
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
        (expr, blk_sp.end)
    }

    fn parse_match_expr(&mut self, kw_tok: Token) -> ExprId {
        let scrutinee = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let mut arms: Vec<MatchArm> = Vec::new();
        let mut arm_mut_masks: Vec<u8> = Vec::new();
        let mut arm_ref_masks: Vec<u8> = Vec::new();
        let mut arm_type_hints: Vec<(ExprId, Option<TypeId>)> = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let pat_start = self.peek().span.start;
            let mut enum_name = SymbolId::NONE;
            let mut variant_name = SymbolId::NONE;
            let mut is_wildcard = false;
            let mut bindings = [SymbolId::NONE; 8];
            let mut binding_count = 0u8;
            let mut arm_mut_mask = 0u8;
            let mut arm_ref_mask = 0u8;

            match self.peek().kind {
                TokenKind::Ident if self.peek().lexeme(self.source) == "_" => {
                    self.advance();
                    is_wildcard = true;
                }
                TokenKind::IntLit(v) => {
                    self.advance();
                    variant_name = self.table.symbols.intern(&v.to_string());
                }
                TokenKind::Minus => {
                    self.advance();
                    if let TokenKind::IntLit(v) = self.peek().kind {
                        self.advance();
                        variant_name = self.table.symbols.intern(&(-v).to_string());
                    }
                }
                TokenKind::Ident => {
                    let (mut en, vn, bds, cnt, mm, rm) = self.parse_enum_pattern();
                    if en != SymbolId::NONE && self.lookup_enum(en).is_none() {
                        let en_str = self.table.symbols.resolve(en).to_string();
                        if let Some((_, ed)) = self.lookup_enum_by_name(&en_str) {
                            en = ed.name;
                        } else if let Some((ExprView::Var(ssym), _)) =
                            self.table.pod.expr_node(scrutinee)
                        {
                            if let Some(&eidx) = self.local_enums.get(&ssym) {
                                if let Some(ed) = self.table.enums.get(eidx) {
                                    en = ed.name;
                                }
                            }
                        }
                    }
                    enum_name = self.resolve_scrutinee_concrete_enum(scrutinee, en);
                    variant_name = vn;
                    bindings = bds;
                    binding_count = cnt;
                    arm_mut_mask = mm;
                    arm_ref_mask = rm;
                }
                _ => {
                    self.advance();
                    is_wildcard = true;
                }
            }

            self.expect(TokenKind::FatArrow, "`=>`");
            let mut saved_arm_bind = Vec::new();
            let arm_bind_infos = if !is_wildcard && binding_count > 0 {
                self.infer_arm_binding_types(
                    scrutinee,
                    enum_name,
                    variant_name,
                    binding_count as usize,
                )
            } else {
                Vec::new()
            };
            for bi in 0..(binding_count as usize).min(bindings.len()) {
                if bindings[bi] != SymbolId::NONE {
                    let (pty, is_bor_payload) = arm_bind_infos
                        .get(bi)
                        .copied()
                        .unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (arm_ref_mask & (1u8 << bi)) != 0;
                    let is_borrowed =
                        (is_bor_payload || is_ref_bind) && !self.is_copy_type_syntax(pty);
                    saved_arm_bind.push(self.save_and_bind_iter_var_borrowed(
                        bindings[bi],
                        pty,
                        is_borrowed,
                    ));
                }
            }
            let (body, arm_end) = if self.peek().kind == TokenKind::LBrace {
                self.parse_brace_block_expr()
            } else {
                let e = self.parse_expr(0);
                let end = self.span_of(e).end;
                (e, end)
            };
            let arm_body_ty = self.resolve_expr_type(body).or_else(|| {
                let body_leaf = match self.table.pod.expr_node(body).map(|(v, _)| v) {
                    Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                    _ => body,
                };
                if let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(body_leaf) {
                    let cnt = (binding_count as usize).min(bindings.len());
                    if let Some(bi) = (0..cnt).find(|&i| bindings[i] == bsym) {
                        return arm_bind_infos
                            .get(bi)
                            .map(|&(t, _)| t)
                            .filter(|&t| t != TypeId::UNKNOWN);
                    }
                }
                None
            });
            arm_type_hints.push((body, arm_body_ty));
            self.restore_iter_var_bindings(saved_arm_bind);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }

            arms.push(MatchArm {
                enum_name,
                variant_name,
                is_wildcard,
                bindings,
                binding_count,
                body,
                span: Span::new(pat_start, arm_end),
            });
            arm_mut_masks.push(arm_mut_mask);
            arm_ref_masks.push(arm_ref_mask);
        }

        let rb = self.expect(TokenKind::RBrace, "`}`");
        let full_span = Span::new(kw_tok.span.start, rb.span.end);
        let (arm_start, arm_count) = self
            .table
            .pod
            .push_match_arms_with_muts_and_refs(&arms, &arm_mut_masks, &arm_ref_masks);
        let match_eid = self.table.pod.push_expr(
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            },
            full_span,
        );
        self.record_match_hint_from_arm_types(match_eid, &arm_type_hints);
        match_eid
    }

    fn parse_atom_no_prefix_no_paren(&mut self) -> ExprId {
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit(v) => self.table.pod.push_expr(ExprView::IntLit(v), tok.span),
            TokenKind::KwTrue => self.table.pod.push_expr(ExprView::BoolLit(true), tok.span),
            TokenKind::KwFalse => self.table.pod.push_expr(ExprView::BoolLit(false), tok.span),
            TokenKind::StrLit => {
                let sym = self
                    .table
                    .symbols
                    .intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::StrLit(sym), tok.span)
            }
            TokenKind::ByteStrLit => {
                let sym = self
                    .table
                    .symbols
                    .intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::ByteStrLit(sym), tok.span)
            }
            TokenKind::KwMatch => self.parse_match_expr(tok),
            TokenKind::LBracket => self.parse_array_literal_expr(tok),
            TokenKind::Amp => self.parse_borrow_prefix_expr(tok),
            TokenKind::Pipe | TokenKind::PipePipe => {
                self.parse_closure_expr(tok, tok.kind == TokenKind::PipePipe)
            }
            TokenKind::KwMove => {
                let is_or = self.peek().kind == TokenKind::PipePipe;
                let pipe_tok = self.advance();
                self.parse_closure_expr(pipe_tok, is_or)
            }
            TokenKind::LParen => {
                if self.peek().kind == TokenKind::RParen {
                    let rp = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::IntLit(0),
                        Span::new(tok.span.start, rp.span.end),
                    );
                }
                self.table.pod.push_expr(ExprView::IntLit(0), tok.span)
            }
            TokenKind::KwIf => self.parse_if_expr(tok),
            TokenKind::Ident => self.parse_ident_or_path_expr(tok),
            _ => self.table.pod.push_expr(ExprView::IntLit(0), tok.span),
        }
    }

    fn parse_array_literal_expr(&mut self, tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::RBracket {
            let rb = self.advance();
            return self.table.pod.push_expr(
                ExprView::ArrayLit { list_start: 0, list_len: 0 },
                Span::new(tok.span.start, rb.span.end),
            );
        }
        let first = self.parse_expr(0);
        if self.peek().kind == TokenKind::Semi {
            self.advance();
            let n_tok = self.advance();
            let count = match n_tok.kind {
                TokenKind::IntLit(n) if n > 0 => n as usize,
                TokenKind::Ident => {
                    let s = self.intern_tok(n_tok);
                    self.const_values.get(&s).copied().unwrap_or(1).max(1) as usize
                }
                _ => 1,
            };
            let rb = self.expect(TokenKind::RBracket, "`]`");
            let items = vec![first; count];
            let (list_start, list_len) = self.table.pod.push_expr_list(&items);
            return self.table.pod.push_expr(
                ExprView::ArrayLit { list_start, list_len },
                Span::new(tok.span.start, rb.span.end),
            );
        }
        let mut items = vec![first];
        while self.peek().kind == TokenKind::Comma {
            self.advance();
            if self.peek().kind == TokenKind::RBracket {
                break;
            }
            items.push(self.parse_expr(0));
        }
        let rb = self.expect(TokenKind::RBracket, "`]`");
        self.unify_array_lit_enum_elems(&mut items);
        let (list_start, list_len) = self.table.pod.push_expr_list(&items);
        self.table.pod.push_expr(
            ExprView::ArrayLit { list_start, list_len },
            Span::new(tok.span.start, rb.span.end),
        )
    }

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
            let raw_end = self.parse_expr(0);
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

    fn parse_bracket_range_or_index(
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
        let first = self.parse_expr(0);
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

    fn assemble_borrow_path_expr(
        &mut self,
        target: SymbolId,
        target_span: Span,
        borrow_start: u32,
        segs: &[(bool, SymbolId, ExprId, Span)],
    ) -> ExprId {
        let mut expr = self.table.pod.push_expr(ExprView::Var(target), target_span);
        for (si, &(is_idx, fld, idx_e, seg_sp)) in segs.iter().enumerate() {
            let sp = Span::new(borrow_start, seg_sp.end);
            expr = if is_idx {
                if si == 0 && !self.slice_vars.contains(&target) {
                    self.table
                        .pod
                        .push_expr(ExprView::ArrayIndex { base: target, index: idx_e }, sp)
                } else {
                    self.table
                        .pod
                        .push_expr(ExprView::SliceIndex { base: expr, index: idx_e }, sp)
                }
            } else {
                self.table
                    .pod
                    .push_expr(ExprView::FieldAccess { base: expr, field: fld }, sp)
            };
        }
        expr
    }

    fn parse_borrow_prefix_expr(&mut self, tok: Token) -> ExprId {
        let kind = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            BorrowKind::Mutable
        } else {
            BorrowKind::Shared
        };
        if kind == BorrowKind::Shared
            && (self.peek().kind != TokenKind::Ident
                || matches!(self.peek_n(1).kind, TokenKind::ColonColon | TokenKind::LParen))
        {
            return self.parse_expr(11);
        }
        let t_tok = self.expect(TokenKind::Ident, "borrowed target");
        let target = self.intern_tok(t_tok);

        let mut segs: Vec<(bool, SymbolId, ExprId, Span)> = Vec::new();
        loop {
            if self.peek().kind == TokenKind::Dot {
                let next = self.peek_n(1);
                if !matches!(next.kind, TokenKind::Ident | TokenKind::IntLit(_)) {
                    break;
                }
                if next.kind == TokenKind::Ident
                    && matches!(self.peek_n(2).kind, TokenKind::LParen | TokenKind::ColonColon)
                {
                    break;
                }
                self.advance();
                let f_tok = self.advance();
                let field = match f_tok.kind {
                    TokenKind::IntLit(tup_idx) => self.table.symbols.intern(&format!("_{}", tup_idx)),
                    _ => self.intern_tok(f_tok),
                };
                segs.push((false, field, ExprId::NONE, f_tok.span));
            } else if segs.is_empty()
                && kind == BorrowKind::Shared
                && self.peek().kind == TokenKind::LBracket
                && self.map_vars.contains_key(&target)
            {
                let _lbr = self.advance();
                let base_expr = self.table.pod.push_expr(ExprView::Var(target), t_tok.span);
                let first = self.parse_expr(0);
                let rb = self.expect(TokenKind::RBracket, "`]`");
                return self.lower_index_postfix(
                    base_expr,
                    first,
                    Span::new(tok.span.start, rb.span.end),
                );
            } else if self.peek().kind == TokenKind::LBracket {
                let lbr = self.advance();
                let base_for_range =
                    self.assemble_borrow_path_expr(target, t_tok.span, tok.span.start, &segs);
                match self.parse_bracket_range_or_index(base_for_range, tok.span.start, lbr.span) {
                    Ok(sub_expr) => return sub_expr,
                    Err((first, rb)) => {
                        segs.push((true, SymbolId::NONE, first, rb.span));
                    }
                }
            } else {
                break;
            }
        }

        if segs.is_empty() {
            return self.table.pod.push_expr(
                ExprView::Borrow { kind, target },
                Span::new(tok.span.start, t_tok.span.end),
            );
        }

        let has_index = segs.iter().any(|&(is_idx, ..)| is_idx);
        if has_index {
            let full_sp = Span::new(tok.span.start, segs.last().unwrap().3.end);
            let loan_arg = if segs[0].0 {
                self.table.pod.push_expr(
                    ExprView::Borrow { kind, target },
                    Span::new(tok.span.start, t_tok.span.end),
                )
            } else {
                self.table.pod.push_expr(
                    ExprView::BorrowField {
                        kind,
                        base: target,
                        field: segs[0].1,
                    },
                    Span::new(tok.span.start, segs[0].3.end),
                )
            };
            let path_expr =
                self.assemble_borrow_path_expr(target, t_tok.span, tok.span.start, &segs);
            let callee = self.table.symbols.intern("__elem_borrow");
            let (list_start, arg_count) = self.table.pod.push_expr_list(&[loan_arg, path_expr]);
            return self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                full_sp,
            );
        }

        let mut expr = self.table.pod.push_expr(
            ExprView::BorrowField {
                kind,
                base: target,
                field: segs[0].1,
            },
            Span::new(tok.span.start, segs[0].3.end),
        );
        for &(_, fld, _, fsp) in &segs[1..] {
            expr = self.table.pod.push_expr(
                ExprView::FieldAccess {
                    base: expr,
                    field: fld,
                },
                Span::new(tok.span.start, fsp.end),
            );
        }
        expr
    }

    fn resolve_contextual_prelude_enum(
        &mut self,
        base_enum: &str,
        variant: &str,
        payloads: &[ExprId],
    ) -> SymbolId {
        let pfx = if base_enum == "Option" {
            "__Option_"
        } else {
            "__Result_"
        };
        if let Some(ref exp) = self.expected_struct_name {
            if exp == base_enum || exp.starts_with(pfx) {
                return self.table.symbols.intern(exp);
            }
        }
        if let TypeKind::Enum(eidx) = self.current_return_ty.classify() {
            if let Some(edef) = self.table.enums.get(eidx) {
                let ename = self.table.symbols.resolve(edef.name);
                if ename == base_enum || ename.starts_with(pfx) {
                    return edef.name;
                }
            }
        }
        if payloads.len() == 1 {
            if let Some(pty) = self.resolve_elem_expr_type_preserving_borrow(payloads[0]) {
                if pty != TypeId::I32 && pty != TypeId::UNKNOWN {
                    let eidx = if base_enum == "Option" {
                        self.ensure_option_enum(pty)
                    } else if variant == "Ok" {
                        self.ensure_result_enum(pty, TypeId::I32)
                    } else {
                        self.ensure_result_enum(TypeId::I32, pty)
                    };
                    return self.table.enums[eidx].name;
                }
            }
        }
        let eidx = ensure_builtin_enum(&mut self.table, base_enum);
        self.table.enums[eidx].name
    }

    fn ensure_builtin_call_result_enums(&mut self, cname: &str) {
        if cname == "__rux_fs_read_to_string" {
            let _ = self.ensure_result_enum(TypeId::STRING, TypeId::I32);
        } else if cname == "__rux_fs_read" {
            let _ = self.ensure_result_enum(TypeId::vec_of(TypeId::U8), TypeId::I32);
        } else if cname == "__rux_str_parse_i32" {
            let _ = ensure_builtin_enum(&mut self.table, "Result");
        }
    }

    fn parse_ident_or_path_expr(&mut self, tok: Token) -> ExprId {
        let raw_ident = tok.lexeme(self.source);
        if raw_ident == "format"
            && self.peek().kind == TokenKind::Bang
            && self.peek_n(1).kind == TokenKind::LParen
        {
            return self.parse_format_macro_expr(tok);
        }
        if raw_ident == "vec"
            && self.peek().kind == TokenKind::Bang
            && self.peek_n(1).kind == TokenKind::LBracket
        {
            return self.parse_vec_macro_expr(tok);
        }
        let mut resolved_ident: String = if raw_ident == "Self" {
            self.current_impl
                .as_ref()
                .map(|(_, _, n)| n.clone())
                .unwrap_or_else(|| "Self".to_string())
        } else {
            raw_ident.to_string()
        };
        if (resolved_ident == "Option" || resolved_ident == "Result")
            && self.peek().kind == TokenKind::ColonColon
        {
            let _ = ensure_builtin_enum(&mut self.table, &resolved_ident);
        }
        let mut explicit_targs: Vec<String> = Vec::new();
        if self.generic_templates.contains_key(&resolved_ident)
            && self.peek().kind == TokenKind::ColonColon
            && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            let targs = self.parse_angle_type_args();
            if let Some(mangled) = self.ensure_monomorphized(&resolved_ident, &targs) {
                resolved_ident = mangled;
            }
        } else if self.generic_templates.contains_key(&resolved_ident) {
            if let Some(ref exp) = self.expected_struct_name {
                let pfx = format!("{}__", resolved_ident);
                if exp.starts_with(&pfx) {
                    resolved_ident = exp.clone();
                }
            }
        } else if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            explicit_targs = self.parse_angle_type_args();
        }
        let mut sym = self.table.symbols.intern(&resolved_ident);

        if self.peek().kind == TokenKind::ColonColon {
            let mut segs = vec![resolved_ident.clone()];
            let mut last_end = tok.span.end;
            while self.peek().kind == TokenKind::ColonColon {
                if self.peek_n(1).kind == TokenKind::Lt {
                    self.advance();
                    explicit_targs = self.parse_angle_type_args();
                    continue;
                }
                self.advance();
                let sub_tok = self.expect(TokenKind::Ident, "path segment");
                last_end = sub_tok.span.end;
                segs.push(sub_tok.lexeme(self.source).to_string());
            }

            let resolved_segs = self.resolve_module_path(&segs);
            let final_segs = if resolved_segs.is_empty() {
                segs
            } else {
                resolved_segs
            };

            if final_segs.len() == 2 {
                if matches!(final_segs[0].as_str(), "Option" | "Result") {
                    let base_str = final_segs[0].clone();
                    let var_str = final_segs[1].clone();
                    let sub_sym = self.table.symbols.intern(&var_str);
                    let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), last_end)
                    };
                    let enum_sym =
                        self.resolve_contextual_prelude_enum(&base_str, &var_str, &payloads);
                    let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                    return self.table.pod.push_expr(
                        ExprView::EnumInit {
                            enum_name: enum_sym,
                            variant: sub_sym,
                            list_start,
                            payload_len: len.min(255) as u8,
                        },
                        Span::new(tok.span.start, end_p),
                    );
                }
                if let Some((_, ed)) = self.lookup_enum_by_name(&final_segs[0]) {
                    let enum_sym = ed.name;
                    let sub_sym = self.table.symbols.intern(&final_segs[1]);
                    let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), last_end)
                    };
                    let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                    return self.table.pod.push_expr(
                        ExprView::EnumInit {
                            enum_name: enum_sym,
                            variant: sub_sym,
                            list_start,
                            payload_len: len.min(255) as u8,
                        },
                        Span::new(tok.span.start, end_p),
                    );
                }
            }

            let joined_raw = final_segs.join("::");
            let expanded = if final_segs.len() >= 2 {
                if let Some(prefix_alias) = self.use_aliases.get(&final_segs[0]) {
                    format!("{}::{}", prefix_alias, final_segs[1..].join("::"))
                } else {
                    joined_raw
                }
            } else {
                joined_raw
            };
            let joined = normalize_std_path(&expanded, &self.std_fn_aliases);
            self.ensure_builtin_call_result_enums(&joined);
            if self.peek().kind == TokenKind::LParen {
                let (args, end_p) = self.parse_paren_args();
                let final_name = self
                    .try_monomorphize_fn_call(&joined, &explicit_targs, &args)
                    .unwrap_or(joined);
                let qual_sym = self.table.symbols.intern(&final_name);
                let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                return self.table.pod.push_expr(
                    ExprView::Call {
                        callee: qual_sym,
                        list_start,
                        arg_count,
                    },
                    Span::new(tok.span.start, end_p),
                );
            }
            let qual_sym = self.table.symbols.intern(&joined);
            if self.peek().kind == TokenKind::LBrace {
                if let Some((_, def)) = self.lookup_struct_by_name(&joined) {
                    let struct_sym = def.name;
                    let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                    return self.parse_struct_init_body(struct_sym, &expected, tok.span);
                }
            }
            return self
                .table
                .pod
                .push_expr(ExprView::Var(qual_sym), Span::new(tok.span.start, last_end));
        }

        if let Some((e_str, v_str, takes_payload)) = resolve_prelude_variant(&resolved_ident) {
            let var_sym = self.table.symbols.intern(v_str);
            let (payloads, end_pos) = if takes_payload && self.peek().kind == TokenKind::LParen {
                self.parse_paren_args()
            } else {
                (Vec::new(), tok.span.end)
            };
            let enum_sym = self.resolve_contextual_prelude_enum(e_str, v_str, &payloads);
            let (list_start, len) = self.table.pod.push_expr_list(&payloads);
            return self.table.pod.push_expr(
                ExprView::EnumInit {
                    enum_name: enum_sym,
                    variant: var_sym,
                    list_start,
                    payload_len: len.min(255) as u8,
                },
                Span::new(tok.span.start, end_pos),
            );
        }

        if self.peek().kind == TokenKind::LParen {
            let (mut args, end_p) = self.parse_paren_args();
            let callee_sym = if let Some(cbind) = self.closure_vars.get(&sym).cloned() {
                if cbind.env_struct_idx.is_some() {
                    let recv = self.table.pod.push_expr(ExprView::Var(sym), tok.span);
                    args.insert(0, recv);
                }
                self.table.symbols.intern(&cbind.fn_name)
            } else {
                let target_name = self.resolve_unqualified_call_name(&resolved_ident);
                let mono_name = self
                    .try_monomorphize_fn_call(&target_name, &explicit_targs, &args)
                    .unwrap_or(target_name);
                let norm_callee = normalize_std_path(&mono_name, &self.std_fn_aliases);
                self.ensure_builtin_call_result_enums(&norm_callee);
                self.table.symbols.intern(&norm_callee)
            };
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return self.table.pod.push_expr(
                ExprView::Call {
                    callee: callee_sym,
                    list_start,
                    arg_count,
                },
                Span::new(tok.span.start, end_p),
            );
        }

        if self.peek().kind == TokenKind::LBrace {
            if self.lookup_struct_by_name(&resolved_ident).is_none()
                && self.generic_templates.contains_key(&resolved_ident)
            {
                let (provided, rb) = self.parse_struct_field_inits();
                let param_cnt = self
                    .generic_templates
                    .get(&resolved_ident)
                    .map(|t| t.type_params.len())
                    .unwrap_or(1);
                let mut inferred_args = Vec::with_capacity(param_cnt);
                for idx in 0..param_cnt {
                    let ty_name = provided
                        .get(idx)
                        .map(|&(_, eid)| self.infer_expr_type_src(eid))
                        .unwrap_or_else(|| "i32".to_string());
                    inferred_args.push(ty_name);
                }
                if let Some(mangled) = self.ensure_monomorphized(&resolved_ident, &inferred_args) {
                    sym = self.table.symbols.intern(&mangled);
                }
                if let Some((_, def)) = self.lookup_struct(sym) {
                    let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                    return build_ordered_struct_init(
                        &mut self.table,
                        sym,
                        &expected,
                        &provided,
                        tok.span,
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
            } else if let Some((_, def)) = self.lookup_struct_by_name(&resolved_ident) {
                let struct_sym = def.name;
                let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                return self.parse_struct_init_body(struct_sym, &expected, tok.span);
            }
        }

        if let Some(&cval) = self.const_values.get(&sym) {
            return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
        }
        if !self.mod_stack.is_empty() {
            let qual_sym = self.table.symbols.intern(&self.qualify_in_mod(&resolved_ident));
            if let Some(&cval) = self.const_values.get(&qual_sym) {
                return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
            }
        }
        self.table.pod.push_expr(ExprView::Var(sym), tok.span)
    }

    fn parse_struct_field_inits(&mut self) -> (Vec<(SymbolId, ExprId)>, Token) {
        self.advance();
        let mut provided = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let f_tok = self.expect(TokenKind::Ident, "field initializer");
            let f_sym = self.intern_tok(f_tok);
            let val = if self.peek().kind == TokenKind::Colon {
                self.advance();
                self.parse_expr(0)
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

    fn parse_struct_init_body(
        &mut self,
        struct_sym: SymbolId,
        expected: &[SymbolId],
        start_span: Span,
    ) -> ExprId {
        let (provided, rb) = self.parse_struct_field_inits();
        build_ordered_struct_init(
            &mut self.table,
            struct_sym,
            expected,
            &provided,
            start_span,
            Span::new(start_span.start, rb.span.end),
        )
    }

    pub(super) fn parse_paren_args(&mut self) -> (Vec<ExprId>, u32) {
        self.advance();
        let mut args = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            args.push(self.parse_expr(0));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        (args, rp.span.end)
    }

    fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (parsed_enum_name, variant_name, bindings, binding_count, mut_mask, ref_mask) =
                self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let scrutinee = self.parse_expr(0);
            let enum_name = self.resolve_scrutinee_concrete_enum(scrutinee, parsed_enum_name);
            let bind_infos =
                self.infer_arm_binding_types(scrutinee, enum_name, variant_name, binding_count as usize);
            let mut saved_bind = Vec::new();
            for bi in 0..(binding_count as usize).min(bindings.len()) {
                if bindings[bi] != SymbolId::NONE {
                    let (bind_ty, is_bor_payload) = bind_infos
                        .get(bi)
                        .copied()
                        .unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                    let bind_borrowed =
                        (is_bor_payload || is_ref_bind) && !self.is_copy_type_syntax(bind_ty);
                    saved_bind.push(self.save_and_bind_iter_var_borrowed(
                        bindings[bi],
                        bind_ty,
                        bind_borrowed,
                    ));
                }
            }
            let (then_expr, rb_then_end) = if self.peek().kind == TokenKind::LBrace {
                self.parse_brace_block_expr()
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                let e = self.parse_expr(0);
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
                    let ex = self.parse_expr(0);
                    end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
                    ex
                }
            } else {
                self.table
                    .pod
                    .push_expr(ExprView::IntLit(0), Span::new(rb_then_end, rb_then_end))
            };
            let else_ty = self.resolve_expr_type(else_expr);
            let arms = [
                MatchArm {
                    enum_name,
                    variant_name,
                    is_wildcard: false,
                    bindings,
                    binding_count,
                    body: then_expr,
                    span: Span::new(pat_start, rb_then_end),
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 8],
                    binding_count: 0,
                    body: else_expr,
                    span: Span::new(rb_then_end, end_pos),
                },
            ];
            let (arm_start, arm_count) = self
                .table
                .pod
                .push_match_arms_with_muts_and_refs(&arms, &[mut_mask, 0], &[ref_mask, 0]);
            let match_eid = self.table.pod.push_expr(
                ExprView::Match {
                    scrutinee,
                    arm_start,
                    arm_count,
                },
                Span::new(kw_tok.span.start, end_pos),
            );
            self.record_match_hint_from_arm_types(match_eid, &[(then_expr, then_ty), (else_expr, else_ty)]);
            return match_eid;
        }
        let cond = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let then_expr = self.parse_expr(0);
        let rb_then = self.expect(TokenKind::RBrace, "`}`");
        let mut else_expr = ExprId::NONE;
        let mut has_else = false;
        let mut end_pos = rb_then.span.end;
        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                let next_kw = self.advance();
                else_expr = self.parse_if_expr(next_kw);
                has_else = true;
                end_pos = self.span_of(else_expr).end;
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                else_expr = self.parse_expr(0);
                has_else = true;
                end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
            }
        }
        self.table.pod.push_expr(
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            },
            Span::new(kw_tok.span.start, end_pos),
        )
    }

    fn parse_closure_expr(&mut self, start_tok: Token, empty_pipes: bool) -> ExprId {
        let mut params = Vec::new();
        let mut newly_added_params = Vec::new();
        if !empty_pipes {
            while !self.is_eof() && self.peek().kind != TokenKind::Pipe {
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let p_tok = self.expect(TokenKind::Ident, "closure parameter");
                let p_sym = self.intern_tok(p_tok);
                let p_ty = if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    self.parse_type()
                } else {
                    TypeId::I32
                };
                if self.scoped_scalars.insert(p_sym) {
                    newly_added_params.push(p_sym);
                }
                params.push((p_sym, p_ty));
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::Pipe, "`|`");
        }
        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            self.parse_type()
        } else {
            TypeId::I32
        };

        let (body_stmts, end_pos) = if self.peek().kind == TokenKind::LBrace {
            let block_hook = self.parse_stmt_block;
            let (stmts, sp) = block_hook(self);
            (stmts, sp.end)
        } else {
            let body_e = self.parse_expr(0);
            let e_sp = self.span_of(body_e);
            (vec![(crate::core::pod_ast::StmtView::Return(body_e), e_sp)], e_sp.end)
        };
        for p in newly_added_params {
            self.scoped_scalars.remove(&p);
        }

        let free_vars = collect_closure_free_vars(
            &self.table,
            &body_stmts,
            &params,
            &self.scoped_scalars,
        );
        let cid = self.synth_counter;
        self.synth_counter += 1;
        let full_sp = Span::new(start_tok.span.start, end_pos);
        let (binding, init_expr) = build_closure_items(
            &mut self.table,
            cid,
            params,
            return_ty,
            body_stmts,
            free_vars,
            full_sp,
        );
        self.last_closure_expr = Some((init_expr, binding));
        init_expr
    }

    fn parse_vec_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        self.advance(); // `[`
        let new_callee = self.table.symbols.intern("Vec::new");
        let init_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: new_callee,
                list_start: 0,
                arg_count: 0,
            },
            kw_tok.span,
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
        let rb = self.expect(TokenKind::RBracket, "`]`");
        let full_sp = Span::new(kw_tok.span.start, rb.span.end);
        let elem_ty = repeat_spec
            .and_then(|(v, _)| self.resolve_elem_expr_type_preserving_borrow(v))
            .or_else(|| {
                elems
                    .first()
                    .and_then(|&v| self.resolve_elem_expr_type_preserving_borrow(v))
            })
            .unwrap_or(TypeId::I32);
        let vec_sym = self.fresh_synth_sym("vec_lit");
        self.vec_vars.insert(vec_sym, elem_ty);
        self.pending_stmts.push((
            StmtView::Let {
                name: vec_sym,
                mutable: true,
                ty: TypeId::vec_of(elem_ty),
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
            let z = self.table.pod.push_expr(ExprView::IntLit(0), kw_tok.span);
            let push_st = emit_vec_push_stmt(&mut self.table, vec_sym, val_e, kw_tok.span);
            emit_for_range_loop(
                &mut self.table,
                i_s,
                c_s,
                e_s,
                z,
                cnt_e,
                false,
                vec![push_st],
                kw_tok.span,
                full_sp,
                &mut self.pending_stmts,
            );
        } else {
            for el in elems {
                let st = emit_vec_push_stmt(&mut self.table, vec_sym, el, kw_tok.span);
                self.pending_stmts.push(st);
            }
        }
        self.table.pod.push_expr(ExprView::Var(vec_sym), full_sp)
    }

    fn parse_format_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        self.expect(TokenKind::LParen, "`(`");
        let (fmt_str, fmt_span) = if self.peek().kind == TokenKind::StrLit {
            let ft = self.advance();
            (unescape_rust_str(ft.lexeme(self.source)), ft.span)
        } else {
            (String::new(), kw_tok.span)
        };
        let mut raw_args = Vec::new();
        while self.peek().kind == TokenKind::Comma {
            self.advance();
            if self.peek().kind == TokenKind::RParen {
                break;
            }
            raw_args.push(self.parse_expr(0));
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

    fn emit_cli_args_collect(&mut self, sp: Span) -> ExprId {
        let vec_sym = self.fresh_synth_sym("cli_args");
        let idx_sym = self.fresh_synth_sym("cli_i");
        let len_sym = self.fresh_synth_sym("cli_n");
        let item_sym = self.fresh_synth_sym("cli_s");

        let vec_new = self.table.symbols.intern("Vec::new");
        let init_vec = self.table.pod.push_expr(
            ExprView::Call {
                callee: vec_new,
                list_start: 0,
                arg_count: 0,
            },
            sp,
        );
        self.pending_stmts.push((
            StmtView::Let {
                name: vec_sym,
                mutable: true,
                ty: TypeId::vec_of(TypeId::STRING),
                init: init_vec,
            },
            sp,
        ));
        self.vec_vars.insert(vec_sym, TypeId::STRING);

        let argc_sym = self.table.symbols.intern("__rux_cli_argc");
        let argc_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: argc_sym,
                list_start: 0,
                arg_count: 0,
            },
            sp,
        );
        self.pending_stmts.push((
            StmtView::Let {
                name: len_sym,
                mutable: false,
                ty: TypeId::I32,
                init: argc_call,
            },
            sp,
        ));

        let zero = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        self.pending_stmts.push((
            StmtView::Let {
                name: idx_sym,
                mutable: true,
                ty: TypeId::I32,
                init: zero,
            },
            sp,
        ));

        let idx_cond = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let len_cond = self.table.pod.push_expr(ExprView::Var(len_sym), sp);
        let cond = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Lt,
                lhs: idx_cond,
                rhs: len_cond,
            },
            sp,
        );

        let idx_arg = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let cli_at = self.table.symbols.intern("__rux_cli_arg");
        let (ls, ac) = self.table.pod.push_expr_list(&[idx_arg]);
        let arg_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: cli_at,
                list_start: ls,
                arg_count: ac,
            },
            sp,
        );
        let vec_v = self.table.pod.push_expr(ExprView::Var(vec_sym), sp);
        let item_v = self.table.pod.push_expr(ExprView::Var(item_sym), sp);
        let push_sym = self.table.symbols.intern("Vec::push");
        let (pls, pac) = self.table.pod.push_expr_list(&[vec_v, item_v]);
        let push_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: push_sym,
                list_start: pls,
                arg_count: pac,
            },
            sp,
        );
        let idx_inc = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let one = self.table.pod.push_expr(ExprView::IntLit(1), sp);
        let next_idx = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: idx_inc,
                rhs: one,
            },
            sp,
        );
        let body = [
            (
                StmtView::Let {
                    name: item_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: arg_call,
                },
                sp,
            ),
            (StmtView::Expr(push_call), sp),
            (
                StmtView::Assign {
                    target: idx_sym,
                    value: next_idx,
                },
                sp,
            ),
        ];
        let (body_start, body_len) = self.table.pod.push_stmts(&body);
        self.pending_stmts.push((
            StmtView::While {
                cond,
                body_start,
                body_len,
            },
            sp,
        ));
        self.table.pod.push_expr(ExprView::Var(vec_sym), sp)
    }
}

#[cfg(test)]
mod tests {
    use crate::syntax::PodParser;

    #[test]
    fn test_parse_expr_140_nested_parens_and_ops_no_stack_overflow() {
        let mut expr = String::from("1");
        for _ in 0..145 {
            expr = format!("({} + 1)", expr);
        }
        let mut neg_expr = String::from("1");
        for _ in 0..145 {
            neg_expr = format!("-({})", neg_expr);
        }
        let src = format!(
            "fn deep() -> i32 {{ let a = {}; let b = {}; a + b }}\n",
            expr, neg_expr
        );
        let table = PodParser::parse_module(&src).expect("145-level nested expr must parse on default stack");
        assert_eq!(table.functions.len(), 1);
    }
}
