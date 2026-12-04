//! Statement parser (`let`, `const`, block) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `macro_exp`,
//! `sugar`, `state`, `parser`, `ty`, `expr`, `control`, and `lvalue` (never referencing `items` upward).

mod control;
mod lvalue;

use crate::core::pod_ast::{ConstDef, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macro_exp::legacy_builtin::{eval_const_expr, eval_const_expr64};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_vec_push_stmt};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "constant name");
        let short_sym = self.intern_at(name_idx);
        let qual_name = self.qualify_in_mod(self.lex_at(name_idx));
        let qual_sym = self.table.symbols.intern(&qual_name);
        let mut const_ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            const_ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let prev_exp_int = self.expected_int_ty;
        self.expected_int_ty = Self::is_64bit_int_ty(const_ty).then_some(const_ty);
        let expr = self.parse_expr(0);
        self.expected_int_ty = prev_exp_int;
        let semi = self.expect(TokenKind::Semi, "`;`");
        if Self::is_64bit_int_ty(const_ty) {
            let bits = eval_const_expr64(
                &self.table,
                &self.const_values,
                &self.const_int64_values,
                expr,
            );
            self.const_int64_values.insert(short_sym, (bits, const_ty));
            self.const_int64_values.insert(qual_sym, (bits, const_ty));
            self.table.constants.push(ConstDef {
                name: qual_sym,
                value: bits as i32,
                span: Span::new(kw.span.start, semi.span.end),
            });
            return;
        }
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(short_sym, val);
        self.const_values.insert(qual_sym, val);
        self.table.constants.push(ConstDef {
            name: qual_sym,
            value: val,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    pub(in crate::syntax) fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
        self.last_stmt_is_unsemi_expr = false;
        match self.peek().kind {
            TokenKind::Semi => {
                self.advance();
            }
            TokenKind::LBrace => {
                let (items, blk_span) = self.parse_non_tail_stmt_vec();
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
                self.expand_upgraded_print_macro(kw, newline, false, out);
            }
            TokenKind::KwLoop => {
                let kw = self.advance();
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), kw.span);
                let (items, blk_span) = self.parse_non_tail_stmt_vec();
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
                let prev_exp_float = self.expected_float_ty;
                let prev_exp_int = self.expected_int_ty;
                let prev_exp_ptr = self.expected_ptr_ty;
                let prev_exp_atomic = self.expected_atomic_ty;
                let prev_exp_transmute = self.expected_transmute_ty;
                self.expected_float_ty = if self.current_return_ty == TypeId::F32 {
                    Some(TypeId::F32)
                } else {
                    None
                };
                self.expected_int_ty = Self::is_64bit_int_ty(self.current_return_ty)
                    .then_some(self.current_return_ty);
                self.expected_ptr_ty = self
                    .current_return_ty
                    .is_raw_ptr()
                    .then_some(self.current_return_ty);
                self.expected_atomic_ty = self
                    .current_return_ty
                    .atomic_info()
                    .is_some()
                    .then_some(self.current_return_ty);
                self.expected_transmute_ty = (self.current_return_ty != TypeId::UNKNOWN
                    && self.current_return_ty != TypeId::UNIT)
                    .then_some(self.current_return_ty);
                let mut val = self.parse_expr(0);
                if self.current_return_ty != TypeId::UNKNOWN {
                    val = self.coerce_expr_for_expected_ty(
                        val,
                        self.current_return_ty,
                        self.span_of(val),
                    );
                }
                self.expected_float_ty = prev_exp_float;
                self.expected_int_ty = prev_exp_int;
                self.expected_ptr_ty = prev_exp_ptr;
                self.expected_atomic_ty = prev_exp_atomic;
                self.expected_transmute_ty = prev_exp_transmute;
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.extend(self.pending_stmts.drain(..));
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, semi.span.end),
                ));
            }
            TokenKind::Star => self.parse_deref_assign_stmt(out),
            TokenKind::LParen => self.parse_paren_lvalue_or_expr_stmt(out),
            TokenKind::Ident | TokenKind::KwUnion => self.parse_ident_stmt(out),
            _ => self.parse_tail_or_expr_stmt(out),
        }
    }

    fn parse_tuple_binding_ident(&mut self) -> (bool, SymbolId) {
        let m = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            true
        } else {
            false
        };
        let (_, t_idx) = self.expect_idx(TokenKind::Ident, "tuple binding variable");
        let s = if self.lex_at(t_idx) == "_" {
            SymbolId::NONE
        } else {
            self.intern_at(t_idx)
        };
        (m, s)
    }

    fn parse_tuple_let_stmt(&mut self, kw: Token, out: &mut Vec<(StmtView, Span)>) {
        self.advance(); // `(`
        let mut bindings: Vec<(bool, SymbolId)> = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            bindings.push(self.parse_tuple_binding_ident());
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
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

        let inferred_ty = if ty != TypeId::UNKNOWN {
            ty
        } else {
            self.resolve_expr_type(init).unwrap_or(TypeId::UNKNOWN)
        };
        let (tup_ty, elem_types) = if let Some(tidx) = inferred_ty.tuple_idx() {
            let elems = self
                .table
                .cold
                .tuple_meta(tidx)
                .map(|m| m.elem_types.clone())
                .unwrap_or_else(|| vec![TypeId::I32; bindings.len()]);
            (inferred_ty, elems)
        } else if let TypeKind::Struct(sidx) = inferred_ty.classify() {
            let elems = self
                .table
                .structs
                .get(sidx)
                .map(|d| d.fields.iter().map(|f| f.ty).collect())
                .unwrap_or_else(|| vec![TypeId::I32; bindings.len()]);
            (inferred_ty, elems)
        } else {
            (inferred_ty, vec![TypeId::I32; bindings.len()])
        };

        let tup_sym = self.fresh_synth_sym("tup");
        if let TypeKind::Struct(sidx) = tup_ty.classify() {
            self.local_structs.insert(tup_sym, sidx);
        } else if tup_ty != TypeId::UNKNOWN {
            self.scalar_var_types.insert(tup_sym, tup_ty);
            self.scoped_scalars.insert(tup_sym);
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

        for (idx, (mut_flag, sym)) in bindings.into_iter().enumerate() {
            if sym == SymbolId::NONE {
                continue;
            }
            let f_sym = match tup_ty.classify() {
                TypeKind::Struct(sidx) => self
                    .table
                    .structs
                    .get(sidx)
                    .and_then(|sd| sd.fields.get(idx))
                    .map(|f| f.name)
                    .unwrap_or_else(|| self.table.symbols.intern(&format!("_{}", idx))),
                _ => self.table.symbols.intern(&format!("_{}", idx)),
            };
            let base_e = self.table.pod.push_expr(ExprView::Var(tup_sym), full_sp);
            let fa = self.table.pod.push_expr(
                ExprView::FieldAccess {
                    base: base_e,
                    field: f_sym,
                },
                full_sp,
            );
            let elem_ty = elem_types.get(idx).copied().unwrap_or(TypeId::I32);
            if elem_ty.is_explicit_ref() {
                self.ref_params.insert(sym);
                if let Some(bk) = elem_ty.borrow_kind() {
                    self.ref_param_kinds.insert(sym, bk);
                }
            }
            let eff_ty = self.register_let_binding_types(sym, elem_ty, fa);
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
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "variable name");
        let name = self.intern_at(name_idx);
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
            && self.peek_lex() == "vec"
            && self.peek_n(1).kind == TokenKind::Bang
            && matches!(
                self.peek_n(2).kind,
                TokenKind::LBracket | TokenKind::LParen | TokenKind::LBrace
            )
        {
            let m_tok = self.advance();
            self.advance();
            let vec_close = match self.advance().kind {
                TokenKind::LParen => TokenKind::RParen,
                TokenKind::LBrace => TokenKind::RBrace,
                _ => TokenKind::RBracket,
            };
            let new_callee = self.table.symbols.intern("Vec::new");
            let init_call = self.table.pod.push_expr(
                ExprView::Call {
                    callee: new_callee,
                    list_start: 0,
                    arg_count: 0,
                },
                m_tok.span,
            );
            let prev_exp_float = self.expected_float_ty;
            let prev_exp_int = self.expected_int_ty;
            self.expected_float_ty = match ty.classify() {
                TypeKind::Vec(TypeId::F32) => Some(TypeId::F32),
                _ => None,
            };
            self.expected_int_ty = match ty.classify() {
                TypeKind::Vec(e) if Self::is_64bit_int_ty(e) => Some(e),
                _ => None,
            };
            let mut elems = Vec::new();
            let mut repeat_spec: Option<(ExprId, ExprId)> = None;
            if self.peek().kind != vec_close {
                let first = self.parse_expr(0);
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    self.expected_float_ty = None;
                    self.expected_int_ty = None;
                    repeat_spec = Some((first, self.parse_expr(0)));
                } else {
                    if self.expected_float_ty.is_none()
                        && self.resolve_expr_type(first) == Some(TypeId::F32)
                    {
                        self.expected_float_ty = Some(TypeId::F32);
                    }
                    if self.expected_int_ty.is_none() {
                        self.expected_int_ty = self
                            .resolve_expr_type(first)
                            .filter(|&t| Self::is_64bit_int_ty(t));
                    }
                    elems.push(first);
                    while self.peek().kind == TokenKind::Comma {
                        self.advance();
                        if self.peek().kind == vec_close {
                            break;
                        }
                        let el = self.parse_expr(0);
                        if self.expected_float_ty.is_none()
                            && self.resolve_expr_type(el) == Some(TypeId::F32)
                        {
                            self.expected_float_ty = Some(TypeId::F32);
                        }
                        if self.expected_int_ty.is_none() {
                            self.expected_int_ty = self
                                .resolve_expr_type(el)
                                .filter(|&t| Self::is_64bit_int_ty(t));
                        }
                        elems.push(el);
                    }
                }
            }
            self.expected_float_ty = prev_exp_float;
            self.expected_int_ty = prev_exp_int;
            self.expect(vec_close, "closing `vec!` delimiter");
            let semi = self.expect(TokenKind::Semi, "`;`");
            out.extend(self.pending_stmts.drain(..));
            let elem_ty = match ty.classify() {
                TypeKind::Vec(e) => e,
                _ => {
                    let has_f32 = repeat_spec
                        .is_some_and(|(v, _)| self.resolve_expr_type(v) == Some(TypeId::F32))
                        || elems
                            .iter()
                            .any(|&v| self.resolve_expr_type(v) == Some(TypeId::F32));
                    if has_f32 {
                        for el in &mut elems {
                            *el = self.retype_unsuffixed_float_to_f32(*el);
                        }
                        TypeId::F32
                    } else if let Some(t64) = repeat_spec
                        .and_then(|(v, _)| {
                            self.resolve_expr_type(v)
                                .filter(|&t| Self::is_64bit_int_ty(t))
                        })
                        .or_else(|| {
                            elems.iter().find_map(|&v| {
                                self.resolve_expr_type(v)
                                    .filter(|&t| Self::is_64bit_int_ty(t))
                            })
                        })
                    {
                        for el in &mut elems {
                            *el = self.retype_unsuffixed_int_to_64(*el, t64);
                        }
                        t64
                    } else {
                        repeat_spec
                            .and_then(|(v, _)| self.resolve_elem_expr_type_preserving_borrow(v))
                            .or_else(|| {
                                elems
                                    .first()
                                    .and_then(|&v| self.resolve_elem_expr_type_preserving_borrow(v))
                            })
                            .unwrap_or(TypeId::I32)
                    }
                }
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
                    let eff_el = if elem_ty.is_dyn_fat_ptr() {
                        self.coerce_expr_to_dyn(el, elem_ty, self.span_of(el))
                    } else {
                        el
                    };
                    out.push(emit_vec_push_stmt(&mut self.table, build_sym, eff_el, m_tok.span));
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
            let (src_tok, src_idx) = self.expect_idx(TokenKind::Ident, "moved variable");
            let source = self.intern_at(src_idx);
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
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        let prev_exp_ptr = self.expected_ptr_ty;
        let prev_exp_atomic = self.expected_atomic_ty;
        let prev_exp_transmute = self.expected_transmute_ty;
        self.expected_float_ty = match ty.classify() {
            TypeKind::Primitive(_) if ty == TypeId::F32 => Some(TypeId::F32),
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) if elem == TypeId::F32 => {
                Some(TypeId::F32)
            }
            _ => None,
        };
        self.expected_int_ty = match ty.classify() {
            TypeKind::Primitive(_) if Self::is_64bit_int_ty(ty) => Some(ty),
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) if Self::is_64bit_int_ty(elem) => {
                Some(elem)
            }
            _ => None,
        };
        self.expected_ptr_ty = ty.is_raw_ptr().then_some(ty);
        self.expected_atomic_ty = ty.atomic_info().is_some().then_some(ty);
        self.expected_transmute_ty = (ty != TypeId::UNKNOWN).then_some(ty);
        let prev_exp_fn = self.expected_fn_sig.take();
        self.expected_fn_sig = ty
            .fn_ptr_idx()
            .and_then(|fidx| self.table.cold.fn_ptr_sig(fidx))
            .map(|s| (s.param_types.clone(), s.return_ty));
        let mut init = self.parse_expr(0);
        self.expected_fn_sig = prev_exp_fn;
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expected_ptr_ty = prev_exp_ptr;
        self.expected_atomic_ty = prev_exp_atomic;
        self.expected_transmute_ty = prev_exp_transmute;
        self.expected_struct_name = prev_expected;
        if ty != TypeId::UNKNOWN {
            init = self.coerce_expr_for_expected_ty(init, ty, self.span_of(init));
        }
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
                if ty.is_fn_ptr() {
                    self.fn_ptr_vars.insert(name, ty);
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
                self.closure_vars.insert(name, c_bind.clone());
                if let Some(sidx) = c_bind.env_struct_idx {
                    self.local_structs.insert(name, sidx);
                }
                if ty == TypeId::UNKNOWN {
                    ty = TypeId::closure_ty(c_bind.closure_idx);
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
            if matches!(
                reg_ty,
                TypeId::BYTES | TypeId::STR | TypeId::REF_I32 | TypeId::MUT_REF_I32
            ) || reg_ty.is_explicit_ref()
            {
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
                } else if !mutable {
                    if let Some(&src_ty) = self.scalar_var_types.get(&src_sym) {
                        if (src_ty.is_tuple() || src_ty.is_closure_ty())
                            && !self.is_copy_type_syntax(src_ty)
                        {
                            self.register_let_binding_types(name, ty, init);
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


    pub(super) fn parse_non_tail_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let (items, sp, _) = self.parse_non_tail_stmt_vec_tail();
        (items, sp)
    }

    pub(super) fn parse_non_tail_stmt_vec_tail(
        &mut self,
    ) -> (Vec<(StmtView, Span)>, Span, bool) {
        let prev = self.in_expr_block;
        self.in_expr_block = true;
        let res = self.parse_stmt_vec_tail();
        self.in_expr_block = prev;
        res
    }

    pub(in crate::syntax) fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let (items, sp, _) = self.parse_stmt_vec_tail();
        if !self.in_expr_block {
            self.tail_if_meta.clear();
        }
        (items, sp)
    }

    pub(super) fn parse_stmt_vec_tail(&mut self) -> (Vec<(StmtView, Span)>, Span, bool) {
        let lb = self.expect(TokenKind::LBrace, "`{`");
        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let mut items = Vec::new();
        self.last_stmt_is_unsemi_expr = false;
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.parse_stmt_into(&mut items);
        }
        let has_tail = !items.is_empty() && self.last_stmt_is_unsemi_expr;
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
        (items, Span::new(lb.span.start, rb.span.end), has_tail)
    }
}
