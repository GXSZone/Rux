//! Statement parser (`let`, `const`, block) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `macro_exp`,
//! `sugar`, `state`, `parser`, `ty`, `expr`, `control`, and `lvalue` (never referencing `items` upward).

mod control;
mod for_ext;
mod iter_emit;
mod let_else;
mod lvalue;

use crate::core::pod_ast::{ConstDef, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::macro_exp::legacy_builtin::{eval_const_expr, eval_const_expr64};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_vec_push_stmt};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "constant name");
        let raw_name = self.lex_at(name_idx).to_string();
        let short_sym = self.intern_at(name_idx);
        let impl_qual_sym = self.current_impl.as_ref().map(|ctx| {
            self.table
                .symbols
                .intern(&format!("{}::{}", ctx.target_name, raw_name))
        });
        let qual_name = if let Some(ref ctx) = self.current_impl {
            let full = format!("{}::{}", ctx.target_name, raw_name);
            let mod_pfx = (!self.mod_stack.is_empty()).then(|| format!("{}::", self.mod_stack.join("::")));
            if mod_pfx.as_ref().is_some_and(|p| full.starts_with(p)) {
                full
            } else {
                self.qualify_in_mod(&full)
            }
        } else {
            self.qualify_in_mod(&raw_name)
        };
        let qual_sym = self.table.symbols.intern(&qual_name);
        let mut const_ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            const_ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let prev_exp_int = self.expected_int_ty;
        self.expected_int_ty = Self::is_64bit_int_ty(const_ty).then_some(const_ty);
        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let expr = self.parse_expr(0);
        self.pending_stmts = saved_pending;
        self.expected_int_ty = prev_exp_int;
        let semi = self.expect(TokenKind::Semi, "`;`");
        if raw_name == "_" {
            return;
        }
        if const_ty.strip_ref() == TypeId::STR {
            if let Some((ExprView::StrLit(str_sym), _)) = self.table.pod.expr_node(expr) {
                let s_val = self.table.symbols.resolve(str_sym).to_string();
                self.const_str_values.insert(short_sym, s_val.clone());
                self.const_str_values.insert(qual_sym, s_val.clone());
                if let Some(isym) = impl_qual_sym {
                    self.const_str_values.insert(isym, s_val.clone());
                }
                self.table.cold.push_const_str(qual_sym, s_val);
                self.table.constants.push(ConstDef {
                    name: qual_sym,
                    value: 0,
                    span: Span::new(kw.span.start, semi.span.end),
                });
                return;
            }
        }
        if Self::is_64bit_int_ty(const_ty) {
            let bits = eval_const_expr64(
                &self.table,
                &self.const_values,
                &self.const_int64_values,
                expr,
            );
            self.const_int64_values.insert(short_sym, (bits, const_ty));
            self.const_int64_values.insert(qual_sym, (bits, const_ty));
            if let Some(isym) = impl_qual_sym {
                self.const_int64_values.insert(isym, (bits, const_ty));
            }
            self.table.constants.push(ConstDef {
                name: qual_sym,
                value: bits as i32,
                span: Span::new(kw.span.start, semi.span.end),
            });
            return;
        }
        if const_ty != TypeId::UNKNOWN
            && !const_ty.is_integer()
            && const_ty != TypeId::BOOL
            && const_ty != TypeId::CHAR
            && const_ty.strip_ref() != TypeId::STR
        {
            self.const_exprs.insert(short_sym, expr);
            self.const_exprs.insert(qual_sym, expr);
            if let Some(isym) = impl_qual_sym {
                self.const_exprs.insert(isym, expr);
            }
            self.table.constants.push(ConstDef {
                name: qual_sym,
                value: 0,
                span: Span::new(kw.span.start, semi.span.end),
            });
            return;
        }
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(short_sym, val);
        self.const_values.insert(qual_sym, val);
        if let Some(isym) = impl_qual_sym {
            self.const_values.insert(isym, val);
        }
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
                let end_pos = if self.peek().kind == TokenKind::RBrace {
                    kw.span.end
                } else {
                    self.expect(TokenKind::Semi, "`;`").span.end
                };
                out.push((StmtView::Break, Span::new(kw.span.start, end_pos)));
            }
            TokenKind::KwContinue => {
                let kw = self.advance();
                let end_pos = if self.peek().kind == TokenKind::RBrace {
                    kw.span.end
                } else {
                    self.expect(TokenKind::Semi, "`;`").span.end
                };
                out.push((StmtView::Continue, Span::new(kw.span.start, end_pos)));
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
                let end_pos = if self.peek().kind == TokenKind::RBrace {
                    self.span_of(val).end
                } else {
                    self.expect(TokenKind::Semi, "`;`").span.end
                };
                out.extend(self.pending_stmts.drain(..));
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, end_pos),
                ));
            }
            TokenKind::Hash => {
                let flags = self.parse_attribute_flags();
                if flags.cfg_disabled {
                    self.skip_prescan_item();
                }
            }
            TokenKind::KwEnum => self.parse_local_enum_in_block(),
            TokenKind::KwStruct => self.parse_local_struct_in_block(),
            TokenKind::KwUse => self.skip_local_use_in_block(),
            TokenKind::KwConst if !self.is_const_fn_start() => self.parse_const_decl(),
            TokenKind::Ident if self.peek_lex() == "static" => self.parse_static_decl(),
            TokenKind::Star => self.parse_deref_assign_stmt(out),
            TokenKind::LParen => self.parse_paren_lvalue_or_expr_stmt(out),
            TokenKind::Ident | TokenKind::KwUnion => self.parse_ident_stmt(out),
            _ => self.parse_tail_or_expr_stmt(out),
        }
    }

    fn parse_let_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.is_structured_or_refutable_let_start() {
            self.parse_structured_let_stmt(kw, out);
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
        if self.peek().kind == TokenKind::Semi {
            let semi = self.advance();
            let eff_ty = if ty != TypeId::UNKNOWN { ty } else { TypeId::I32 };
            let init_expr = self.table.pod.push_expr(ExprView::IntLit(0), semi.span);
            if let Some(bk) = let_borrow {
                self.ref_params.insert(name);
                self.ref_param_kinds.insert(name, bk);
            }
            let reg_ty = self.register_let_binding_types(name, eff_ty, init_expr);
            out.push((
                StmtView::Let {
                    name,
                    mutable: true,
                    ty: reg_ty,
                    init: init_expr,
                },
                Span::new(kw.span.start, semi.span.end),
            ));
            return;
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
            TypeKind::Primitive(_) if Self::is_64bit_int_ty(ty) || ty == TypeId::U32 => Some(ty),
            TypeKind::Array(elem, _) | TypeKind::Vec(elem)
                if Self::is_64bit_int_ty(elem) || elem == TypeId::U32 =>
            {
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

        if ty == TypeId::UNKNOWN
            && self
                .resolve_expr_type(init)
                .filter(|&t| t != TypeId::UNKNOWN && t != TypeId::UNIT)
                .is_none()
        {
            if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(init) {
                if let Some(ret_ty) = self
                    .table
                    .functions
                    .iter()
                    .find(|f| f.name == callee)
                    .map(|f| f.return_ty)
                    .or_else(|| {
                        self.table
                            .cold
                            .pools()
                            .ext
                            .view()
                            .extern_fns
                            .iter()
                            .find(|ef| ef.local_name == callee)
                            .map(|ef| ef.return_ty)
                    })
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
        if self.peek().kind == TokenKind::KwElse {
            self.finish_plain_let_else(kw, name, mutable, ty, init, out);
            return;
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

    pub(in crate::syntax) fn parse_stmt_vec_tail(&mut self) -> (Vec<(StmtView, Span)>, Span, bool) {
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
                    if let Some((ExprView::Call { callee, .. }, init_sp)) = self.table.pod.expr_node(*init) {
                        if self.table.symbols.resolve(callee) == "std::collections::HashSet::new" {
                            if let Some(&sidx) = self.local_structs.get(name) {
                                let sname = self.table.symbols.resolve(self.table.structs[sidx].name).to_string();
                                *ty = TypeId::struct_type(sidx as u32);
                                let new_cal = self.table.symbols.intern(&format!("{}::new", sname));
                                *init = self.table.pod.push_expr(
                                    ExprView::Call { callee: new_cal, list_start: 0, arg_count: 0 },
                                    init_sp,
                                );
                                continue;
                            }
                        }
                    }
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
                    } else if self.inferred_let_vars.contains(name) {
                        if let (TypeKind::Enum(cur_eidx), Some(&refined_ty)) =
                            (ty.classify(), self.scalar_var_types.get(name))
                        {
                            let cur_is_bare = matches!(
                                self.table.symbols.resolve(self.table.enums[cur_eidx].name),
                                "Option" | "Result" | "Poll"
                            );
                            if cur_is_bare && refined_ty != TypeId::UNKNOWN && refined_ty != *ty {
                                *ty = refined_ty;
                                if let TypeKind::Enum(new_eidx) = refined_ty.classify() {
                                    let new_enum_name = self.table.enums[new_eidx].name;
                                    if let Some((
                                        ExprView::EnumInit {
                                            variant,
                                            list_start,
                                            payload_len: 0,
                                            ..
                                        },
                                        init_sp,
                                    )) = self.table.pod.expr_node(*init)
                                    {
                                        *init = self.table.pod.push_expr(
                                            ExprView::EnumInit {
                                                enum_name: new_enum_name,
                                                variant,
                                                list_start,
                                                payload_len: 0,
                                            },
                                            init_sp,
                                        );
                                    }
                                }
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
