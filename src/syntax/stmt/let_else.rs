//! `let-else` statement parsing (`StmtView::LetElse` / `LetElseMeta`) and
//! nested tuple destructuring `let` patterns for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `state`, `parser`, and `expr`.

use crate::core::cold_meta::{LetElseMeta, MatchPatKind};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::expr::pattern_ext::PatBindingInfo;
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::PodParser;

impl<'a> PodParser<'a> {
    /// Returns `true` when the token stream right after `let` begins a refutable
    /// or non-flat structured pattern (e.g. `Some(x)`, `Enum::Var(..)`, `(a, b)`, `1..=9`).
    pub(super) fn is_structured_or_refutable_let_start(&self) -> bool {
        let k0 = self.peek().kind;
        match k0 {
            TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::Pipe
            | TokenKind::Amp
            | TokenKind::Minus
            | TokenKind::IntLit(_)
            | TokenKind::TypedIntLit(_, _)
            | TokenKind::Int64Lit(_, _)
            | TokenKind::KwTrue
            | TokenKind::KwFalse
            | TokenKind::DotDot
            | TokenKind::DotDotEq => true,
            TokenKind::Ident => {
                if self.peek_lex() == "ref" {
                    return true;
                }
                matches!(
                    self.peek_n(1).kind,
                    TokenKind::ColonColon | TokenKind::LParen | TokenKind::LBrace | TokenKind::Pipe
                ) || self.peek_lex() == "None"
            }
            _ => false,
        }
    }

    fn collect_pat_bindings_from_scrutinee(
        &self,
        pat: &MatchPatKind,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        is_mut_map: &[(SymbolId, bool, bool)],
        out: &mut Vec<PatBindingInfo>,
    ) {
        let lookup_flags = |sym: SymbolId| -> (bool, bool) {
            is_mut_map
                .iter()
                .find(|(s, _, _)| *s == sym)
                .map(|&(_, m, r)| (m, r))
                .unwrap_or((false, false))
        };
        match pat {
            MatchPatKind::Wildcard
            | MatchPatKind::IntLit(_)
            | MatchPatKind::CharLit(_)
            | MatchPatKind::BoolLit(_)
            | MatchPatKind::StrLit(_)
            | MatchPatKind::Range { .. } => {}
            MatchPatKind::Binding(sym) => {
                if *sym == SymbolId::NONE {
                    return;
                }
                let (is_mut, is_ref) = lookup_flags(*sym);
                let ty = expected_ty.unwrap_or(TypeId::I32);
                let is_borrowed_payload = is_ref || ty.is_explicit_ref();
                if let Some(existing) = out.iter_mut().find(|b| b.sym == *sym) {
                    if existing.ty == TypeId::UNKNOWN || existing.ty == TypeId::I32 {
                        existing.ty = ty;
                    }
                    existing.is_mut |= is_mut;
                    existing.is_ref |= is_ref;
                    existing.is_borrowed_payload |= is_borrowed_payload;
                } else {
                    out.push(PatBindingInfo {
                        sym: *sym,
                        ty,
                        is_mut,
                        is_ref,
                        is_borrowed_payload,
                    });
                }
            }
            MatchPatKind::Or(alts) => {
                for alt in alts {
                    self.collect_pat_bindings_from_scrutinee(
                        alt,
                        scrutinee,
                        expected_ty,
                        is_mut_map,
                        out,
                    );
                }
            }
            MatchPatKind::Tuple(elems) => {
                let elem_tys: Vec<TypeId> = expected_ty
                    .and_then(|t| t.strip_ref().tuple_idx())
                    .and_then(|tidx| self.table.cold.tuple_meta(tidx))
                    .map(|m| m.elem_types.clone())
                    .unwrap_or_default();
                for (idx, sub) in elems.iter().enumerate() {
                    let sub_ty = elem_tys.get(idx).copied();
                    self.collect_pat_bindings_from_scrutinee(
                        sub,
                        ExprId::NONE,
                        sub_ty,
                        is_mut_map,
                        out,
                    );
                }
            }
            MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats,
            } => {
                let mut sub_infos: Vec<(TypeId, bool)> = Vec::new();
                if let Some(exp) = expected_ty {
                    if let TypeKind::Enum(eidx) = exp.strip_ref().classify() {
                        if let Some(edef) = self.table.enums.get(eidx) {
                            let ename = self.table.symbols.resolve(edef.name);
                            if ename != "Option" && ename != "Result" {
                                if let Some(vdef) =
                                    edef.variants.iter().find(|v| v.name == *variant_name)
                                {
                                    let bor = exp.is_explicit_ref()
                                        || (scrutinee != ExprId::NONE
                                            && self.expr_is_borrowed_scrutinee(scrutinee));
                                    sub_infos = vdef
                                        .payload_types
                                        .iter()
                                        .map(|&t| (t, bor))
                                        .collect();
                                }
                            }
                        }
                    }
                }
                if sub_infos.is_empty() && scrutinee != ExprId::NONE {
                    sub_infos = self.infer_arm_binding_types(
                        scrutinee,
                        *enum_name,
                        *variant_name,
                        subpats.len(),
                    );
                }
                for (idx, sub) in subpats.iter().enumerate() {
                    let (pty, is_bor) = sub_infos
                        .get(idx)
                        .copied()
                        .unwrap_or((TypeId::I32, false));
                    let before = out.len();
                    self.collect_pat_bindings_from_scrutinee(
                        sub,
                        ExprId::NONE,
                        Some(pty),
                        is_mut_map,
                        out,
                    );
                    if is_bor {
                        for b in &mut out[before..] {
                            b.is_borrowed_payload = true;
                        }
                    }
                }
            }
        }
    }

    fn emit_let_else_stmt(
        &mut self,
        kw: Token,
        pat: MatchPatKind,
        init: ExprId,
        bindings: &[PatBindingInfo],
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let saved_scope = self.save_lexical_scope();
        let (else_items, _) = self.parse_non_tail_stmt_vec();
        self.restore_lexical_scope(saved_scope);
        let semi = self.expect(TokenKind::Semi, "`;`");
        let full_sp = Span::new(kw.span.start, semi.span.end);
        let (else_start, else_len) = self.table.pod.push_stmts(&else_items);

        self.register_pattern_vars_in_scope(bindings);
        let idx = self.table.cold.push_let_else(LetElseMeta {
            pat,
            init,
            else_start,
            else_len: else_len as u32,
            span: full_sp,
        });
        out.push((StmtView::LetElse(idx), full_sp));
    }

    /// Emits `StmtView::LetElse` when a standard `let [mut] x [: T] = init` is
    /// immediately followed by `else { ... };`.
    pub(super) fn finish_plain_let_else(
        &mut self,
        kw: Token,
        name: SymbolId,
        mutable: bool,
        ty: TypeId,
        init: ExprId,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        self.advance(); // `else`
        let eff_ty = if ty != TypeId::UNKNOWN {
            ty
        } else {
            self.infer_scrutinee_pat_type(init).unwrap_or(TypeId::I32)
        };
        let pat = if self.table.symbols.resolve(name) == "_" {
            MatchPatKind::Wildcard
        } else {
            MatchPatKind::Binding(name)
        };
        let bindings: Vec<PatBindingInfo> = if matches!(pat, MatchPatKind::Wildcard) {
            Vec::new()
        } else {
            vec![PatBindingInfo {
                sym: name,
                ty: eff_ty,
                is_mut: mutable,
                is_ref: false,
                is_borrowed_payload: eff_ty.is_explicit_ref(),
            }]
        };
        self.emit_let_else_stmt(kw, pat, init, &bindings, out);
    }

    fn emit_nested_tuple_pat_lets(
        &mut self,
        pat: &MatchPatKind,
        src_sym: SymbolId,
        src_ty: TypeId,
        mut_flags: &[(SymbolId, bool, bool)],
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let elem_types: Vec<TypeId> = if let Some(tidx) = src_ty.tuple_idx() {
            self.table
                .cold
                .tuple_meta(tidx)
                .map(|m| m.elem_types.clone())
                .unwrap_or_default()
        } else if let TypeKind::Struct(sidx) = src_ty.classify() {
            self.table
                .structs
                .get(sidx)
                .map(|d| d.fields.iter().map(|f| f.ty).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let MatchPatKind::Tuple(subpats) = pat else {
            return;
        };
        for (idx, sub) in subpats.iter().enumerate() {
            if matches!(sub, MatchPatKind::Wildcard) {
                continue;
            }
            let f_sym = match src_ty.classify() {
                TypeKind::Struct(sidx) => self
                    .table
                    .structs
                    .get(sidx)
                    .and_then(|sd| sd.fields.get(idx))
                    .map(|f| f.name)
                    .unwrap_or_else(|| self.table.symbols.intern(&format!("_{}", idx))),
                _ => self.table.symbols.intern(&format!("_{}", idx)),
            };
            let base_e = self.table.pod.push_expr(ExprView::Var(src_sym), full_sp);
            let fa = self.table.pod.push_expr(
                ExprView::FieldAccess {
                    base: base_e,
                    field: f_sym,
                },
                full_sp,
            );
            let elem_ty = elem_types.get(idx).copied().unwrap_or(TypeId::I32);
            match sub {
                MatchPatKind::Binding(sym) => {
                    if *sym == SymbolId::NONE {
                        continue;
                    }
                    let is_mut = mut_flags
                        .iter()
                        .find(|(s, _, _)| *s == *sym)
                        .is_some_and(|&(_, m, _)| m);
                    if elem_ty.is_explicit_ref() {
                        self.ref_params.insert(*sym);
                        if let Some(bk) = elem_ty.borrow_kind() {
                            self.ref_param_kinds.insert(*sym, bk);
                        }
                    }
                    let eff_ty = self.register_let_binding_types(*sym, elem_ty, fa);
                    out.push((
                        StmtView::Let {
                            name: *sym,
                            mutable: is_mut,
                            ty: eff_ty,
                            init: fa,
                        },
                        full_sp,
                    ));
                }
                MatchPatKind::Tuple(_) => {
                    let sub_sym = self.fresh_synth_sym("tup");
                    if let TypeKind::Struct(sidx) = elem_ty.classify() {
                        self.local_structs.insert(sub_sym, sidx);
                    } else if elem_ty != TypeId::UNKNOWN {
                        self.scalar_var_types.insert(sub_sym, elem_ty);
                        self.scoped_scalars.insert(sub_sym);
                    }
                    out.push((
                        StmtView::Let {
                            name: sub_sym,
                            mutable: false,
                            ty: elem_ty,
                            init: fa,
                        },
                        full_sp,
                    ));
                    self.emit_nested_tuple_pat_lets(sub, sub_sym, elem_ty, mut_flags, full_sp, out);
                }
                _ => {}
            }
        }
    }

    pub(super) fn parse_structured_let_stmt(
        &mut self,
        kw: Token,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if self.peek().kind == TokenKind::LBracket {
            self.parse_array_destructure_let_stmt(kw, out);
            return;
        }
        let parsed = self.parse_match_pat_kind(ExprId::NONE, None);
        let mut_flags: Vec<(SymbolId, bool, bool)> = parsed
            .bindings
            .iter()
            .map(|b| (b.sym, b.is_mut, b.is_ref))
            .collect();

        let mut explicit_ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            explicit_ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");

        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = (explicit_ty == TypeId::F32).then_some(TypeId::F32);
        self.expected_int_ty =
            Self::is_64bit_int_ty(explicit_ty).then_some(explicit_ty);
        let mut init = self.parse_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        if explicit_ty != TypeId::UNKNOWN {
            init = self.coerce_expr_for_expected_ty(init, explicit_ty, self.span_of(init));
        }
        out.extend(self.pending_stmts.drain(..));

        let scrut_ty = if explicit_ty != TypeId::UNKNOWN {
            Some(explicit_ty)
        } else {
            self.infer_scrutinee_pat_type(init)
        };
        let mut refined_bindings = Vec::new();
        self.collect_pat_bindings_from_scrutinee(
            &parsed.kind,
            init,
            scrut_ty,
            &mut_flags,
            &mut refined_bindings,
        );

        let pat = if let MatchPatKind::Variant {
            enum_name,
            variant_name,
            subpats,
        } = parsed.kind
        {
            let resolved_enum = self.resolve_scrutinee_concrete_enum(init, enum_name);
            MatchPatKind::Variant {
                enum_name: resolved_enum,
                variant_name,
                subpats,
            }
        } else {
            parsed.kind
        };

        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            self.emit_let_else_stmt(kw, pat, init, &refined_bindings, out);
            return;
        }

        let semi = self.expect(TokenKind::Semi, "`;`");
        let full_sp = Span::new(kw.span.start, semi.span.end);
        let eff_ty = scrut_ty.unwrap_or(TypeId::UNKNOWN);

        match &pat {
            MatchPatKind::Tuple(_) => {
                let tup_sym = self.fresh_synth_sym("tup");
                if let TypeKind::Struct(sidx) = eff_ty.classify() {
                    self.local_structs.insert(tup_sym, sidx);
                } else if eff_ty != TypeId::UNKNOWN {
                    self.scalar_var_types.insert(tup_sym, eff_ty);
                    self.scoped_scalars.insert(tup_sym);
                }
                out.push((
                    StmtView::Let {
                        name: tup_sym,
                        mutable: false,
                        ty: eff_ty,
                        init,
                    },
                    full_sp,
                ));
                self.emit_nested_tuple_pat_lets(&pat, tup_sym, eff_ty, &mut_flags, full_sp, out);
            }
            MatchPatKind::Binding(sym) => {
                if *sym != SymbolId::NONE {
                    let is_mut = mut_flags
                        .iter()
                        .find(|(s, _, _)| s == sym)
                        .is_some_and(|&(_, m, _)| m);
                    let reg_ty = self.register_let_binding_types(*sym, eff_ty, init);
                    out.push((
                        StmtView::Let {
                            name: *sym,
                            mutable: is_mut,
                            ty: reg_ty,
                            init,
                        },
                        full_sp,
                    ));
                }
            }
            MatchPatKind::Wildcard => {
                let discard = self.fresh_synth_sym("discard");
                out.push((
                    StmtView::Let {
                        name: discard,
                        mutable: false,
                        ty: eff_ty,
                        init,
                    },
                    full_sp,
                ));
            }
            _ => {
                self.register_pattern_vars_in_scope(&refined_bindings);
                let (else_start, else_len) = self.table.pod.push_stmts(&[]);
                let idx = self.table.cold.push_let_else(LetElseMeta {
                    pat,
                    init,
                    else_start,
                    else_len: else_len as u32,
                    span: full_sp,
                });
                out.push((StmtView::LetElse(idx), full_sp));
            }
        }
    }

    fn parse_array_destructure_let_stmt(
        &mut self,
        kw: Token,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        self.advance(); // `[`
        let mut elem_pats: Vec<(bool, SymbolId, Span)> = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBracket {
            if self.peek().kind == TokenKind::DotDot {
                self.advance();
                break;
            }
            let mut is_mut = false;
            while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
                if self.peek().kind == TokenKind::KwMut {
                    is_mut = true;
                }
                self.advance();
            }
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "_" {
                let tok = self.advance();
                elem_pats.push((false, SymbolId::NONE, tok.span));
            } else if Self::is_ident_like(self.peek().kind) {
                let (tok, idx) = self.advance_idx();
                elem_pats.push((is_mut, self.intern_at(idx), tok.span));
            } else {
                self.advance();
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(TokenKind::RBracket, "`]`");
        let mut explicit_ty = TypeId::UNKNOWN;
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            explicit_ty = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let init = self.parse_expr(0);
        out.extend(self.pending_stmts.drain(..));
        let semi = self.expect(TokenKind::Semi, "`;`");
        let full_sp = Span::new(kw.span.start, semi.span.end);

        let src_ty = if explicit_ty != TypeId::UNKNOWN {
            explicit_ty
        } else {
            self.infer_scrutinee_pat_type(init)
                .unwrap_or(TypeId::array_of(TypeId::I32, elem_pats.len().max(1) as u32))
        };
        let elem_ty = match src_ty.strip_ref().classify() {
            TypeKind::Array(et, _) | TypeKind::Vec(et) => et,
            TypeKind::ArrayI32(_) => TypeId::I32,
            _ => TypeId::I32,
        };
        let arr_sym = self.fresh_synth_sym("arr_pat");
        let reg_arr_ty = self.register_let_binding_types(arr_sym, src_ty, init);
        out.push((
            StmtView::Let {
                name: arr_sym,
                mutable: false,
                ty: reg_arr_ty,
                init,
            },
            full_sp,
        ));
        for (idx, (is_mut, sym, sp)) in elem_pats.into_iter().enumerate() {
            if sym == SymbolId::NONE {
                continue;
            }
            let idx_e = self.table.pod.push_expr(ExprView::IntLit(idx as i32), sp);
            let elem_init = if self.slice_vars.contains(&arr_sym)
                || self.vec_vars.contains_key(&arr_sym)
            {
                let base_v = self.table.pod.push_expr(ExprView::Var(arr_sym), sp);
                self.table.pod.push_expr(
                    ExprView::SliceIndex {
                        base: base_v,
                        index: idx_e,
                    },
                    sp,
                )
            } else {
                self.table.pod.push_expr(
                    ExprView::ArrayIndex {
                        base: arr_sym,
                        index: idx_e,
                    },
                    sp,
                )
            };
            let eff_ty = self.register_let_binding_types(sym, elem_ty, elem_init);
            out.push((
                StmtView::Let {
                    name: sym,
                    mutable: is_mut,
                    ty: eff_ty,
                    init: elem_init,
                },
                full_sp,
            ));
        }
    }
}
