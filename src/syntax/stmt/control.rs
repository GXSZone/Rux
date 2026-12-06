//! Control-flow statement parsers (`for`, `while`, `if`, `if let`, `while let`)
//! for `rux::syntax`.

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use super::iter_emit::{
    emit_for_collection_loop, emit_for_hashmap_loop, emit_for_iter_stages_loop, ForHashMapLoopSpec,
    ForIterChainSpec,
};
use crate::syntax::parser::iter_fuse::{IterSourceKind, IterStage};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_while_let_loop};

impl<'a> PodParser<'a> {
    pub(super) fn parse_for_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        let (for_pat, var_span) = self.parse_for_pat();
        let pat_sym = |p: &crate::syntax::parser::item_ext::ForPat| match p {
            crate::syntax::parser::item_ext::ForPat::Ident(s) => *s,
            _ => SymbolId::NONE,
        };
        let mut nested_elem_pat: Option<crate::syntax::parser::item_ext::ForPat> = None;
        let mut full_tuple_pat: Option<crate::syntax::parser::item_ext::ForPat> = None;
        let (tuple_pat, single_sym) = match &for_pat {
            crate::syntax::parser::item_ext::ForPat::Tuple(elems) if elems.len() == 2 => {
                let a = pat_sym(&elems[0]);
                let b = match &elems[1] {
                    crate::syntax::parser::item_ext::ForPat::Tuple(_) => {
                        let tmp = self.fresh_synth_sym("for_elem");
                        nested_elem_pat = Some(elems[1].clone());
                        tmp
                    }
                    other => pat_sym(other),
                };
                (Some((a, b)), b)
            }
            crate::syntax::parser::item_ext::ForPat::Tuple(_) => {
                let tmp = self.fresh_synth_sym("for_tup");
                full_tuple_pat = Some(for_pat.clone());
                (None, tmp)
            }
            crate::syntax::parser::item_ext::ForPat::Wild => {
                (None, self.fresh_synth_sym("for_unused"))
            }
            crate::syntax::parser::item_ext::ForPat::Ident(s) => (None, *s),
        };
        self.expect(TokenKind::KwIn, "`in`");

        let prev_allow_for = self.allow_for_iter;
        let prev_disallow = self.disallow_unknown_struct_lit;
        self.allow_for_iter = true;
        self.disallow_unknown_struct_lit = true;
        self.pending_for_iter = None;
        let start_or_coll = self.parse_expr(0);
        self.disallow_unknown_struct_lit = prev_disallow;
        self.allow_for_iter = prev_allow_for;
        out.extend(self.pending_stmts.drain(..));

        if let Some(chain) = self.pending_for_iter.take() {
            if self.peek().kind == TokenKind::LBrace {
                if let Some(chunk_sz) = chain.chunks_size {
                    if self.try_emit_for_chunks_exact(
                        kw.span,
                        var_span,
                        single_sym,
                        chain.coll_expr,
                        chunk_sz,
                        chain.is_slice,
                        chain.elem_ty,
                        out,
                    ) {
                        return;
                    }
                }
                if let Some(rhs_e) = chain.zip_rhs {
                    if self.try_emit_for_iter_mut_zip(
                        kw.span,
                        var_span,
                        tuple_pat,
                        chain.coll_expr,
                        rhs_e,
                        out,
                    ) {
                        return;
                    }
                }
                let mut stages: Vec<IterStage> = chain
                    .stages_raw
                    .iter()
                    .map(|&(tag, sym, ex, ty)| match tag {
                        0 => IterStage::Copied,
                        1 => IterStage::Enumerate { idx_sym: sym },
                        2 => IterStage::Filter {
                            elem_sym: sym,
                            pred_expr: ex,
                        },
                        4 => IterStage::BindEnumIdx { idx_sym: sym },
                        5 => IterStage::Rev,
                        6 => IterStage::Take(ex),
                        7 => IterStage::Skip(ex),
                        _ => IterStage::Map {
                            elem_sym: sym,
                            map_expr: ex,
                            out_ty: ty,
                        },
                    })
                    .collect();

                let has_enum_idx = chain.enum_idx_sym.is_some()
                    || chain.stages_raw.iter().any(|s| s.0 == 1);
                let mut effective_full_pat = full_tuple_pat;
                let (opt_idx_sym, bind_sym) = match tuple_pat {
                    Some((a_sym, b_sym)) if has_enum_idx => (
                        (a_sym != SymbolId::NONE).then_some(a_sym),
                        if b_sym == SymbolId::NONE {
                            self.fresh_synth_sym("for_unused")
                        } else {
                            b_sym
                        },
                    ),
                    Some(_) => {
                        effective_full_pat = Some(for_pat.clone());
                        nested_elem_pat = None;
                        (None, self.fresh_synth_sym("for_tup"))
                    }
                    None => (None, single_sym),
                };

                let bind_borrowed =
                    !chain.is_slice && !self.is_copy_type_syntax(chain.elem_ty);
                let mut saved = vec![self.save_and_bind_iter_var_borrowed(
                    bind_sym,
                    chain.elem_ty,
                    bind_borrowed,
                )];
                if let Some(user_idx) = opt_idx_sym {
                    if chain.enum_idx_sym.is_some() {
                        stages.push(IterStage::BindEnumIdx { idx_sym: user_idx });
                    }
                    saved.push(self.save_and_bind_iter_var(user_idx, TypeId::I32));
                }

                let mut destr_stmts: Vec<(StmtView, Span)> = Vec::new();
                let mut extra_binds = Vec::new();
                if let Some(ref sub_p) = nested_elem_pat {
                    self.emit_for_pat_destructure(
                        sub_p,
                        bind_sym,
                        chain.elem_ty,
                        var_span,
                        &mut extra_binds,
                        &mut destr_stmts,
                    );
                } else if let Some(ref fp) = effective_full_pat {
                    self.emit_for_pat_destructure(
                        fp,
                        bind_sym,
                        chain.elem_ty,
                        var_span,
                        &mut extra_binds,
                        &mut destr_stmts,
                    );
                }
                for (sym, ty, b) in extra_binds {
                    saved.push(self.save_and_bind_iter_var_borrowed(sym, ty, b));
                }

                let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
                self.restore_iter_var_bindings(saved);
                if !destr_stmts.is_empty() {
                    destr_stmts.append(&mut user_body);
                    user_body = destr_stmts;
                }

                let source_kind = if chain.is_slice {
                    if chain.elem_ty != TypeId::U8 && chain.elem_ty != TypeId::UNIT {
                        IterSourceKind::SliceTyped(chain.elem_ty)
                    } else {
                        IterSourceKind::Slice
                    }
                } else if let Some(arr_len) = chain.array_len {
                    IterSourceKind::Array(chain.elem_ty, arr_len)
                } else if let Some(TypeKind::Vec(et)) =
                    self.resolve_expr_type(chain.coll_expr).map(|t| t.classify())
                {
                    IterSourceKind::Vec(et)
                } else {
                    IterSourceKind::Vec(chain.elem_ty)
                };

                let coll_sym = match self.table.pod.expr_node(chain.coll_expr).map(|(v, _)| v) {
                    Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
                    expr_view => {
                        let tmp = self.fresh_synth_sym("for_src");
                        let cty = self.resolve_expr_type(chain.coll_expr).unwrap_or_else(|| {
                            match source_kind {
                                IterSourceKind::Slice | IterSourceKind::SliceTyped(_) => {
                                    TypeId::BYTES
                                }
                                IterSourceKind::Vec(et) => TypeId::vec_of(et),
                                IterSourceKind::Array(elem_ty, n) => {
                                    TypeId::array_of(elem_ty, n)
                                }
                            }
                        });
                        let (let_ty, let_init) = if let Some(ExprView::FieldAccess { base, field }) = expr_view {
                            if let Some((ExprView::Var(base_sym), _)) = self.table.pod.expr_node(base) {
                                let bf = self.table.pod.push_expr(
                                    ExprView::BorrowField { kind: BorrowKind::Shared, base: base_sym, field },
                                    var_span,
                                );
                                (TypeId::ref_of_elem(cty, BorrowKind::Shared), bf)
                            } else {
                                (cty, chain.coll_expr)
                            }
                        } else {
                            (cty, chain.coll_expr)
                        };
                        out.push((
                            StmtView::Let {
                                name: tmp,
                                mutable: false,
                                ty: let_ty,
                                init: let_init,
                            },
                            var_span,
                        ));
                        tmp
                    }
                };

                let idx_sym = self.fresh_synth_sym("for_idx");
                let cur_sym = self.fresh_synth_sym("for_cur");
                let end_sym = self.fresh_synth_sym("for_end");
                let item_sym = self.fresh_synth_sym("for_item");
                emit_for_iter_stages_loop(
                    &mut self.table,
                    ForIterChainSpec {
                        coll_sym,
                        source_kind,
                        idx_sym,
                        cur_sym,
                        end_sym,
                        item_sym,
                        bind_sym,
                        stages,
                        user_body,
                        var_span,
                        full_span: Span::new(kw.span.start, blk_span.end),
                    },
                    out,
                );
                return;
            }
        }

        if self.peek().kind == TokenKind::LBrace
            && self.try_emit_for_btree_iter(
                kw.span,
                var_span,
                tuple_pat,
                single_sym,
                start_or_coll,
                out,
            )
        {
            return;
        }

        if self.peek().kind == TokenKind::LBrace
            && self.try_emit_for_read_dir(kw.span, var_span, single_sym, start_or_coll, out)
        {
            return;
        }

        let map_iter_override = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if arg_count == 1
                && matches!(
                    self.table.symbols.resolve(callee),
                    "HashMap::keys" | "HashMap::values"
                ) =>
            {
                let cname = self.table.symbols.resolve(callee);
                let map_expr = self.table.pod.expr_list(list_start, arg_count)[0];
                Some((map_expr, cname == "HashMap::values"))
            }
            _ => None,
        };
        if self.peek().kind == TokenKind::LBrace
            && (map_iter_override.is_some() || self.is_map_expr(start_or_coll))
        {
            let (map_target, values_only) = map_iter_override
                .map(|(m, vo)| (m, Some(vo)))
                .unwrap_or((start_or_coll, None));
            let (key_ty, val_ty) = match self.resolve_expr_type(map_target).map(|t| t.strip_ref().classify()) {
                Some(TypeKind::Map(k, v)) => (k, v),
                _ => (TypeId::I32, TypeId::I32),
            };
            let map_sym = match self.table.pod.expr_node(map_target).map(|(v, _)| v) {
                Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
                _ => {
                    let tmp = self.fresh_synth_sym("for_map");
                    out.push((
                        StmtView::Let {
                            name: tmp,
                            mutable: false,
                            ty: TypeId::map_of(key_ty, val_ty),
                            init: map_target,
                        },
                        var_span,
                    ));
                    tmp
                }
            };
            let (k_sym, v_sym) = match (values_only, tuple_pat) {
                (Some(false), _) => (single_sym, SymbolId::NONE),
                (Some(true), _) => (SymbolId::NONE, single_sym),
                (None, Some((k, v))) => (k, v),
                (None, None) => (single_sym, SymbolId::NONE),
            };
            let mut saved = Vec::new();
            if k_sym != SymbolId::NONE {
                let k_borrowed = !self.is_copy_type_syntax(key_ty);
                saved.push(self.save_and_bind_iter_var_borrowed(k_sym, key_ty, k_borrowed));
            }
            if v_sym != SymbolId::NONE {
                let v_borrowed = !self.is_copy_type_syntax(val_ty);
                saved.push(self.save_and_bind_iter_var_borrowed(v_sym, val_ty, v_borrowed));
            }
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
            self.restore_iter_var_bindings(saved);
            let cur_sym = self.fresh_synth_sym("hm_cur");
            let cap_sym = self.fresh_synth_sym("hm_cap");
            let slot_idx_sym = self.fresh_synth_sym("hm_slot");
            emit_for_hashmap_loop(
                &mut self.table,
                ForHashMapLoopSpec {
                    map_sym,
                    cur_sym,
                    cap_sym,
                    slot_idx_sym,
                    k_sym,
                    v_sym,
                    key_ty,
                    val_ty,
                    user_body,
                    var_span,
                    full_span: Span::new(kw.span.start, blk_span.end),
                },
                out,
            );
            return;
        }

        if self.peek().kind == TokenKind::LBrace
            && self.try_emit_for_btree_iter(
                kw.span,
                var_span,
                tuple_pat,
                single_sym,
                start_or_coll,
                out,
            )
        {
            return;
        }

        if self.peek().kind == TokenKind::LBrace
            && self.try_emit_for_read_dir(kw.span, var_span, single_sym, start_or_coll, out)
        {
            return;
        }

        if self.peek().kind == TokenKind::LBrace {
            let var_sym = single_sym;
            let coll_sym = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
                Some(ExprView::Borrow { target, .. } | ExprView::Var(target)) => target,
                _ => {
                    let tmp = self.fresh_synth_sym("for_coll");
                    let cty = self
                        .resolve_expr_type(start_or_coll)
                        .unwrap_or(TypeId::VEC_I32);
                    out.push((
                        StmtView::Let {
                            name: tmp,
                            mutable: false,
                            ty: cty,
                            init: start_or_coll,
                        },
                        var_span,
                    ));
                    tmp
                }
            };
            let idx_sym = self.fresh_synth_sym("for_idx");
            let cur_sym = self.fresh_synth_sym("for_cur");
            let end_sym = self.fresh_synth_sym("for_end");
            let is_slice = self.slice_vars.contains(&coll_sym) || self.is_slice_expr(start_or_coll);
            let arr_info = if is_slice {
                None
            } else {
                self.array_vars
                    .get(&coll_sym)
                    .map(|&n| (TypeId::I32, n))
                    .or_else(|| {
                        self.scalar_var_types
                            .get(&coll_sym)
                            .and_then(|t| match t.classify() {
                                TypeKind::Array(elem, n) => Some((elem, n as u32)),
                                TypeKind::ArrayI32(n) => Some((TypeId::I32, n as u32)),
                                _ => None,
                            })
                    })
                    .or_else(|| self.is_array_expr(start_or_coll))
            };
            let elem_ty = if is_slice {
                self.vec_vars
                    .get(&coll_sym)
                    .copied()
                    .or_else(|| match self.resolve_expr_type(start_or_coll)?.classify() {
                        TypeKind::Vec(et) => Some(et),
                        _ => None,
                    })
                    .unwrap_or(TypeId::I32)
            } else if let Some((ety, _)) = arr_info {
                ety
            } else {
                self.vec_vars
                    .get(&coll_sym)
                    .copied()
                    .or_else(|| match self.resolve_expr_type(start_or_coll)?.classify() {
                        TypeKind::Vec(et) => Some(et),
                        _ => None,
                    })
                    .unwrap_or(TypeId::I32)
            };
            let source_kind = if is_slice {
                IterSourceKind::Slice
            } else if let Some((_, n)) = arr_info {
                IterSourceKind::Array(elem_ty, n)
            } else {
                IterSourceKind::Vec(elem_ty)
            };
            let var_borrowed = !is_slice && !self.is_copy_type_syntax(elem_ty);
            if tuple_pat.is_none() && !is_slice && arr_info.is_none() && var_borrowed {
                let is_borrowed_coll = matches!(
                    self.table.pod.expr_node(start_or_coll).map(|(v, _)| v),
                    Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. })
                ) || matches!(
                    self.table.pod.expr_node(start_or_coll).map(|(v, _)| v),
                    Some(ExprView::Call { callee, .. }) if self.table.symbols.resolve(callee) == "__elem_borrow"
                ) || self.ref_params.contains(&coll_sym);
                if !is_borrowed_coll {
                    let owned_sym = self.fresh_synth_sym("for_owned_v");
                    out.push((
                        StmtView::Let {
                            name: owned_sym,
                            mutable: true,
                            ty: TypeId::vec_of(elem_ty),
                            init: start_or_coll,
                        },
                        var_span,
                    ));
                    let saved =
                        vec![self.save_and_bind_iter_var_borrowed(var_sym, elem_ty, false)];
                    let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
                    self.restore_iter_var_bindings(saved);
                    super::for_ext::emit_for_owned_vec_loop(
                        &mut self.table,
                        owned_sym,
                        elem_ty,
                        var_sym,
                        idx_sym,
                        cur_sym,
                        end_sym,
                        user_body,
                        var_span,
                        Span::new(kw.span.start, blk_span.end),
                        out,
                    );
                    return;
                }
            }
            if let Some(ref fp) = full_tuple_pat {
                let eff_item = var_sym;
                let mut saved = vec![self.save_and_bind_iter_var_borrowed(
                    eff_item,
                    elem_ty,
                    var_borrowed,
                )];
                let mut proj_stmts: Vec<(StmtView, Span)> = Vec::new();
                let mut extra_binds = Vec::new();
                self.emit_for_pat_destructure(
                    fp,
                    eff_item,
                    elem_ty,
                    var_span,
                    &mut extra_binds,
                    &mut proj_stmts,
                );
                for (sym, ty, b) in extra_binds {
                    saved.push(self.save_and_bind_iter_var_borrowed(sym, ty, b));
                }
                let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
                self.restore_iter_var_bindings(saved);
                proj_stmts.append(&mut user_body);
                emit_for_collection_loop(
                    &mut self.table,
                    coll_sym,
                    source_kind,
                    eff_item,
                    idx_sym,
                    cur_sym,
                    end_sym,
                    proj_stmts,
                    var_span,
                    Span::new(kw.span.start, blk_span.end),
                    out,
                );
                return;
            }
            if let Some((a_sym, b_sym)) = tuple_pat {
                let eff_item = self.fresh_synth_sym("for_tup");
                let mut saved = vec![self.save_and_bind_iter_var_borrowed(
                    eff_item,
                    elem_ty,
                    var_borrowed,
                )];
                let sub_tys: Vec<TypeId> = elem_ty
                    .strip_ref()
                    .tuple_idx()
                    .and_then(|tidx| self.table.cold.tuple_meta(tidx))
                    .map(|m| m.elem_types.clone())
                    .unwrap_or_default();
                let mut proj_stmts: Vec<(StmtView, Span)> = Vec::new();
                for (sub_i, sub_sym) in [(0usize, a_sym), (1usize, b_sym)] {
                    if sub_sym == SymbolId::NONE {
                        continue;
                    }
                    let sub_ty = sub_tys.get(sub_i).copied().unwrap_or(TypeId::I32);
                    let sub_non_copy = !self.is_copy_type_syntax(sub_ty);
                    let take_ref = var_borrowed && sub_non_copy && !sub_ty.is_explicit_ref();
                    let f_sym = self.table.symbols.intern(&format!("_{}", sub_i));
                    let init_e = if take_ref {
                        self.table.pod.push_expr(
                            ExprView::BorrowField {
                                kind: crate::core::BorrowKind::Shared,
                                base: eff_item,
                                field: f_sym,
                            },
                            var_span,
                        )
                    } else {
                        let base_v = self.table.pod.push_expr(ExprView::Var(eff_item), var_span);
                        self.table.pod.push_expr(
                            ExprView::FieldAccess {
                                base: base_v,
                                field: f_sym,
                            },
                            var_span,
                        )
                    };
                    let bind_ty = if take_ref {
                        TypeId::ref_of_elem(sub_ty, crate::core::BorrowKind::Shared)
                    } else {
                        sub_ty
                    };
                    saved.push(self.save_and_bind_iter_var_borrowed(
                        sub_sym,
                        sub_ty,
                        take_ref || sub_ty.is_explicit_ref(),
                    ));
                    proj_stmts.push((
                        StmtView::Let {
                            name: sub_sym,
                            mutable: false,
                            ty: bind_ty,
                            init: init_e,
                        },
                        var_span,
                    ));
                }
                if let Some(ref sub_p) = nested_elem_pat {
                    let mut extra_binds = Vec::new();
                    self.emit_for_pat_destructure(
                        sub_p,
                        b_sym,
                        sub_tys.get(1).copied().unwrap_or(TypeId::I32),
                        var_span,
                        &mut extra_binds,
                        &mut proj_stmts,
                    );
                    for (sym, ty, b) in extra_binds {
                        saved.push(self.save_and_bind_iter_var_borrowed(sym, ty, b));
                    }
                }
                let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
                self.restore_iter_var_bindings(saved);
                proj_stmts.append(&mut user_body);
                emit_for_collection_loop(
                    &mut self.table,
                    coll_sym,
                    source_kind,
                    eff_item,
                    idx_sym,
                    cur_sym,
                    end_sym,
                    proj_stmts,
                    var_span,
                    Span::new(kw.span.start, blk_span.end),
                    out,
                );
                return;
            }
            let saved = vec![self.save_and_bind_iter_var_borrowed(var_sym, elem_ty, var_borrowed)];
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
            self.restore_iter_var_bindings(saved);
            emit_for_collection_loop(
                &mut self.table,
                coll_sym,
                source_kind,
                var_sym,
                idx_sym,
                cur_sym,
                end_sym,
                user_body,
                var_span,
                Span::new(kw.span.start, blk_span.end),
                out,
            );
            return;
        }

        let inclusive = if self.peek().kind == TokenKind::DotDotEq {
            self.advance();
            true
        } else {
            self.expect(TokenKind::DotDot, "`..`");
            false
        };
        let end_expr = if self.peek().kind == TokenKind::LBrace {
            self.table.pod.push_expr(ExprView::IntLit(i32::MAX), kw.span)
        } else {
            self.parse_expr(0)
        };
        out.extend(self.pending_stmts.drain(..));
        let cur_sym = self.fresh_synth_sym("for_cur");
        let end_sym = self.fresh_synth_sym("for_end");
        let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
        emit_for_range_loop(
            &mut self.table,
            single_sym,
            cur_sym,
            end_sym,
            start_or_coll,
            end_expr,
            inclusive,
            user_body,
            var_span,
            Span::new(kw.span.start, blk_span.end),
            out,
        );
    }

    pub(super) fn parse_while_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (parsed_enum_sym, var_sym, binds, b_cnt, mut_mask, ref_mask) =
                self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let saved_pending = std::mem::take(&mut self.pending_stmts);
            let scrut_expr = self.parse_expr(0);
            let scrut_pending = std::mem::replace(&mut self.pending_stmts, saved_pending);
            let enum_sym = self.resolve_scrutinee_concrete_enum(scrut_expr, parsed_enum_sym);
            let bind_infos =
                self.infer_arm_binding_types(scrut_expr, enum_sym, var_sym, b_cnt as usize);
            let mut saved = Vec::new();
            for bi in 0..(b_cnt as usize).min(binds.len()) {
                if binds[bi] != SymbolId::NONE {
                    let (pty, is_bor) = bind_infos.get(bi).copied().unwrap_or((TypeId::I32, false));
                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                    let bor = (is_bor || is_ref_bind) && !self.is_copy_type_syntax(pty);
                    saved.push(self.save_and_bind_iter_var_borrowed(binds[bi], pty, bor));
                }
            }
            let saved_scope = self.save_lexical_scope();
            let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
            self.restore_lexical_scope(saved_scope);
            self.restore_iter_var_bindings(saved);
            let cont_sym = self.fresh_synth_sym("wlet_cont");
            let pat_span = Span::new(pat_start, blk_span.end);
            emit_while_let_loop(
                &mut self.table,
                cont_sym,
                scrut_pending,
                scrut_expr,
                enum_sym,
                var_sym,
                binds,
                b_cnt,
                mut_mask,
                ref_mask,
                user_body,
                pat_span,
                kw.span,
                Span::new(kw.span.start, blk_span.end),
                out,
            );
            return;
        }
        let prev_disallow = self.disallow_unknown_struct_lit;
        self.disallow_unknown_struct_lit = true;
        let cond = self.parse_expr(0);
        self.disallow_unknown_struct_lit = prev_disallow;
        out.extend(self.pending_stmts.drain(..));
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


    fn promote_tail_expr_to_return(&mut self, expr: ExprId, sp: Span) -> StmtView {
        let ret_expr = if self.current_return_ty != TypeId::UNKNOWN {
            self.coerce_expr_for_expected_ty(expr, self.current_return_ty, sp)
        } else {
            expr
        };
        StmtView::Return(ret_expr)
    }

    fn promote_pushed_if_tail(&mut self, then_start: u32, then_len: u16, else_len: u16) {
        let Some((then_tail, else_tail)) =
            self.tail_if_meta.remove(&(then_start, then_len, else_len))
        else {
            return;
        };
        if then_tail && then_len > 0 {
            let sid = crate::core::StmtId(then_start + then_len as u32 - 1);
            self.promote_pushed_stmt_by_id(sid);
        }
        if else_tail && else_len > 0 {
            let sid = crate::core::StmtId(then_start + then_len as u32 + else_len as u32 - 1);
            self.promote_pushed_stmt_by_id(sid);
        }
    }

    fn promote_pushed_stmt_by_id(&mut self, sid: crate::core::StmtId) {
        let Some((st, sp)) = self.table.pod.stmt_node(sid) else {
            return;
        };
        match st {
            StmtView::Expr(expr) => {
                let ret_st = self.promote_tail_expr_to_return(expr, sp);
                self.table.pod.replace_stmt(sid, ret_st);
            }
            StmtView::IfStmt {
                then_start,
                then_len,
                else_len,
                ..
            } if else_len > 0 => {
                self.promote_pushed_if_tail(then_start, then_len, else_len);
            }
            _ => {}
        }
    }

    fn promote_tail_if_vec(&mut self, items: &mut [(StmtView, Span)], has_tail: bool) {
        if !has_tail {
            return;
        }
        let Some((st, sp)) = items.last_mut() else {
            return;
        };
        match *st {
            StmtView::Expr(expr) => {
                let ret_st = self.promote_tail_expr_to_return(expr, *sp);
                *st = ret_st;
            }
            StmtView::IfStmt {
                then_start,
                then_len,
                else_len,
                ..
            } if else_len > 0 => {
                self.promote_pushed_if_tail(then_start, then_len, else_len);
            }
            _ => {}
        }
    }

    pub(super) fn parse_if_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let kw = self.advance();
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let raw_parsed = self.parse_match_pat_kind(ExprId::NONE, None);
            self.expect(TokenKind::Eq, "`=`");
            let scrut_expr = self.parse_expr(0);
            out.extend(self.pending_stmts.drain(..));
            let parsed = self.finalize_if_let_match_pat(raw_parsed, scrut_expr);
            let saved_if_bind = self.bind_pattern_vars_scoped(&parsed.bindings);
            let saved_scope = self.save_lexical_scope();
            let (then_items, then_span, then_has_tail) = self.parse_non_tail_stmt_vec_tail();
            self.restore_lexical_scope(saved_scope);
            self.restore_iter_var_bindings(saved_if_bind);
            let then_body = self.stmts_to_block_expr(then_items, then_span, then_has_tail);
            let mut end_pos = then_span.end;
            let mut has_else = false;
            let mut else_has_tail = false;
            let else_body = if self.peek().kind == TokenKind::KwElse {
                has_else = true;
                self.advance();
                let saved_else = self.save_lexical_scope();
                let (else_items, else_span, else_tail) = if self.peek().kind == TokenKind::KwIf {
                    let mut nested = Vec::new();
                    let prev_expr_blk = self.in_expr_block;
                    self.in_expr_block = true;
                    self.parse_stmt_into(&mut nested);
                    self.in_expr_block = prev_expr_blk;
                    let sp_end = nested.last().map(|x| x.1.end).unwrap_or(then_span.end);
                    (nested, Span::new(kw.span.start, sp_end), self.last_stmt_is_unsemi_expr)
                } else {
                    self.parse_non_tail_stmt_vec_tail()
                };
                else_has_tail = else_tail;
                self.restore_lexical_scope(saved_else);
                end_pos = else_span.end;
                self.stmts_to_block_expr(else_items, else_span, else_tail)
            } else {
                self.table.pod.push_expr(ExprView::IntLit(0), then_span)
            };
            let arm_span = Span::new(pat_start, then_span.end);
            self.table.cold.push_match_arm_ext(
                crate::core::cold_meta::MatchArmExtMeta {
                    arm_span,
                    guard: None,
                    pat: parsed.kind,
                },
            );
            let arms = [
                MatchArm {
                    enum_name: parsed.legacy_enum_name,
                    variant_name: parsed.legacy_variant_name,
                    is_wildcard: parsed.legacy_is_wildcard,
                    bindings: parsed.legacy_bindings,
                    binding_count: parsed.legacy_binding_count,
                    body: then_body,
                    span: arm_span,
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 8],
                    binding_count: 0,
                    body: else_body,
                    span: Span::new(then_span.start, end_pos),
                },
            ];
            let (arm_start, arm_count) = self
                .table
                .pod
                .push_match_arms_with_muts_and_refs(
                    &arms,
                    &[parsed.legacy_mut_mask, 0],
                    &[parsed.legacy_ref_mask, 0],
                );
            let full_sp = Span::new(kw.span.start, end_pos);
            let match_e = self.table.pod.push_expr(
                ExprView::Match {
                    scrutinee: scrut_expr,
                    arm_start,
                    arm_count,
                },
                full_sp,
            );
            let can_return_match = has_else
                && (then_has_tail || else_has_tail)
                && !self.in_expr_block
                && self.current_return_ty != TypeId::UNIT
                && self.current_return_ty != TypeId::UNKNOWN
                && self.peek().kind == TokenKind::RBrace;
            if can_return_match {
                let ret_expr = self.promote_tail_expr_to_return(match_e, full_sp);
                out.push((ret_expr, full_sp));
            } else {
                if has_else && (then_has_tail || else_has_tail) && self.peek().kind == TokenKind::RBrace {
                    self.last_stmt_is_unsemi_expr = true;
                }
                out.push((StmtView::Expr(match_e), full_sp));
            }
            return;
        }
        let mut branches: Vec<(u32, ExprId, Vec<(StmtView, Span)>, Span, bool)> = Vec::new();
        let mut cur_start = kw.span.start;
        let (mut else_items, mut else_has_tail, mut has_else, mut end_pos) = (Vec::new(), false, false, kw.span.end);
        loop {
            let prev_disallow = self.disallow_unknown_struct_lit;
            self.disallow_unknown_struct_lit = true;
            let cond = self.parse_expr(0);
            self.disallow_unknown_struct_lit = prev_disallow;
            out.extend(self.pending_stmts.drain(..));
            let (then_items, then_span, then_has_tail) = self.parse_non_tail_stmt_vec_tail();
            branches.push((cur_start, cond, then_items, then_span, then_has_tail));
            let _ = end_pos;
            end_pos = then_span.end;
            if self.peek().kind != TokenKind::KwElse {
                break;
            }
            has_else = true;
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                if self.peek_n(1).kind == TokenKind::KwLet {
                    let prev_expr_blk = self.in_expr_block;
                    self.in_expr_block = true;
                    self.parse_stmt_into(&mut else_items);
                    self.in_expr_block = prev_expr_blk;
                    else_has_tail = self.last_stmt_is_unsemi_expr;
                    end_pos = else_items.last().map(|x| x.1.end).unwrap_or(then_span.end);
                    break;
                }
                cur_start = self.advance().span.start;
                continue;
            }
            let (ei, es, et) = self.parse_non_tail_stmt_vec_tail();
            else_items = ei;
            else_has_tail = et;
            end_pos = es.end;
            break;
        }
        let mut acc_else = else_items;
        let mut acc_else_tail = else_has_tail;
        let mut acc_has_else = has_else;
        let mut acc_end = end_pos;
        for idx in (0..branches.len()).rev() {
            let (b_start, cond, mut then_items, then_span, then_has_tail) = branches.remove(idx);
            let eff_end = if acc_has_else { acc_end } else { then_span.end };
            let is_outer_tail_if = idx == 0
                && acc_has_else
                && (then_has_tail || acc_else_tail)
                && !self.in_expr_block
                && self.current_return_ty != TypeId::UNIT
                && self.current_return_ty != TypeId::UNKNOWN
                && self.peek().kind == TokenKind::RBrace;
            if is_outer_tail_if {
                self.promote_tail_if_vec(&mut then_items, then_has_tail);
                self.promote_tail_if_vec(&mut acc_else, acc_else_tail);
            }
            let then_len = then_items.len() as u16;
            let else_len = acc_else.len() as u16;
            then_items.extend(std::mem::take(&mut acc_else));
            let (then_start, _) = self.table.pod.push_stmts(&then_items);
            if !is_outer_tail_if && acc_has_else && (then_has_tail || acc_else_tail) {
                self.tail_if_meta
                    .insert((then_start, then_len, else_len), (then_has_tail, acc_else_tail));
            }
            let stmt = (
                StmtView::IfStmt { cond, then_start, then_len, else_len },
                Span::new(b_start, eff_end),
            );
            if idx == 0 {
                self.last_stmt_is_unsemi_expr =
                    acc_has_else && (then_has_tail || acc_else_tail) && self.peek().kind == TokenKind::RBrace;
                out.push(stmt);
            } else {
                acc_else = vec![stmt];
                acc_else_tail = acc_has_else && (then_has_tail || acc_else_tail);
                acc_has_else = true;
                acc_end = eff_end;
            }
        }
    }
}
