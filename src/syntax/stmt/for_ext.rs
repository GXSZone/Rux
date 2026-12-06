//! Extended `for` loop lowering for `BTreeMap::iter()`, `BTreeSet::iter()`,
//! `ReadDir`, and owned `Vec<NonCopy>` consumption in `rux::syntax::stmt`.

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{emit_for_range_loop, emit_while_let_loop};

fn strip_std_coll_short(sname: &str) -> &str {
    sname.rsplit("::").next().unwrap_or(sname)
}

impl<'a> PodParser<'a> {
    pub(super) fn try_emit_for_chunks_exact(
        &mut self,
        kw_span: Span,
        var_span: Span,
        single_sym: SymbolId,
        coll_expr: ExprId,
        chunk_size: ExprId,
        is_slice: bool,
        elem_slice_ty: TypeId,
        out: &mut Vec<(StmtView, Span)>,
    ) -> bool {
        let coll_sym = match self.table.pod.expr_node(coll_expr).map(|(v, _)| v) {
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
            _ => {
                let tmp = self.fresh_synth_sym("for_chk_src");
                let cty = self.resolve_expr_type(coll_expr).unwrap_or(TypeId::VEC_I32);
                out.push((StmtView::Let { name: tmp, mutable: false, ty: cty, init: coll_expr }, var_span));
                tmp
            }
        };
        let sz_sym = self.fresh_synth_sym("chk_sz");
        out.push((StmtView::Let { name: sz_sym, mutable: false, ty: TypeId::USIZE, init: chunk_size }, var_span));
        let coll_v = self.table.pod.push_expr(ExprView::Var(coll_sym), var_span);
        let len_e = if is_slice {
            self.table.pod.push_expr(ExprView::SliceLen(coll_v), var_span)
        } else {
            let lfn = self.table.symbols.intern("Vec::len");
            let (ls, lc) = self.table.pod.push_expr_list(&[coll_v]);
            self.table.pod.push_expr(ExprView::Call { callee: lfn, list_start: ls, arg_count: lc }, var_span)
        };
        let sz_v0 = self.table.pod.push_expr(ExprView::Var(sz_sym), var_span);
        let n_chunks_e = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UDiv, lhs: len_e, rhs: sz_v0 }, var_span);
        let end_sym = self.fresh_synth_sym("chk_end");
        out.push((StmtView::Let { name: end_sym, mutable: false, ty: TypeId::USIZE, init: n_chunks_e }, var_span));
        let idx_sym = self.fresh_synth_sym("chk_i");
        let z0 = self.table.pod.push_expr(ExprView::IntLit(0), var_span);
        let z_u = self.table.pod.push_expr(ExprView::Cast { expr: z0, ty: TypeId::USIZE }, var_span);
        out.push((StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::USIZE, init: z_u }, var_span));

        let saved = vec![self.save_and_bind_iter_var_borrowed(single_sym, elem_slice_ty, false)];
        let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
        self.restore_iter_var_bindings(saved);

        let i_v1 = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let sz_v1 = self.table.pod.push_expr(ExprView::Var(sz_sym), var_span);
        let start_e = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Mul, lhs: i_v1, rhs: sz_v1 }, var_span);
        let start_sym = self.fresh_synth_sym("chk_s");
        let st_let = (StmtView::Let { name: start_sym, mutable: false, ty: TypeId::USIZE, init: start_e }, var_span);
        let sv1 = self.table.pod.push_expr(ExprView::Var(start_sym), var_span);
        let sz_v2 = self.table.pod.push_expr(ExprView::Var(sz_sym), var_span);
        let end_slice_e = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sv1, rhs: sz_v2 }, var_span);
        let c_b = self.table.pod.push_expr(ExprView::Var(coll_sym), var_span);
        let sv2 = self.table.pod.push_expr(ExprView::Var(start_sym), var_span);
        let sub_e = self.table.pod.push_expr(ExprView::SubSlice { base: c_b, start: sv2, end: end_slice_e }, var_span);
        let bind_st = (StmtView::Let { name: single_sym, mutable: false, ty: elem_slice_ty, init: sub_e }, var_span);
        let i_v2 = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let one_i = self.table.pod.push_expr(ExprView::IntLit(1), var_span);
        let one_u = self.table.pod.push_expr(ExprView::Cast { expr: one_i, ty: TypeId::USIZE }, var_span);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_v2, rhs: one_u }, var_span);
        let inc_st = (StmtView::Assign { target: idx_sym, value: next_i }, var_span);

        let mut loop_body = vec![st_let, bind_st, inc_st];
        loop_body.append(&mut user_body);
        let (bs, bl) = self.table.pod.push_stmts(&loop_body);
        let i_c = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let e_c = self.table.pod.push_expr(ExprView::Var(end_sym), var_span);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: i_c, rhs: e_c }, var_span);
        out.push((StmtView::While { cond, body_start: bs, body_len: bl }, Span::new(kw_span.start, blk_span.end)));
        true
    }

    pub(super) fn try_emit_for_iter_mut_zip(
        &mut self,
        kw_span: Span,
        var_span: Span,
        tuple_pat: Option<(SymbolId, SymbolId)>,
        lhs_expr: ExprId,
        rhs_expr: ExprId,
        out: &mut Vec<(StmtView, Span)>,
    ) -> bool {
        let Some((lhs_bind, rhs_bind)) = tuple_pat else {
            return false;
        };
        let lhs_ty = self.resolve_expr_type(lhs_expr).unwrap_or(TypeId::VEC_I32);
        let rhs_ty = self.resolve_expr_type(rhs_expr).unwrap_or(TypeId::VEC_I32);
        let coll_info = |this: &PodParser<'_>, e: ExprId, ty: TypeId| -> (TypeId, Option<u32>, bool) {
            let bare = ty.strip_ref();
            match bare.classify() {
                TypeKind::Vec(et) => (et, None, false),
                TypeKind::Array(et, n) => (et, Some(n as u32), false),
                TypeKind::ArrayI32(n) => (TypeId::I32, Some(n as u32), false),
                _ => {
                    if let Some((et, n)) = this.is_array_expr(e) {
                        (et, Some(n), false)
                    } else {
                        (bare.slice_elem_ty().unwrap_or(TypeId::I32), None, true)
                    }
                }
            }
        };
        let (lhs_elem_ty, lhs_arr_len, lhs_is_slice) = coll_info(self, lhs_expr, lhs_ty);
        let (rhs_elem_ty, rhs_arr_len, rhs_is_slice) = coll_info(self, rhs_expr, rhs_ty);
        let bind_coll = |this: &mut PodParser<'_>, e: ExprId, ty: TypeId, pfx: &str, out: &mut Vec<(StmtView, Span)>| {
            match this.table.pod.expr_node(e).map(|(v, _)| v) {
                Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
                _ => {
                    let tmp = this.fresh_synth_sym(pfx);
                    out.push((StmtView::Let { name: tmp, mutable: false, ty, init: e }, var_span));
                    tmp
                }
            }
        };
        let lhs_sym = bind_coll(self, lhs_expr, lhs_ty, "zip_lhs", out);
        let rhs_sym = bind_coll(self, rhs_expr, rhs_ty, "zip_rhs", out);
        let len_of = |this: &mut PodParser<'_>, sym: SymbolId, arr: Option<u32>, sl: bool| {
            if let Some(n) = arr {
                this.table.pod.push_expr(ExprView::IntLit(n as i32), var_span)
            } else {
                let cv = this.table.pod.push_expr(ExprView::Var(sym), var_span);
                let l = if sl {
                    this.table.pod.push_expr(ExprView::SliceLen(cv), var_span)
                } else {
                    let lfn = this.table.symbols.intern("Vec::len");
                    let (ls, lc) = this.table.pod.push_expr_list(&[cv]);
                    this.table.pod.push_expr(ExprView::Call { callee: lfn, list_start: ls, arg_count: lc }, var_span)
                };
                this.table.pod.push_expr(ExprView::Cast { expr: l, ty: TypeId::I32 }, var_span)
            }
        };
        let l_len = len_of(self, lhs_sym, lhs_arr_len, lhs_is_slice);
        let r_len = len_of(self, rhs_sym, rhs_arr_len, rhs_is_slice);
        let l_sym = self.fresh_synth_sym("zp_l");
        let r_sym = self.fresh_synth_sym("zp_r");
        out.push((StmtView::Let { name: l_sym, mutable: false, ty: TypeId::I32, init: l_len }, var_span));
        out.push((StmtView::Let { name: r_sym, mutable: false, ty: TypeId::I32, init: r_len }, var_span));
        let lv1 = self.table.pod.push_expr(ExprView::Var(l_sym), var_span);
        let rv1 = self.table.pod.push_expr(ExprView::Var(r_sym), var_span);
        let lv2 = self.table.pod.push_expr(ExprView::Var(l_sym), var_span);
        let rv2 = self.table.pod.push_expr(ExprView::Var(r_sym), var_span);
        let min_c = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: lv1, rhs: rv1 }, var_span);
        let min_e = self.table.pod.push_expr(ExprView::If { cond: min_c, then_expr: lv2, else_expr: rv2, has_else: true }, var_span);
        let end_sym = self.fresh_synth_sym("zp_end");
        out.push((StmtView::Let { name: end_sym, mutable: false, ty: TypeId::I32, init: min_e }, var_span));
        let idx_sym = self.fresh_synth_sym("zp_i");
        let zero = self.table.pod.push_expr(ExprView::IntLit(0), var_span);
        out.push((StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::I32, init: zero }, var_span));

        let lhs_ref_ty = TypeId::ref_of_elem(lhs_elem_ty, BorrowKind::Mutable);
        let mut saved = Vec::new();
        if lhs_bind != SymbolId::NONE {
            saved.push(self.save_and_bind_iter_var_borrowed(lhs_bind, lhs_ref_ty, true));
        }
        if rhs_bind != SymbolId::NONE {
            let rhs_bor = !self.is_copy_type_syntax(rhs_elem_ty);
            saved.push(self.save_and_bind_iter_var_borrowed(rhs_bind, rhs_elem_ty, rhs_bor));
        }
        let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
        self.restore_iter_var_bindings(saved);

        let mut head = Vec::new();
        if lhs_bind != SymbolId::NONE {
            let iv = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let mut_ref = crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, BorrowKind::Mutable, lhs_sym, iv, var_span);
            head.push((StmtView::Let { name: lhs_bind, mutable: false, ty: lhs_ref_ty, init: mut_ref }, var_span));
        }
        if rhs_bind != SymbolId::NONE {
            let iv = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let r_init = if !self.is_copy_type_syntax(rhs_elem_ty) {
                crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, BorrowKind::Shared, rhs_sym, iv, var_span)
            } else if rhs_is_slice {
                let rv = self.table.pod.push_expr(ExprView::Var(rhs_sym), var_span);
                self.table.pod.push_expr(ExprView::SliceIndex { base: rv, index: iv }, var_span)
            } else {
                self.table.pod.push_expr(ExprView::ArrayIndex { base: rhs_sym, index: iv }, var_span)
            };
            head.push((StmtView::Let { name: rhs_bind, mutable: false, ty: rhs_elem_ty, init: r_init }, var_span));
        }
        let iv_inc = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let one = self.table.pod.push_expr(ExprView::IntLit(1), var_span);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: iv_inc, rhs: one }, var_span);
        head.push((StmtView::Assign { target: idx_sym, value: next_i }, var_span));
        head.append(&mut user_body);
        let (bs, bl) = self.table.pod.push_stmts(&head);
        let ic = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let ec = self.table.pod.push_expr(ExprView::Var(end_sym), var_span);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: ic, rhs: ec }, var_span);
        out.push((StmtView::While { cond, body_start: bs, body_len: bl }, Span::new(kw_span.start, blk_span.end)));
        true
    }

    pub(super) fn try_emit_for_btree_iter(
        &mut self,
        kw_span: Span,
        var_span: Span,
        tuple_pat: Option<(SymbolId, SymbolId)>,
        single_sym: SymbolId,
        start_or_coll: ExprId,
        out: &mut Vec<(StmtView, Span)>,
    ) -> bool {
        let Some((
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            },
            _,
        )) = self.table.pod.expr_node(start_or_coll)
        else {
            return false;
        };
        let cname = self.table.symbols.resolve(callee).to_string();
        if !cname.ends_with("::iter") || arg_count < 1 {
            return false;
        }
        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
        let Some(rty) = self.resolve_expr_type(recv) else {
            return false;
        };
        let TypeKind::Struct(sidx) = rty.strip_ref().classify() else {
            return false;
        };
        let Some((sname, is_map, ty_a, ty_b)) = self.table.structs.get(sidx).and_then(|sd| {
            let sn = self.table.symbols.resolve(sd.name);
            let short = strip_std_coll_short(sn);
            if short.starts_with("BTreeMap__") {
                let k_ty = sd
                    .fields
                    .iter()
                    .find(|f| self.table.symbols.resolve(f.name) == "keys")
                    .and_then(|f| f.ty.strip_one_raw_ptr())
                    .map(|(pt, _)| pt)?;
                let v_ty = sd
                    .fields
                    .iter()
                    .find(|f| self.table.symbols.resolve(f.name) == "vals")
                    .and_then(|f| f.ty.strip_one_raw_ptr())
                    .map(|(pt, _)| pt)?;
                Some((sn.to_string(), true, k_ty, v_ty))
            } else if short.starts_with("BTreeSet__") {
                let e_ty = sd
                    .fields
                    .first()
                    .and_then(|f| f.ty.strip_one_raw_ptr())
                    .map(|(pt, _)| pt)?;
                Some((sn.to_string(), false, e_ty, TypeId::UNIT))
            } else {
                None
            }
        }) else {
            return false;
        };

        let coll_sym = match self.table.pod.expr_node(recv).map(|(v, _)| v) {
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
            _ => {
                let tmp = self.fresh_synth_sym("for_bt");
                out.push((
                    StmtView::Let {
                        name: tmp,
                        mutable: false,
                        ty: rty.strip_ref(),
                        init: recv,
                    },
                    var_span,
                ));
                tmp
            }
        };

        let coll_ref = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: coll_sym,
            },
            var_span,
        );
        let len_fn = self.table.symbols.intern(&format!("{}::len", sname));
        let (lls, llc) = self.table.pod.push_expr_list(&[coll_ref]);
        let len_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: len_fn,
                list_start: lls,
                arg_count: llc,
            },
            var_span,
        );
        let len_sym = self.fresh_synth_sym("bt_len");
        out.push((
            StmtView::Let {
                name: len_sym,
                mutable: false,
                ty: TypeId::USIZE,
                init: len_call,
            },
            var_span,
        ));

        let idx_sym = self.fresh_synth_sym("bt_i");
        let zero_i = self.table.pod.push_expr(ExprView::IntLit(0), var_span);
        let zero_u = self.table.pod.push_expr(
            ExprView::Cast {
                expr: zero_i,
                ty: TypeId::USIZE,
            },
            var_span,
        );
        out.push((
            StmtView::Let {
                name: idx_sym,
                mutable: true,
                ty: TypeId::USIZE,
                init: zero_u,
            },
            var_span,
        ));

        let mut saved = Vec::new();
        let mut loop_head = Vec::new();
        if is_map {
            let (k_sym, v_sym) = match tuple_pat {
                Some((k, v)) => (k, v),
                None => (single_sym, SymbolId::NONE),
            };
            if k_sym != SymbolId::NONE {
                let c_ref = self.table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Shared,
                        target: coll_sym,
                    },
                    var_span,
                );
                let i_var = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
                let key_at = self.table.symbols.intern(&format!("{}::__key_at", sname));
                let (ls, lc) = self.table.pod.push_expr_list(&[c_ref, i_var]);
                let k_call = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: key_at,
                        list_start: ls,
                        arg_count: lc,
                    },
                    var_span,
                );
                saved.push(self.save_and_bind_iter_var_borrowed(k_sym, ty_a, true));
                loop_head.push((
                    StmtView::Let {
                        name: k_sym,
                        mutable: false,
                        ty: TypeId::ref_of_elem(ty_a, BorrowKind::Shared),
                        init: k_call,
                    },
                    var_span,
                ));
            }
            if v_sym != SymbolId::NONE {
                let c_ref = self.table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Shared,
                        target: coll_sym,
                    },
                    var_span,
                );
                let i_var = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
                let val_at = self.table.symbols.intern(&format!("{}::__val_at", sname));
                let (ls, lc) = self.table.pod.push_expr_list(&[c_ref, i_var]);
                let v_call = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: val_at,
                        list_start: ls,
                        arg_count: lc,
                    },
                    var_span,
                );
                saved.push(self.save_and_bind_iter_var_borrowed(v_sym, ty_b, true));
                loop_head.push((
                    StmtView::Let {
                        name: v_sym,
                        mutable: false,
                        ty: TypeId::ref_of_elem(ty_b, BorrowKind::Shared),
                        init: v_call,
                    },
                    var_span,
                ));
            }
        } else {
            let c_ref = self.table.pod.push_expr(
                ExprView::Borrow {
                    kind: BorrowKind::Shared,
                    target: coll_sym,
                },
                var_span,
            );
            let i_var = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
            let elem_at = self.table.symbols.intern(&format!("{}::__elem_at", sname));
            let (ls, lc) = self.table.pod.push_expr_list(&[c_ref, i_var]);
            let e_call = self.table.pod.push_expr(
                ExprView::Call {
                    callee: elem_at,
                    list_start: ls,
                    arg_count: lc,
                },
                var_span,
            );
            saved.push(self.save_and_bind_iter_var_borrowed(single_sym, ty_a, true));
            loop_head.push((
                StmtView::Let {
                    name: single_sym,
                    mutable: false,
                    ty: TypeId::ref_of_elem(ty_a, BorrowKind::Shared),
                    init: e_call,
                },
                var_span,
            ));
        }

        let (mut user_body, blk_span) = self.parse_non_tail_stmt_vec();
        self.restore_iter_var_bindings(saved);

        let idx_lhs = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let one_i = self.table.pod.push_expr(ExprView::IntLit(1), var_span);
        let one_u = self.table.pod.push_expr(
            ExprView::Cast {
                expr: one_i,
                ty: TypeId::USIZE,
            },
            var_span,
        );
        let next_idx = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: idx_lhs,
                rhs: one_u,
            },
            var_span,
        );
        loop_head.push((
            StmtView::Assign {
                target: idx_sym,
                value: next_idx,
            },
            var_span,
        ));
        loop_head.append(&mut user_body);
        let (bs, bl) = self.table.pod.push_stmts(&loop_head);

        let i_cond = self.table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let l_cond = self.table.pod.push_expr(ExprView::Var(len_sym), var_span);
        let cond = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::ULt,
                lhs: i_cond,
                rhs: l_cond,
            },
            var_span,
        );
        out.push((
            StmtView::While {
                cond,
                body_start: bs,
                body_len: bl,
            },
            Span::new(kw_span.start, blk_span.end),
        ));
        true
    }

    pub(super) fn try_emit_for_read_dir(
        &mut self,
        kw_span: Span,
        var_span: Span,
        single_sym: SymbolId,
        start_or_coll: ExprId,
        out: &mut Vec<(StmtView, Span)>,
    ) -> bool {
        let Some(rty) = self.resolve_expr_type(start_or_coll) else {
            return false;
        };
        let TypeKind::Struct(sidx) = rty.strip_ref().classify() else {
            return false;
        };
        let Some(sname) = self
            .table
            .structs
            .get(sidx)
            .map(|sd| self.table.symbols.resolve(sd.name).to_string())
        else {
            return false;
        };
        if strip_std_coll_short(&sname) != "ReadDir" {
            return false;
        }
        let next_name = format!("{}::next", sname);
        let next_sym = self.table.symbols.intern(&next_name);
        let Some(next_fn) = self.table.functions.iter().find(|f| f.name == next_sym) else {
            return false;
        };
        let opt_ty = next_fn.return_ty;
        let TypeKind::Enum(opt_eidx) = opt_ty.classify() else {
            return false;
        };
        let (enum_sym, item_ty) = {
            let Some(ed) = self.table.enums.get(opt_eidx) else {
                return false;
            };
            let item_ty = ed
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == "Some")
                .and_then(|v| v.payload_types.first().copied())
                .unwrap_or(TypeId::I32);
            (ed.name, item_ty)
        };

        let rd_sym = self.fresh_synth_sym("for_rd");
        out.push((
            StmtView::Let {
                name: rd_sym,
                mutable: true,
                ty: rty.strip_ref(),
                init: start_or_coll,
            },
            var_span,
        ));
        let rd_ref = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Mutable,
                target: rd_sym,
            },
            var_span,
        );
        let (nls, nlc) = self.table.pod.push_expr_list(&[rd_ref]);
        let next_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: next_sym,
                list_start: nls,
                arg_count: nlc,
            },
            var_span,
        );

        let saved = vec![self.save_and_bind_iter_var_borrowed(single_sym, item_ty, false)];
        let saved_scope = self.save_lexical_scope();
        let (user_body, blk_span) = self.parse_non_tail_stmt_vec();
        self.restore_lexical_scope(saved_scope);
        self.restore_iter_var_bindings(saved);

        let cont_sym = self.fresh_synth_sym("rd_cont");
        let some_sym = self.table.symbols.intern("Some");
        let mut binds = [SymbolId::NONE; 8];
        binds[0] = single_sym;
        emit_while_let_loop(
            &mut self.table,
            cont_sym,
            Vec::new(),
            next_call,
            enum_sym,
            some_sym,
            binds,
            1,
            0,
            0,
            user_body,
            Span::new(var_span.start, blk_span.end),
            kw_span,
            Span::new(kw_span.start, blk_span.end),
            out,
        );
        true
    }
}

pub(super) fn emit_for_owned_vec_loop(
    table: &mut AstTable,
    owned_sym: SymbolId,
    elem_ty: TypeId,
    var_sym: SymbolId,
    idx_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    mut user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let zero = table.pod.push_expr(ExprView::IntLit(0), var_span);
    let coll_var = table.pod.push_expr(ExprView::Var(owned_sym), var_span);
    let len_fn = table.symbols.intern("Vec::len");
    let (ls, lc) = table.pod.push_expr_list(&[coll_var]);
    let end_expr = table.pod.push_expr(
        ExprView::Call {
            callee: len_fn,
            list_start: ls,
            arg_count: lc,
        },
        var_span,
    );
    let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
    let elem_expr = table.pod.push_expr(
        ExprView::ArrayIndex {
            base: owned_sym,
            index: idx_v,
        },
        var_span,
    );
    user_body.insert(
        0,
        (
            StmtView::Let {
                name: var_sym,
                mutable: true,
                ty: elem_ty,
                init: elem_expr,
            },
            var_span,
        ),
    );
    emit_for_range_loop(
        table,
        idx_sym,
        cur_sym,
        end_sym,
        zero,
        end_expr,
        false,
        user_body,
        var_span,
        full_span,
        out,
    );
}
