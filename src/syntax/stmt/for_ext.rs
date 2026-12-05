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
