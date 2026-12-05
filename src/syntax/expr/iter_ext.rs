//! Extended iterator helpers (`BTreeSet::iter().cloned().collect()` and
//! `FilterMap` `Some`/`_` match wrapping) for `rux::syntax::expr`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `state`, and `sugar` (zero cyclic imports upward).

use crate::core::cold_meta::{MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::emit_vec_push_stmt;

pub(super) fn wrap_filter_map_some_match(
    table: &mut AstTable,
    opt_sym: SymbolId,
    opt_enum_sym: SymbolId,
    some_sym: SymbolId,
    val_sym: SymbolId,
    cur_stmts: &[(StmtView, Span)],
    outer: &mut Vec<(StmtView, Span)>,
    sp: Span,
) {
    let scrutinee = table.pod.push_expr(ExprView::Var(opt_sym), sp);
    let (then_start, then_len_u32) = table.pod.push_stmts(cur_stmts);
    let arm0_body = table.pod.push_expr(
        ExprView::Block {
            stmt_start: then_start,
            stmt_len: then_len_u32 as u16,
            tail: ExprId::NONE,
        },
        sp,
    );
    let arm1_body = table.pod.push_expr(
        ExprView::Block {
            stmt_start: 0,
            stmt_len: 0,
            tail: ExprId::NONE,
        },
        sp,
    );
    let (arm0_sp, arm1_sp) = table.cold.alloc_synthetic_arm_spans(sp);
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: arm0_sp,
        guard: None,
        pat: MatchPatKind::Variant {
            enum_name: opt_enum_sym,
            variant_name: some_sym,
            subpats: vec![MatchPatKind::Binding(val_sym)],
        },
    });
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: arm1_sp,
        guard: None,
        pat: MatchPatKind::Wildcard,
    });
    let mut bindings0 = [SymbolId::NONE; 8];
    bindings0[0] = val_sym;
    let arms = [
        MatchArm {
            enum_name: opt_enum_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bindings0,
            binding_count: 1,
            body: arm0_body,
            span: arm0_sp,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: arm1_body,
            span: arm1_sp,
        },
    ];
    let (arm_start, arm_count) = table.pod.push_match_arms(&arms);
    let match_e = table.pod.push_expr(
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        },
        sp,
    );
    outer.push((StmtView::Expr(match_e), sp));
}

impl<'a> PodParser<'a> {
    pub(super) fn try_lower_btreeset_iter_chain(&mut self, coll_expr: ExprId) -> Option<ExprId> {
        let rty = self.resolve_expr_type(coll_expr)?;
        let TypeKind::Struct(sidx) = rty.strip_ref().classify() else {
            return None;
        };
        let (sname, elem_ty) = {
            let sd = self.table.structs.get(sidx)?;
            let sn = self.table.symbols.resolve(sd.name);
            let short = sn.rsplit("::").next().unwrap_or(sn);
            if !short.starts_with("BTreeSet__") {
                return None;
            }
            let ety = sd
                .fields
                .first()
                .and_then(|f| f.ty.strip_one_raw_ptr())
                .map(|(pt, _)| pt)?;
            (sn.to_string(), ety)
        };

        let saved_cursor = self.cursor;
        let saved_err = self.errors.len();
        let saved_pending = self.pending_stmts.len();

        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");

        let mut do_clone = false;
        while self.peek().kind == TokenKind::Dot && self.peek_n(1).kind == TokenKind::Ident {
            let mname = self.peek_n_lex(1);
            if !matches!(mname, "cloned" | "copied") {
                break;
            }
            do_clone |= mname == "cloned";
            self.advance();
            self.advance();
            self.expect(TokenKind::LParen, "`(`");
            self.expect(TokenKind::RParen, "`)`");
        }
        if self.peek().kind != TokenKind::Dot
            || self.peek_n(1).kind != TokenKind::Ident
            || self.peek_n_lex(1) != "collect"
        {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err);
            self.pending_stmts.truncate(saved_pending);
            return None;
        }
        self.advance(); // `.`
        let term_tok = self.advance(); // `collect`
        if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt {
            self.advance();
            self.skip_angle_args();
        }
        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");
        let sp = Span::new(self.span_of(coll_expr).start, term_tok.span.end);

        let coll_sym = match self.table.pod.expr_node(coll_expr).map(|(v, _)| v) {
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
            _ => {
                let tmp = self.fresh_synth_sym("bt_src");
                self.pending_stmts.push((
                    StmtView::Let {
                        name: tmp,
                        mutable: false,
                        ty: rty.strip_ref(),
                        init: coll_expr,
                    },
                    sp,
                ));
                tmp
            }
        };

        let out_sym = self.fresh_synth_sym("bt_vec");
        self.vec_vars.insert(out_sym, elem_ty);
        let new_fn = self.table.symbols.intern("Vec::new");
        let new_vec = self.table.pod.push_expr(
            ExprView::Call {
                callee: new_fn,
                list_start: 0,
                arg_count: 0,
            },
            sp,
        );
        self.pending_stmts.push((
            StmtView::Let {
                name: out_sym,
                mutable: true,
                ty: TypeId::vec_of(elem_ty),
                init: new_vec,
            },
            sp,
        ));

        let coll_ref = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: coll_sym,
            },
            sp,
        );
        let len_fn = self.table.symbols.intern(&format!("{}::len", sname));
        let (lls, llc) = self.table.pod.push_expr_list(&[coll_ref]);
        let len_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: len_fn,
                list_start: lls,
                arg_count: llc,
            },
            sp,
        );
        let len_sym = self.fresh_synth_sym("bt_len");
        self.pending_stmts.push((
            StmtView::Let {
                name: len_sym,
                mutable: false,
                ty: TypeId::USIZE,
                init: len_call,
            },
            sp,
        ));

        let idx_sym = self.fresh_synth_sym("bt_i");
        let zero_i = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        let zero_u = self.table.pod.push_expr(
            ExprView::Cast {
                expr: zero_i,
                ty: TypeId::USIZE,
            },
            sp,
        );
        self.pending_stmts.push((
            StmtView::Let {
                name: idx_sym,
                mutable: true,
                ty: TypeId::USIZE,
                init: zero_u,
            },
            sp,
        ));

        let idx_cond = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let len_cond = self.table.pod.push_expr(ExprView::Var(len_sym), sp);
        let cond = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::ULt,
                lhs: idx_cond,
                rhs: len_cond,
            },
            sp,
        );

        let coll_ref2 = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: coll_sym,
            },
            sp,
        );
        let idx_arg = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let elem_at_fn = self.table.symbols.intern(&format!("{}::__elem_at", sname));
        let (els, elc) = self.table.pod.push_expr_list(&[coll_ref2, idx_arg]);
        let elem_ref = self.table.pod.push_expr(
            ExprView::Call {
                callee: elem_at_fn,
                list_start: els,
                arg_count: elc,
            },
            sp,
        );
        let item_val = if !self.is_copy_type_syntax(elem_ty) || do_clone {
            if elem_ty == TypeId::STRING {
                let cf = self.table.symbols.intern("String::clone");
                let (cls, clc) = self.table.pod.push_expr_list(&[elem_ref]);
                self.table.pod.push_expr(
                    ExprView::Call {
                        callee: cf,
                        list_start: cls,
                        arg_count: clc,
                    },
                    sp,
                )
            } else if !self.is_copy_type_syntax(elem_ty) {
                let clone_name = match elem_ty.classify() {
                    TypeKind::Struct(es) => format!(
                        "{}::clone",
                        self.table
                            .structs
                            .get(es)
                            .map(|s| self.table.symbols.resolve(s.name))
                            .unwrap_or("Clone")
                    ),
                    _ => "Clone::clone".to_string(),
                };
                let cf = self.table.symbols.intern(&clone_name);
                let (cls, clc) = self.table.pod.push_expr_list(&[elem_ref]);
                self.table.pod.push_expr(
                    ExprView::Call {
                        callee: cf,
                        list_start: cls,
                        arg_count: clc,
                    },
                    sp,
                )
            } else {
                self.table.pod.push_expr(ExprView::Deref(elem_ref), sp)
            }
        } else {
            self.table.pod.push_expr(ExprView::Deref(elem_ref), sp)
        };
        let push_st = emit_vec_push_stmt(&mut self.table, out_sym, item_val, sp);
        let idx_lhs = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let one_i = self.table.pod.push_expr(ExprView::IntLit(1), sp);
        let one_u = self.table.pod.push_expr(
            ExprView::Cast {
                expr: one_i,
                ty: TypeId::USIZE,
            },
            sp,
        );
        let next_idx = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: idx_lhs,
                rhs: one_u,
            },
            sp,
        );
        let inc_st = (
            StmtView::Assign {
                target: idx_sym,
                value: next_idx,
            },
            sp,
        );
        let (bs, bl) = self.table.pod.push_stmts(&[push_st, inc_st]);
        self.pending_stmts.push((
            StmtView::While {
                cond,
                body_start: bs,
                body_len: bl,
            },
            sp,
        ));
        Some(self.table.pod.push_expr(ExprView::Var(out_sym), sp))
    }

    pub(super) fn rewrite_std_net_str_call(&self, name: &str, args: &[ExprId]) -> Option<String> {
        let ok = args.len() == 1 && (self.is_slice_expr(args[0]) || self.is_string_expr(args[0]));
        if !ok {
            return None;
        }
        match name {
            "std::net::TcpListener::bind" => Some("std::net::TcpListener::bind_str".into()),
            "std::net::TcpStream::connect" => Some("std::net::TcpStream::connect_str".into()),
            _ => None,
        }
    }
}
