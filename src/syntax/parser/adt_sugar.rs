//! Extended `Option`/`Result` combinator and integer wrapping method desugaring for `rux::syntax::parser`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `crate::syntax::state`,
//! and `crate::syntax::sugar` (zero cyclic imports upward).

use crate::core::cold_meta::{MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::lower_adt_method_sugar;

#[inline]
fn is_wrapping_int_ty(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I8
            | TypeId::I16
            | TypeId::I32
            | TypeId::I64
            | TypeId::ISIZE
            | TypeId::U8
            | TypeId::U16
            | TypeId::U32
            | TypeId::U64
            | TypeId::USIZE
    )
}

impl<'a> PodParser<'a> {
    /// Lowers `wrapping_{add,sub,mul}`, `Result::map_err`, and `unwrap_or_default` on ADT/int values.
    pub(super) fn try_lower_adt_method_call_ext(
        &mut self,
        expr: ExprId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if let Some(recv_ty) = self.resolve_expr_type(expr).map(|t| t.strip_ref()) {
            let wrap_op = match mname {
                "wrapping_add" => Some(BinaryOp::Add),
                "wrapping_sub" => Some(BinaryOp::Sub),
                "wrapping_mul" => Some(BinaryOp::Mul),
                _ => None,
            };
            if let (Some(op), Some(&rhs)) = (wrap_op, args.first()) {
                if is_wrapping_int_ty(recv_ty) && args.len() == 1 {
                    let bin = self
                        .table
                        .pod
                        .push_expr(ExprView::Binary { op, lhs: expr, rhs }, sp);
                    return Some(
                        self.table
                            .pod
                            .push_expr(ExprView::Cast { expr: bin, ty: recv_ty }, sp),
                    );
                }
            }
        }
        if mname == "map_err" && args.len() == 1 {
            if let Some(sugared) = self.try_desugar_result_map_err(expr, args[0], sp) {
                return Some(sugared);
            }
        }
        if mname == "unwrap_or_default" && args.is_empty() {
            if let Some(def_expr) = self.build_adt_ok_default_expr(expr, sp) {
                let resolved_enum = self
                    .resolve_expr_type(expr)
                    .and_then(|t| match t.classify() {
                        TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                        _ => None,
                    })
                    .map(|e| self.table.symbols.resolve(e.name).to_string());
                let enum_str = resolved_enum.unwrap_or_else(|| {
                    if self.is_result_expr(expr) {
                        "Result".to_string()
                    } else {
                        "Option".to_string()
                    }
                });
                let bind_sym = self.fresh_synth_sym("adt_v");
                if let Some(sugared) = lower_adt_method_sugar(
                    &mut self.table,
                    expr,
                    "unwrap_or",
                    Some(def_expr),
                    &enum_str,
                    sp,
                    bind_sym,
                ) {
                    return Some(sugared);
                }
            }
        }
        None
    }

    fn build_adt_ok_default_expr(&mut self, recv: ExprId, sp: Span) -> Option<ExprId> {
        let recv_ty = self.resolve_expr_type(recv)?.strip_ref();
        let TypeKind::Enum(eidx) = recv_ty.classify() else {
            return Some(self.table.pod.push_expr(ExprView::IntLit(0), sp));
        };
        let ed = self.table.enums.get(eidx)?;
        let ok_ty = ed
            .variants
            .iter()
            .find(|v| matches!(self.table.symbols.resolve(v.name), "Ok" | "Some"))
            .and_then(|v| v.payload_types.first().copied())
            .unwrap_or(TypeId::I32);
        if ok_ty == TypeId::STRING {
            let new_fn = self.table.symbols.intern("String::new");
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee: new_fn,
                    list_start: 0,
                    arg_count: 0,
                },
                sp,
            ));
        }
        if let TypeKind::Vec(_) = ok_ty.classify() {
            let new_fn = self.table.symbols.intern("Vec::new");
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee: new_fn,
                    list_start: 0,
                    arg_count: 0,
                },
                sp,
            ));
        }
        if ok_ty == TypeId::BOOL {
            return Some(self.table.pod.push_expr(ExprView::BoolLit(false), sp));
        }
        Some(self.table.pod.push_expr(ExprView::IntLit(0), sp))
    }

    fn try_desugar_result_map_err(
        &mut self,
        recv: ExprId,
        mapper_expr: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let recv_ty = self.resolve_expr_type(recv)?.strip_ref();
        let TypeKind::Enum(eidx) = recv_ty.classify() else {
            return None;
        };
        let (orig_enum_sym, ok_ty) = {
            let ed = self.table.enums.get(eidx)?;
            let ename = self.table.symbols.resolve(ed.name);
            if ename != "Result" && !ename.starts_with("__Result_") {
                return None;
            }
            let ok_ty = ed
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                .and_then(|v| v.payload_types.first().copied())
                .unwrap_or(TypeId::I32);
            (ed.name, ok_ty)
        };

        let ok_sym = self.table.symbols.intern("Ok");
        let err_sym = self.table.symbols.intern("Err");
        let v_sym = self.fresh_synth_sym("me_ok");
        let e_sym = self.fresh_synth_sym("me_err");
        let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);

        let (mapped_err_call, new_err_ty) = match self.table.pod.expr_node(mapper_expr).map(|(v, _)| v) {
            Some(ExprView::Closure { closure_idx, .. }) => {
                let meta = self.table.cold.closure_meta(closure_idx)?.clone();
                let env_ty = meta
                    .env_struct_idx
                    .map(|sidx| TypeId::struct_type(sidx as u32))
                    .unwrap_or(TypeId::I32);
                let env_sym = self.fresh_synth_sym("me_env");
                self.pending_stmts.push((
                    StmtView::Let {
                        name: env_sym,
                        mutable: true,
                        ty: env_ty,
                        init: mapper_expr,
                    },
                    sp,
                ));
                let env_ref = self.table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Mutable,
                        target: env_sym,
                    },
                    sp,
                );
                let (als, alc) = self.table.pod.push_expr_list(&[env_ref, e_var]);
                let call = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: meta.call_mut_fn_name,
                        list_start: als,
                        arg_count: alc,
                    },
                    sp,
                );
                (call, meta.return_ty)
            }
            _ => {
                let (als, alc) = self.table.pod.push_expr_list(&[e_var]);
                let call = self.table.pod.push_expr(
                    ExprView::FnPtrCall {
                        fn_expr: mapper_expr,
                        list_start: als,
                        arg_count: alc,
                    },
                    sp,
                );
                let ret_ty = self
                    .resolve_expr_type(mapper_expr)
                    .and_then(|t| t.fn_ptr_idx())
                    .and_then(|i| self.table.cold.fn_ptr_sig(i))
                    .map(|s| s.return_ty)
                    .unwrap_or(TypeId::STRING);
                (call, ret_ty)
            }
        };

        let new_eidx = self.ensure_result_enum(ok_ty, new_err_ty);
        let new_enum_sym = self.table.enums[new_eidx].name;

        let v_var = self.table.pod.push_expr(ExprView::Var(v_sym), sp);
        let (ok_ls, ok_len) = self.table.pod.push_expr_list(&[v_var]);
        let ok_body = self.table.pod.push_expr(
            ExprView::EnumInit {
                enum_name: new_enum_sym,
                variant: ok_sym,
                list_start: ok_ls,
                payload_len: ok_len as u8,
            },
            sp,
        );

        let (err_ls, err_len) = self.table.pod.push_expr_list(&[mapped_err_call]);
        let err_body = self.table.pod.push_expr(
            ExprView::EnumInit {
                enum_name: new_enum_sym,
                variant: err_sym,
                list_start: err_ls,
                payload_len: err_len as u8,
            },
            sp,
        );

        let (arm0_sp, arm1_sp) = self.table.cold.alloc_synthetic_arm_spans(sp);
        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm0_sp,
            guard: None,
            pat: MatchPatKind::Variant {
                enum_name: orig_enum_sym,
                variant_name: ok_sym,
                subpats: vec![MatchPatKind::Binding(v_sym)],
            },
        });
        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm1_sp,
            guard: None,
            pat: MatchPatKind::Variant {
                enum_name: orig_enum_sym,
                variant_name: err_sym,
                subpats: vec![MatchPatKind::Binding(e_sym)],
            },
        });
        let mut ok_binds = [SymbolId::NONE; 8];
        ok_binds[0] = v_sym;
        let mut err_binds = [SymbolId::NONE; 8];
        err_binds[0] = e_sym;
        let arms = [
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: ok_sym,
                is_wildcard: false,
                bindings: ok_binds,
                binding_count: 1,
                body: ok_body,
                span: arm0_sp,
            },
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: err_sym,
                is_wildcard: false,
                bindings: err_binds,
                binding_count: 1,
                body: err_body,
                span: arm1_sp,
            },
        ];
        let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
        Some(self.table.pod.push_expr(
            ExprView::Match {
                scrutinee: recv,
                arm_start,
                arm_count,
            },
            sp,
        ))
    }
}
