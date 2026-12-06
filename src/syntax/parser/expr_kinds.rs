//! Expression kind predicates, index lowering, unsigned binary ops, and match
//! binding inference helpers for [PodParser].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn is_map_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Map(_, _))
        )
    }

    pub(in crate::syntax) fn is_vec_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Vec(_))
        )
    }

    pub(in crate::syntax) fn is_array_expr(&self, expr: ExprId) -> Option<(TypeId, u32)> {
        match self.resolve_expr_type(expr).map(|t| t.classify()) {
            Some(TypeKind::ArrayI32(n)) => Some((TypeId::I32, n as u32)),
            Some(TypeKind::Array(elem, n)) => Some((elem, n as u32)),
            _ => None,
        }
    }

    pub(in crate::syntax) fn is_result_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) if self.result_vars.contains(&sym) => true,
            Some(ExprView::EnumInit { enum_name, .. }) => {
                let en = self.table.symbols.resolve(enum_name);
                en == "Result" || en.starts_with("__Result_")
            }
            Some(ExprView::Call { callee, .. })
                if matches!(
                    self.table.symbols.resolve(callee),
                    "__rux_str_parse_i32" | "__rux_fs_read_to_string" | "__rux_fs_read"
                ) =>
            {
                true
            }
            _ => matches!(
                self.resolve_expr_type(expr).map(|t| t.classify()),
                Some(TypeKind::Enum(eidx))
                    if self
                        .table
                        .enums
                        .get(eidx)
                        .map(|e| {
                            let en = self.table.symbols.resolve(e.name);
                            en == "Result" || en.starts_with("__Result_")
                        })
                        .unwrap_or(false)
            ),
        }
    }

    pub(in crate::syntax) fn is_slice_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. }) => {
                true
            }
            Some(ExprView::Call { callee, .. })
                if matches!(
                    self.table.symbols.resolve(callee),
                    "String::as_str" | "String::as_bytes"
                ) =>
            {
                true
            }
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if self.table.symbols.resolve(callee) == "__rux_str_trim" => {
                if arg_count >= 1 {
                    let arg0 = self.table.pod.expr_list(list_start, arg_count)[0];
                    !self.is_string_expr(arg0)
                } else {
                    true
                }
            }
            Some(ExprView::If { then_expr, else_expr, has_else, .. }) => {
                self.is_slice_expr(then_expr) || (has_else && else_expr != ExprId::NONE && self.is_slice_expr(else_expr))
            }
            _ => matches!(
                self.resolve_expr_type(expr).map(|t| t.strip_ref()),
                Some(TypeId::BYTES | TypeId::STR)
            ),
        }
    }

    pub(in crate::syntax) fn lower_index_postfix(
        &mut self,
        expr: ExprId,
        index: ExprId,
        sp: Span,
    ) -> ExprId {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if self.table.symbols.resolve(callee) == "String::as_bytes" && arg_count >= 1 => {
                let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                self.push_recv_call("String::byte_at", recv, &[index], sp)
            }
            Some(ExprView::Var(bs)) if self.bytes_alias_str.contains_key(&bs) => {
                let str_sym = self.bytes_alias_str[&bs];
                let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                self.push_recv_call("String::byte_at", s_var, &[index], sp)
            }
            _ if self.is_map_expr(expr) => {
                self.push_recv_call("HashMap::index", expr, &[index], sp)
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. })
                if !self.slice_vars.contains(&sym) =>
            {
                self.table
                    .pod
                    .push_expr(ExprView::ArrayIndex { base: sym, index }, sp)
            }
            _ => self
                .table
                .pod
                .push_expr(ExprView::SliceIndex { base: expr, index }, sp),
        }
    }

    pub(in crate::syntax) fn resolve_unsigned_binop(
        &self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> BinaryOp {
        let lhs_u = self.resolve_expr_type(lhs).is_some_and(|t| t.is_unsigned());
        if op == BinaryOp::Shr {
            return if lhs_u { BinaryOp::UShr } else { BinaryOp::Shr };
        }
        let rhs_u = self.resolve_expr_type(rhs).is_some_and(|t| t.is_unsigned());
        if !(lhs_u || rhs_u) {
            return op;
        }
        match op {
            BinaryOp::Div => BinaryOp::UDiv,
            BinaryOp::Rem => BinaryOp::URem,
            BinaryOp::Lt => BinaryOp::ULt,
            BinaryOp::Le => BinaryOp::ULe,
            BinaryOp::Gt => BinaryOp::UGt,
            BinaryOp::Ge => BinaryOp::UGe,
            _ => op,
        }
    }

    pub(in crate::syntax) fn record_match_hint_from_arm_types(
        &mut self,
        match_expr: ExprId,
        arm_hints: &[(ExprId, Option<TypeId>)],
    ) {
        let mut fallback: Option<TypeId> = None;
        for &(body, ty_opt) in arm_hints {
            if let Some(ty) = ty_opt {
                if ty != TypeId::UNKNOWN && ty != TypeId::UNIT {
                    let is_dummy_zero = matches!(
                        self.table.pod.expr_node(body).map(|(v, _)| v),
                        Some(ExprView::IntLit(0))
                    );
                    if !is_dummy_zero || ty != TypeId::I32 {
                        self.match_type_hints.insert(match_expr, ty);
                        return;
                    }
                    if fallback.is_none() {
                        fallback = Some(ty);
                    }
                }
            }
        }
        if let Some(fb) = fallback {
            self.match_type_hints.insert(match_expr, fb);
        }
    }

    pub(in crate::syntax) fn infer_expr_struct_idx(&self, expr: ExprId) -> Option<usize> {
        let ty = self.resolve_expr_type(expr)?;
        if let Some(cidx) = ty.strip_ref().closure_idx() {
            return self
                .table
                .cold
                .closure_meta(cidx)
                .and_then(|m| m.env_struct_idx);
        }
        if let Some(midx) = ty.strip_ref().future_sm_idx() {
            return self
                .table
                .cold
                .async_machine_meta(midx)
                .and_then(|m| m.state_struct_idx);
        }
        match ty.strip_ref().classify() {
            TypeKind::Struct(sidx) => Some(sidx),
            _ => None,
        }
    }

    /// Infers the borrow kind produced by an expression (`&` or `&mut`), if any.
    pub(in crate::syntax) fn infer_expr_borrow_hint(&self, expr: ExprId) -> Option<BorrowKind> {
        self.infer_expr_borrow_hint_depth(expr, 0)
    }

    fn infer_expr_borrow_hint_depth(&self, expr: ExprId, depth: usize) -> Option<BorrowKind> {
        if expr == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(expr)?;
        match view {
            ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => Some(kind),
            ExprView::Var(sym) => self.ref_param_kinds.get(&sym).copied(),
            ExprView::FieldAccess { base, field } => {
                let bty = self.resolve_expr_type(base)?;
                if let Some(elem_ty) = self.resolve_tuple_field_ty(bty, field) {
                    return elem_ty.borrow_kind();
                }
                let TypeKind::Struct(sidx) = bty.classify() else {
                    return None;
                };
                let sdef = self.table.structs.get(sidx)?;
                let fi = sdef.fields.iter().position(|f| f.name == field)?;
                self.table.struct_field_borrow(sidx, fi).or_else(|| {
                    sdef.fields[fi].ty.borrow_kind()
                })
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    let args = self.table.pod.expr_list(list_start, arg_count);
                    return self.infer_expr_borrow_hint_depth(args[0], depth + 1);
                }
                if matches!(
                    cname,
                    "HashMap::get"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return Some(BorrowKind::Shared);
                }
                self.table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| self.table.fn_ret_borrows.get(idx).copied().flatten())
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let k1 = self.infer_expr_borrow_hint_depth(then_expr, depth + 1);
                let k2 = if has_else {
                    self.infer_expr_borrow_hint_depth(else_expr, depth + 1)
                } else {
                    None
                };
                match (k1, k2) {
                    (Some(BorrowKind::Shared), _) | (_, Some(BorrowKind::Shared)) => {
                        Some(BorrowKind::Shared)
                    }
                    (Some(k), _) | (_, Some(k)) => Some(k),
                    (None, None) => None,
                }
            }
            ExprView::Block { tail, .. } if tail != ExprId::NONE => {
                self.infer_expr_borrow_hint_depth(tail, depth + 1)
            }
            ExprView::DynCoerce {
                expr: inner,
                is_mut,
                ..
            } => {
                let is_raw = self
                    .resolve_expr_type(inner)
                    .is_some_and(|t| t.is_raw_ptr());
                if is_raw {
                    None
                } else if is_mut {
                    Some(BorrowKind::Mutable)
                } else {
                    Some(BorrowKind::Shared)
                }
            }
            ExprView::DynCall { dyn_call_idx, .. } => self
                .table
                .cold
                .pools()
                .dyn_calls
                .get(dyn_call_idx as usize)
                .and_then(|m| m.return_ty.borrow_kind()),
            _ => None,
        }
    }

    /// Returns true if `expr` evaluates to an owned `String` (or reference to `String`).
    pub(in crate::syntax) fn is_string_expr(&self, expr: ExprId) -> bool {
        self.resolve_expr_type(expr).map(|t| t.strip_ref()) == Some(TypeId::STRING)
    }

    pub(in crate::syntax) fn resolve_elem_expr_type_with_overrides(
        &self,
        expr: ExprId,
        overrides: &HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> Option<TypeId> {
        let base_ty = self.resolve_expr_type_inner(expr, overrides, depth)?;
        if base_ty == TypeId::UNKNOWN {
            return Some(base_ty);
        }
        let is_explicit_borrow_expr = matches!(
            self.table.pod.expr_node(expr).map(|(v, _)| v),
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. })
        );
        if base_ty.is_explicit_ref() && !is_explicit_borrow_expr {
            return Some(base_ty);
        }
        if let Some(bk) = self.infer_expr_borrow_hint(expr) {
            Some(TypeId::ref_of_elem(base_ty, bk))
        } else {
            Some(base_ty)
        }
    }

    pub(in crate::syntax) fn resolve_elem_expr_type_preserving_borrow(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_elem_expr_type_with_overrides(expr, &overrides, 0)
    }

    /// Returns true if `expr` is a borrowed place or reference variable used as a match scrutinee.
    pub(in crate::syntax) fn expr_is_borrowed_scrutinee(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => true,
            Some(ExprView::Var(s)) => self.ref_params.contains(&s),
            Some(ExprView::Call { callee, .. }) => {
                matches!(
                    self.table.symbols.resolve(callee),
                    "__elem_borrow" | "HashMap::get"
                )
            }
            _ => false,
        }
    }
}
