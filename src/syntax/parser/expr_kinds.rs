//! Expression kind predicates, index lowering, unsigned binary ops, and match
//! binding inference helpers for [PodParser].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, Span, TypeId, TypeKind};
use crate::syntax::state::PodParser;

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
        match ty.classify() {
            TypeKind::Struct(sidx) => Some(sidx),
            _ => None,
        }
    }
}
