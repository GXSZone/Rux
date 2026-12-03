//! Type, ownership, and signature inference helpers for Wave B2 types
//! (`Tuple`, `ClosureTy`, `FnPtr`, and `FnPtrCall`).

use super::*;
use crate::mir::b2_meta::{find_closure_meta, find_tuple_type_by_elems, fn_ptr_sig_for_ty};
use crate::mir::sret_scan::ret_ty_uses_agg_sret;

impl<'a> FnLowerer<'a> {
    pub(super) fn infer_tuple_lit_agg_info_with(
        &self,
        elem_tys: &[TypeId],
    ) -> Option<(TypeId, u16)> {
        let tty = find_tuple_type_by_elems(self.table, elem_tys)?;
        Some((tty, self.agg_type_slots(tty)))
    }

    pub(super) fn infer_closure_agg_info(&self, closure_idx: u32) -> Option<(TypeId, u16)> {
        let cty = TypeId::closure_ty(closure_idx);
        Some((cty, self.agg_type_slots(cty)))
    }

    /// Resolves `(param_types, return_ty)` for a callee expression in `ExprView::FnPtrCall`
    /// given pre-inferred candidate types for `fn_expr`.
    pub(in crate::mir) fn infer_fn_ptr_call_sig_from_cands(
        &self,
        fn_expr: ExprId,
        cand_tys: &[TypeId],
    ) -> Option<(Vec<TypeId>, TypeId)> {
        for &raw_ty in cand_tys {
            let bare = self.resolve_mir_ty(raw_ty).strip_ref();
            if let Some((ctable, sig)) = fn_ptr_sig_for_ty(self.table, self.all_modules, bare) {
                let params = sig
                    .param_types
                    .iter()
                    .map(|&t| resolve_mir_type(ctable, t))
                    .collect();
                let ret = resolve_mir_type(ctable, sig.return_ty);
                return Some((params, ret));
            }
            if let Some(cidx) = bare.closure_idx() {
                if let Some((ctable, meta)) =
                    find_closure_meta(self.table, self.all_modules, cidx)
                {
                    let params = meta
                        .param_types
                        .iter()
                        .map(|&t| resolve_mir_type(ctable, t))
                        .collect();
                    let ret = resolve_mir_type(ctable, meta.return_ty);
                    return Some((params, ret));
                }
            }
        }
        match self.table.pod.expr_node(fn_expr).map(|(v, _)| v)? {
            ExprView::Var(sym) => {
                let (ctable, _, f) = self.resolve_ast_callee(sym)?;
                let params = f
                    .params
                    .iter()
                    .map(|&(_, t)| resolve_mir_type(ctable, t))
                    .collect();
                let ret = fn_effective_return_ty(ctable, f);
                Some((params, ret))
            }
            ExprView::Closure { closure_idx, .. } => {
                let (ctable, meta) =
                    find_closure_meta(self.table, self.all_modules, closure_idx)?;
                let params = meta
                    .param_types
                    .iter()
                    .map(|&t| resolve_mir_type(ctable, t))
                    .collect();
                let ret = resolve_mir_type(ctable, meta.return_ty);
                Some((params, ret))
            }
            _ => None,
        }
    }

    pub(in crate::mir) fn fn_ptr_ret_uses_agg_sret(
        &self,
        params: &[TypeId],
        ret_ty: TypeId,
    ) -> Option<(TypeId, u16)> {
        let ret_ty = self.resolve_mir_ty(ret_ty);
        if matches!(ret_ty.strip_ref(), TypeId::STR | TypeId::BYTES)
            && ret_ty.borrow_kind() != Some(BorrowKind::Mutable)
        {
            let has_agg_param = params.iter().any(|&p| {
                let p = self.resolve_mir_ty(p);
                self.is_agg_ty(p) || is_str_like_ty(p)
            });
            return has_agg_param.then_some((ret_ty, 4));
        }
        ret_ty_uses_agg_sret(self.table, params.len(), ret_ty)
    }

    pub(in crate::mir) fn infer_fn_ptr_call_agg_info_from_cands(
        &self,
        fn_expr: ExprId,
        cand_tys: &[TypeId],
    ) -> Option<(TypeId, u16)> {
        let (params, ret_ty) = self.infer_fn_ptr_call_sig_from_cands(fn_expr, cand_tys)?;
        self.fn_ptr_ret_uses_agg_sret(&params, ret_ty)
    }

    pub(super) fn infer_fn_ptr_call_scalar_ty_from_cands(
        &self,
        fn_expr: ExprId,
        cand_tys: &[TypeId],
    ) -> Option<TypeId> {
        let (_, ret_ty) = self.infer_fn_ptr_call_sig_from_cands(fn_expr, cand_tys)?;
        Some(ret_ty)
    }
}
