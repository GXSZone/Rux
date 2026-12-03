//! Type, ownership, and signature inference helpers for Wave B2 types
//! (`Tuple`, `ClosureTy`, `FnPtr`, and `FnPtrCall`).

use super::*;
use crate::mir::b2_meta::{
    find_closure_meta, find_dyn_call_meta, find_tuple_type_by_elems, find_vtable_meta,
    fn_ptr_sig_for_ty,
};
use crate::mir::sret_scan::ret_ty_uses_agg_sret;

impl<'a> FnLowerer<'a> {
    pub(super) fn find_block_let_init(
        &self,
        stmt_start: u32,
        stmt_len: u16,
        sym: SymbolId,
    ) -> Option<(TypeId, ExprId)> {
        let start = stmt_start as usize;
        let end = start.saturating_add(stmt_len as usize);
        for idx in (start..end).rev() {
            if let Some((StmtView::Let { name, ty, init, .. }, _)) =
                self.table.pod.stmt_node(StmtId(idx as u32))
            {
                if name == sym {
                    return Some((ty, init));
                }
            }
        }
        None
    }

    pub(super) fn unwrap_block_tail_var(&self, expr_id: ExprId) -> Option<SymbolId> {
        let cur = expr_id;
        for _ in 0..8 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v)? {
                ExprView::Var(sym) => return Some(sym),
                ExprView::Block { stmt_start, stmt_len, tail } if tail != ExprId::NONE => {
                    if let Some(sym) = self.unwrap_block_tail_var(tail) {
                        if self.find_block_let_init(stmt_start, stmt_len, sym).is_none() {
                            return Some(sym);
                        }
                    }
                    return None;
                }
                ExprView::UnsafeBlock(inner) => return self.unwrap_block_tail_var(inner),
                _ => return None,
            }
        }
        None
    }

    pub(super) fn find_builtin_enum_idx(&self, primary: &str, mono_prefix: &str) -> u32 {
        self.table
            .enums
            .iter()
            .position(|e| self.table.symbols.resolve(e.name) == primary)
            .or_else(|| {
                self.table
                    .enums
                    .iter()
                    .position(|e| self.table.symbols.resolve(e.name).starts_with(mono_prefix))
            })
            .unwrap_or(0) as u32
    }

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

    pub(super) fn infer_dyn_coerce_agg_info(
        &self,
        expr: ExprId,
        vtable_spec_idx: u32,
        is_mut: bool,
        is_raw_agg: bool,
    ) -> Option<(TypeId, u16)> {
        let dyn_ty = find_vtable_meta(self.table, self.all_modules, vtable_spec_idx)
            .map(|(ctable, meta)| resolve_mir_type(ctable, meta.dyn_ty))
            .unwrap_or_else(|| TypeId::dyn_trait(vtable_spec_idx));
        if dyn_ty.is_dyn_fat_ptr() {
            return Some((dyn_ty, 4));
        }
        let is_raw_src = is_raw_agg
            || matches!(
                self.table.pod.expr_node(expr).map(|(v, _)| v),
                Some(ExprView::RawAddrOf { .. })
            );
        let fat_ty = if is_raw_src {
            TypeId::raw_ptr_of(dyn_ty, is_mut)
        } else {
            TypeId::ref_of_elem(
                dyn_ty,
                if is_mut {
                    BorrowKind::Mutable
                } else {
                    BorrowKind::Shared
                },
            )
        };
        Some((fat_ty, 4))
    }

    pub(super) fn infer_dyn_call_sig(&self, dyn_call_idx: u32) -> Option<(Vec<TypeId>, TypeId)> {
        let (ctable, meta) = find_dyn_call_meta(self.table, self.all_modules, dyn_call_idx)?;
        let params = meta
            .param_types
            .iter()
            .map(|&t| resolve_mir_type(ctable, t))
            .collect();
        let ret = resolve_mir_type(ctable, meta.return_ty);
        Some((params, ret))
    }

    pub(in crate::mir) fn infer_dyn_call_agg_info(&self, dyn_call_idx: u32) -> Option<(TypeId, u16)> {
        let (params, ret_ty) = self.infer_dyn_call_sig(dyn_call_idx)?;
        if matches!(ret_ty.strip_ref(), TypeId::STR | TypeId::BYTES)
            && ret_ty.borrow_kind() != Some(BorrowKind::Mutable)
        {
            return Some((ret_ty, 4));
        }
        ret_ty_uses_agg_sret(self.table, 1 + params.len(), ret_ty)
    }

    pub(super) fn infer_dyn_call_scalar_ty(&self, dyn_call_idx: u32) -> Option<TypeId> {
        let (_, ret_ty) = self.infer_dyn_call_sig(dyn_call_idx)?;
        Some(ret_ty)
    }
}
