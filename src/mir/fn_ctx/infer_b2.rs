//! Type, ownership, and signature inference helpers for Wave B2 types
//! (`Tuple`, `ClosureTy`, `FnPtr`, and `FnPtrCall`).

use super::*;
use crate::mir::b2_meta::{
    find_async_machine_meta, find_closure_meta, find_dyn_call_meta, find_tuple_type_by_elems,
    find_vtable_meta, fn_ptr_sig_for_ty, resolve_async_state_struct,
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

    pub(in crate::mir) fn infer_async_block_agg_info(
        &self,
        machine_idx: u32,
    ) -> Option<(TypeId, u16)> {
        let sm_ty = TypeId::future_sm(machine_idx);
        Some((sm_ty, self.agg_type_slots(sm_ty)))
    }

    pub(in crate::mir) fn resolve_poll_enum_discr(
        &self,
        ctable: &AstTable,
        poll_ty: TypeId,
    ) -> (i32, i32, Option<TypeId>) {
        let poll_ty = resolve_mir_type(ctable, poll_ty);
        if let TypeKind::Enum(eidx) = poll_ty.classify() {
            if let Some(edef) = ctable.enums.get(eidx) {
                let ready = edef
                    .variants
                    .iter()
                    .find(|v| ctable.symbols.resolve(v.name) == "Ready");
                let pending = edef
                    .variants
                    .iter()
                    .find(|v| ctable.symbols.resolve(v.name) == "Pending");
                let ready_disc = ready.map(|v| v.discriminant).unwrap_or(0);
                let pending_disc = pending.map(|v| v.discriminant).unwrap_or(1);
                let out_ty = ready
                    .and_then(|v| v.payload_types.first().copied())
                    .map(|t| resolve_mir_type(ctable, t));
                return (ready_disc, pending_disc, out_ty);
            }
        }
        (0, 1, None)
    }

    pub(in crate::mir) fn resolve_future_poll_callee<'b>(
        &'b self,
        fut_ty: TypeId,
    ) -> Option<(&'b AstTable, Option<&'b str>, &'b FunctionDef)> {
        let fut_ty = self.resolve_mir_ty(fut_ty).strip_ref();
        if let Some(midx) = fut_ty.future_sm_idx() {
            let (ctable, meta) = find_async_machine_meta(self.table, self.all_modules, midx)?;
            let pname = ctable.symbols.resolve(meta.poll_fn_name);
            if std::ptr::eq(ctable, self.table) {
                if let Some(found) = self.resolve_ast_callee(meta.poll_fn_name) {
                    return Some(found);
                }
            }
            if let Some(pidx) = meta.poll_fn_idx {
                if let Some(f) = ctable.functions.get(pidx as usize) {
                    let pfx = self.all_modules.iter().find_map(|(m, mt)| {
                        std::ptr::eq(mt, ctable).then_some(m.as_str())
                    });
                    return Some((ctable, pfx, f));
                }
            }
            if let Some(f) = ctable
                .functions
                .iter()
                .find(|f| ctable.symbols.resolve(f.name) == pname)
            {
                let pfx = self.all_modules.iter().find_map(|(m, mt)| {
                    std::ptr::eq(mt, ctable).then_some(m.as_str())
                });
                return Some((ctable, pfx, f));
            }
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == pname)
            {
                return Some((self.table, self.module_prefix, f));
            }
            return None;
        }
        let type_name = match fut_ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| self.table.symbols.resolve(s.name).to_string())?,
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| self.table.symbols.resolve(e.name).to_string())?,
            _ => return None,
        };
        let cands = [
            format!("{}::poll", type_name),
            format!("<{} as Future>::poll", type_name),
            format!("<{} as core::future::Future>::poll", type_name),
        ];
        for cand in &cands {
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == cand)
            {
                return Some((self.table, self.module_prefix, f));
            }
            for (mname, mtable) in self.all_modules {
                if let Some(f) = mtable
                    .functions
                    .iter()
                    .find(|f| mtable.symbols.resolve(f.name) == cand)
                {
                    let pfx = if mname == "__entry__" {
                        None
                    } else {
                        Some(mname.as_str())
                    };
                    return Some((mtable, pfx, f));
                }
            }
        }
        None
    }

    pub(in crate::mir) fn infer_await_output_ty_for_future(&self, fut_ty: TypeId) -> Option<TypeId> {
        if fut_ty == TypeId::UNKNOWN {
            return None;
        }
        let fut_ty = self.resolve_mir_ty(fut_ty).strip_ref();
        if let Some(midx) = fut_ty.future_sm_idx() {
            if let Some((ctable, meta)) =
                find_async_machine_meta(self.table, self.all_modules, midx)
            {
                return Some(resolve_mir_type(ctable, meta.output_ty));
            }
        }
        if fut_ty.is_dyn_fat_ptr() {
            if let Some(didx) = fut_ty.strip_ref().dyn_trait_idx() {
                if let Some(spec) = self.table.cold.pools().dyn_traits.get(didx as usize) {
                    if let Some(ab) = spec
                        .assoc_bindings
                        .iter()
                        .find(|b| self.table.symbols.resolve(b.name) == "Output")
                    {
                        return Some(self.resolve_mir_ty(ab.ty));
                    }
                }
            }
            for vt in self.table.cold.pools().vtable_specs {
                if vt.dyn_ty == fut_ty || vt.dyn_ty.strip_ref() == fut_ty.strip_ref() {
                    if let Some(&m0) = vt.method_fn_names.first() {
                        if let Some((ctable, _, poll_fn)) = self.resolve_ast_callee(m0) {
                            let ret_ty = fn_effective_return_ty(ctable, poll_fn);
                            let (_, _, out_opt) = self.resolve_poll_enum_discr(ctable, ret_ty);
                            return Some(out_opt.unwrap_or(TypeId::UNIT));
                        }
                    }
                }
            }
        }
        if let Some((ctable, _, poll_fn)) = self.resolve_future_poll_callee(fut_ty) {
            let ret_ty = fn_effective_return_ty(ctable, poll_fn);
            let (_, _, out_opt) = self.resolve_poll_enum_discr(ctable, ret_ty);
            return Some(out_opt.unwrap_or(TypeId::UNIT));
        }
        None
    }

    pub(in crate::mir) fn infer_await_agg_info_for_future(
        &self,
        fut_ty: TypeId,
    ) -> Option<(TypeId, u16)> {
        let out_ty = self.resolve_mir_ty(self.infer_await_output_ty_for_future(fut_ty)?);
        if self.is_agg_ty(out_ty) {
            Some((out_ty, self.agg_type_slots(out_ty)))
        } else {
            None
        }
    }

    pub(in crate::mir) fn is_pin_passthrough_callee(cname: &str) -> bool {
        crate::mir::b2_meta::is_pin_passthrough_callee_name(cname)
    }

    pub(in crate::mir) fn async_state_struct_for_ty<'b>(
        &'b self,
        machine_idx: u32,
    ) -> Option<(&'b AstTable, usize, &'b StructDef)> {
        resolve_async_state_struct(self.table, self.all_modules, machine_idx)
    }

    pub(in crate::mir) fn is_pin_pointer_field_access(
        &self,
        base_ty: TypeId,
        field: SymbolId,
    ) -> bool {
        crate::mir::b2_meta::is_pin_pointer_field_for_ty(
            self.table,
            self.resolve_mir_ty(base_ty),
            field,
        )
    }

    pub(in crate::mir) fn infer_callee_or_pin_agg(
        &self,
        callee: SymbolId,
        cname: &str,
        list_start: u32,
        arg_count: u16,
        pin_infer: &mut dyn FnMut(ExprId) -> Option<(TypeId, u16)>,
    ) -> Option<(TypeId, u16)> {
        if Self::is_pin_passthrough_callee(cname) {
            return self
                .table
                .pod
                .expr_list(list_start, arg_count)
                .first()
                .and_then(|&a| pin_infer(a));
        }
        if let Some((ctable, _, func)) = self.resolve_ast_callee(callee) {
            let eff_ret = fn_effective_return_ty(ctable, func);
            return self.map_callee_agg_type(ctable, eff_ret).or_else(|| {
                if fn_uses_str_sret(ctable, self.all_modules, func) {
                    Some((TypeId::STR, 4))
                } else {
                    None
                }
            });
        }
        let (dtable, decl) = crate::mir::b2_meta::find_extern_fn_decl(
            self.table,
            self.all_modules,
            &self.import_aliases,
            callee,
            cname,
        )?;
        let eff_ret = resolve_mir_type(dtable, decl.return_ty);
        if self.is_agg_ty(eff_ret) {
            Some((eff_ret, crate::mir::agg_help::agg_type_slots(dtable, eff_ret)))
        } else {
            None
        }
    }

    pub(in crate::mir) fn infer_callee_or_pin_scalar(
        &self,
        callee: SymbolId,
        cname: &str,
        list_start: u32,
        pin_infer: &mut dyn FnMut(ExprId) -> Option<TypeId>,
    ) -> Option<TypeId> {
        if Self::is_pin_passthrough_callee(cname) {
            return self
                .table
                .pod
                .expr_list(list_start, 1)
                .first()
                .and_then(|&a| pin_infer(a));
        }
        if let Some((ctable, _, f)) = self.resolve_ast_callee(callee) {
            return Some(fn_effective_return_ty(ctable, f));
        }
        let (dtable, decl) = crate::mir::b2_meta::find_extern_fn_decl(
            self.table,
            self.all_modules,
            &self.import_aliases,
            callee,
            cname,
        )?;
        Some(resolve_mir_type(dtable, decl.return_ty))
    }

    pub(in crate::mir) fn infer_extern_static_ty(&self, sym: SymbolId) -> Option<TypeId> {
        let sname = self.table.symbols.resolve(sym);
        let (dtable, decl) =
            crate::mir::b2_meta::find_extern_static_decl(self.table, self.all_modules, sym, sname)?;
        Some(resolve_mir_type(dtable, decl.ty))
    }

    pub(in crate::mir) fn emit_jump_if_eq_imm(&mut self, reg: u16, imm: i32, target_label: u16) {
        let imm_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: imm_r, imm });
        let eq_r = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: crate::core::BinaryOp::Eq,
            dst: eq_r,
            lhs: reg,
            rhs: imm_r,
        });
        let skip_lbl = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: eq_r,
            target_label: skip_lbl,
        });
        self.insts.push(MirInst::Jump(target_label));
        self.insts.push(MirInst::Label(skip_lbl));
    }

    /// Infers `*const T` / `*mut T` aggregate info for slice, `String`, `Vec`, and array `as_ptr` calls.
    pub(super) fn infer_slice_vec_as_ptr_agg_info(
        &self,
        cname: &str,
        recv_ty: Option<TypeId>,
    ) -> Option<(TypeId, u16)> {
        let is_mut = matches!(
            cname,
            "Vec::as_mut_ptr"
                | "vec::Vec::as_mut_ptr"
                | "Array::as_mut_ptr"
                | "str::as_mut_ptr"
        );
        let is_const = matches!(
            cname,
            "Vec::as_ptr"
                | "vec::Vec::as_ptr"
                | "Array::as_ptr"
                | "String::as_ptr"
                | "string::String::as_ptr"
                | "str::as_ptr"
        );
        if !is_mut && !is_const {
            return None;
        }
        if matches!(
            cname,
            "String::as_ptr" | "string::String::as_ptr" | "str::as_ptr" | "str::as_mut_ptr"
        ) {
            return Some((TypeId::raw_ptr_of(TypeId::U8, is_mut), 2));
        }
        let elem = recv_ty
            .map(|t| match t.strip_ref().classify() {
                TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                TypeKind::ArrayI32(_) => TypeId::I32,
                _ => TypeId::U8,
            })
            .unwrap_or(TypeId::U8);
        Some((TypeId::raw_ptr_of(elem, is_mut), 2))
    }
}

#[derive(Debug, Clone)]
pub(in crate::mir) struct AsyncLowerState {
    pub(in crate::mir) machine_idx: u32,
    pub(in crate::mir) self_ptr_slot: u16,
    pub(in crate::mir) cx_ptr_slot: Option<u16>,
    pub(in crate::mir) state_struct_idx: usize,
    pub(in crate::mir) out_ty: TypeId,
    pub(in crate::mir) ready_disc: i32,
    pub(in crate::mir) pending_disc: i32,
    pub(in crate::mir) resume_labels: Vec<u16>,
}
