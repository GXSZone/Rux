//! Per-function lowering state (`FnLowerer`) and AST resolution / MIR support helpers.
//!
//! Boundary invariant: acyclic DAG layer below `lower` and above `{agg_help, vec_str, hashmap, ir}`.

use crate::core::pod_ast::{AstTable, EnumDef, ExprView, FunctionDef, StmtView, StructDef};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    agg_type_slots as help_agg_type_slots, elem_stride as help_elem_stride,
    fn_effective_return_ty, fn_uses_str_sret, is_option_enum_name, is_result_enum_name,
    is_str_like_ty, map_callee_agg_type, resolve_ast_callee,
    resolve_enum_discriminant as help_resolve_enum_disc, resolve_nested_agg_slot,
    resolve_struct_field_layout, resolve_struct_field_slot,
    resolve_vec_slot_and_elem as help_resolve_vec_slot,
};
use super::drop_lower::{DropResource, DropScopeTracker};
use super::hashmap::{resolve_map_layout as help_resolve_map_layout, HashMapBuilder, MapLayout};
use super::ir::MirInst;
use super::vec_str::MirEmitView;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub(super) enum PtrOrigin {
    VReg(u16),
    AggSlot(u16),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct InlineRetTarget {
    pub(super) ret_reg: u16,
    pub(super) exit_label: u16,
    pub(super) dest_agg: Option<(u16, TypeId)>,
}

pub(super) enum InlineBoundParam {
    Agg(u16, TypeId, bool, Option<(TypeId, u16)>, Vec<(u16, TypeId)>),
    Scalar(u16, Option<PtrOrigin>),
    MutPtr(u16, TypeId),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ElemBorrowHop {
    pub(super) vec_base_slot: u16,
    pub(super) index_reg: u16,
    pub(super) elem_stride: u16,
    pub(super) elem_shadow_slot: u16,
    pub(super) field_offset: u16,
    pub(super) is_stack_array: bool,
}

#[derive(Debug, Clone)]
pub(super) struct ElemBorrowOrigin {
    pub(super) hops: Vec<ElemBorrowHop>,
    pub(super) target_slot: u16,
    pub(super) target_ty: TypeId,
    pub(super) is_mutable: bool,
    pub(super) host_writeback: Option<(SymbolId, u16)>,
}

/// Cohesive per-function MIR builder (eliminating split procedural lowering state).
pub(super) struct FnLowerer<'a> {
    pub(super) table: &'a AstTable,
    pub(super) all_modules: &'a [(String, AstTable)],
    pub(super) module_prefix: Option<&'a str>,
    pub(super) is_main_fn: bool,
    pub(super) import_aliases: HashMap<String, String>,
    pub(super) var_regs: HashMap<SymbolId, u16>,
    pub(super) var_tys: HashMap<SymbolId, TypeId>,
    pub(super) agg_vars: HashMap<SymbolId, (u16, TypeId)>,
    pub(super) agg_var_slots: HashMap<SymbolId, u16>,
    pub(super) enum_payload_tys: HashMap<SymbolId, TypeId>,
    pub(super) ref_agg_vars: HashSet<SymbolId>,
    pub(super) mut_ptr_vars: HashMap<SymbolId, (u16, TypeId)>,
    pub(super) addr_taken_scalars: HashSet<SymbolId>,
    pub(super) scalar_addr_slots: HashMap<SymbolId, u16>,
    pub(super) escaping_mut_params: HashSet<SymbolId>,
    pub(super) reassigned_vars: HashSet<SymbolId>,
    pub(super) borrowed_struct_fields: HashSet<(SymbolId, u16, TypeId)>,
    pub(super) elem_borrow_depth: u16,
    pub(super) elem_borrow_origins: HashMap<SymbolId, ElemBorrowOrigin>,
    pub(super) slice_vars: HashSet<SymbolId>,
    pub(super) pure_lit_slice_vars: HashSet<SymbolId>,
    pub(super) static_only_slice_vars: HashSet<SymbolId>,
    pub(super) dyn_slice_vars: HashSet<SymbolId>,
    pub(super) promoted_dyn_str_vars: HashSet<SymbolId>,
    pub(super) allow_byte_slice_handle: bool,
    pub(super) own_agg_dest: bool,
    pub(super) sret_target: Option<(u16, TypeId, u16)>,
    pub(super) ptr_origins: HashMap<SymbolId, PtrOrigin>,
    pub(super) mut_ref_param_writebacks: Vec<(u16, u16, u16)>,
    pub(super) shadowed_regs: Vec<u16>,
    pub(super) strings: Vec<String>,
    pub(super) callees: Vec<String>,
    pub(super) loop_stack: Vec<(u16, u16, usize)>,
    pub(super) drop_tracker: DropScopeTracker,
    pub(super) var_scope_depths: HashMap<SymbolId, usize>,
    pub(super) var_drop_flags: HashMap<(SymbolId, u16, u16), u16>,
    pub(super) active_drop_slots: HashSet<(u16, usize)>,
    pub(super) stmt_temp_drop_frames: Vec<Vec<(u16, DropResource)>>,
    pub(super) inline_ret_stack: Vec<InlineRetTarget>,
    pub(super) next_reg: u16,
    pub(super) reg_floor: u16,
    pub(super) next_agg: u16,
    pub(super) peak_agg: usize,
    pub(super) next_lbl: u16,
    pub(super) insts: Vec<MirInst>,
    pub(super) eval_expr_cb: fn(&mut FnLowerer<'a>, ExprId) -> u16,
    pub(super) eval_agg_cb: fn(&mut FnLowerer<'a>, ExprId, u16, TypeId) -> u16,
    pub(super) eval_stmts_cb: fn(&mut FnLowerer<'a>, usize, usize, bool) -> u16,
    pub(super) emit_drop_cb: fn(&mut FnLowerer<'a>, DropResource, usize),
    pub(super) inline_drop_cb: fn(
        &mut FnLowerer<'a>,
        &'a AstTable,
        Option<&'a str>,
        &'a FunctionDef,
        Vec<InlineBoundParam>,
        Option<(u16, TypeId)>,
    ) -> u16,
}

impl<'a> FnLowerer<'a> {
    #[inline(always)]
    pub(super) fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline(always)]
    pub(super) fn alloc_agg(&mut self, slots: u16) -> u16 {
        let b = self.next_agg;
        self.next_agg = self.next_agg.saturating_add(slots.max(1));
        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        b
    }

    pub(super) fn recycle_dead_temp_regs(&mut self, keep_last: u16) {
        if self.next_reg < 140 {
            return;
        }
        let mut floor = self.reg_floor.max(keep_last.saturating_add(1));
        for &r in self.var_regs.values() {
            floor = floor.max(r.saturating_add(1));
        }
        for &r in &self.shadowed_regs {
            floor = floor.max(r.saturating_add(1));
        }
        for po in self.ptr_origins.values() {
            if let PtrOrigin::VReg(r) = *po {
                floor = floor.max(r.saturating_add(1));
            }
        }
        for it in &self.inline_ret_stack {
            floor = floor.max(it.ret_reg.saturating_add(1));
        }
        for orig in self.elem_borrow_origins.values() {
            for hop in &orig.hops {
                floor = floor.max(hop.index_reg.saturating_add(1));
            }
        }
        if floor < self.next_reg {
            self.next_reg = floor;
        }
    }

    #[inline(always)]
    pub(super) fn get_or_alloc_var(&mut self, sym: SymbolId) -> u16 {
        if let Some(&r) = self.var_regs.get(&sym) {
            r
        } else {
            let r = self.alloc_reg();
            self.var_regs.insert(sym, r);
            r
        }
    }

    #[inline(always)]
    pub(super) fn alloc_label(&mut self) -> u16 {
        let l = self.next_lbl;
        self.next_lbl += 1;
        l
    }

    pub(super) fn intern_str(&mut self, s: &str) -> u16 {
        if let Some(i) = self.strings.iter().position(|x| x == s) {
            return i as u16;
        }
        let id = self.strings.len() as u16;
        self.strings.push(s.to_string());
        id
    }

    pub(super) fn intern_callee(&mut self, raw_callee: &str) -> u16 {
        let resolved = if raw_callee.contains("::") {
            raw_callee.to_string()
        } else if let Some(aliased) = self.import_aliases.get(raw_callee) {
            aliased.clone()
        } else if let Some(pfx) = self.module_prefix {
            if !pfx.is_empty()
                && self
                    .table
                    .functions
                    .iter()
                    .any(|f| self.table.symbols.resolve(f.name) == raw_callee)
            {
                format!("{}::{}", pfx, raw_callee)
            } else {
                raw_callee.to_string()
            }
        } else {
            raw_callee.to_string()
        };

        if let Some(i) = self.callees.iter().position(|x| x == &resolved) {
            return i as u16;
        }
        let id = self.callees.len() as u16;
        self.callees.push(resolved);
        id
    }

    pub(super) fn find_struct_by_name(&self, name: SymbolId) -> Option<(usize, &'a StructDef)> {
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    pub(super) fn find_enum_by_name(&self, name: SymbolId) -> Option<(usize, &'a EnumDef)> {
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    pub(super) fn resolve_field_slot(&self, sty: TypeId, field: SymbolId) -> u16 {
        resolve_struct_field_slot(self.table, self.all_modules, sty, field)
    }

    pub(super) fn resolve_ast_callee(
        &self,
        callee_sym: SymbolId,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        resolve_ast_callee(
            self.table,
            self.module_prefix,
            self.all_modules,
            &self.import_aliases,
            callee_sym,
        )
    }

    pub(super) fn map_callee_agg_type(&self, ctable: &AstTable, cty: TypeId) -> Option<(TypeId, u16)> {
        map_callee_agg_type(self.table, ctable, cty)
    }

    pub(super) fn resolve_vec_slot_and_elem(&self, expr_id: ExprId) -> (u16, TypeId) {
        help_resolve_vec_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
    }

    pub(super) fn resolve_vec_slot(&self, expr_id: ExprId) -> u16 {
        self.resolve_vec_slot_and_elem(expr_id).0
    }

    pub(super) fn vec_elem_stride(&self, elem_ty: TypeId) -> u16 {
        help_elem_stride(self.table, elem_ty)
    }

    pub(super) fn vec_elem_stride_for_expr(&self, expr_id: ExprId) -> u16 {
        let (_, elem_ty) = self.resolve_vec_slot_and_elem(expr_id);
        self.vec_elem_stride(elem_ty)
    }

    pub(super) fn resolve_map_layout(&self, expr_id: ExprId) -> Option<MapLayout> {
        help_resolve_map_layout(self.table, self.all_modules, &self.agg_vars, expr_id)
    }

    #[inline]
    pub(super) fn map_builder(&mut self) -> HashMapBuilder<'_> {
        HashMapBuilder {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
            next_agg: &mut self.next_agg,
            peak_agg: &mut self.peak_agg,
        }
    }

    pub(super) fn agg_type_slots(&self, ty: TypeId) -> u16 {
        help_agg_type_slots(self.table, ty)
    }

    pub(super) fn resolve_enum_discriminant(&self, enum_name: SymbolId, variant: SymbolId) -> i32 {
        help_resolve_enum_disc(self.table, enum_name, variant)
    }

    pub(super) fn resolve_drop_fn_for_struct(
        &self,
        struct_idx: usize,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        let sdef = self.table.structs.get(struct_idx)?;
        let sname = self.table.symbols.resolve(sdef.name);
        let drop_name = format!("{}::drop", sname);
        if let Some(f) = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == drop_name)
        {
            return Some((self.table, self.module_prefix, f));
        }
        for (mname, mtable) in self.all_modules {
            if let Some(f) = mtable
                .functions
                .iter()
                .find(|f| mtable.symbols.resolve(f.name) == drop_name)
            {
                let pfx = if mname == "__entry__" {
                    None
                } else {
                    Some(mname.as_str())
                };
                return Some((mtable, pfx, f));
            }
        }
        None
    }

    pub(super) fn struct_has_direct_drop(&self, sidx: usize) -> bool {
        let Some(sdef) = self.table.structs.get(sidx) else {
            return false;
        };
        self.table.struct_has_drop(sidx)
            || self.table.trait_impls.iter().any(|imp| {
                imp.struct_name == sdef.name && self.table.symbols.resolve(imp.trait_name) == "Drop"
            })
    }

    pub(super) fn is_agg_ty(&self, ty: TypeId) -> bool {
        if ty == TypeId::MUT_REF_I32 {
            return false;
        }
        if ty.borrow_kind() == Some(BorrowKind::Mutable) || is_str_like_ty(ty) {
            return true;
        }
        match ty.classify() {
            TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) => true,
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| e.max_payload_slots > 0)
                .unwrap_or(false),
            TypeKind::ArrayI32(n) => n > 1,
            TypeKind::Array(elem, n) => {
                n > 1 || elem.borrow_kind() == Some(BorrowKind::Mutable) || self.is_agg_ty(elem)
            }
            _ => false,
        }
    }

    pub(super) fn is_dyn_subslice_expr(&self, expr_id: ExprId) -> bool {
        let Some((ExprView::SubSlice { base, .. }, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        if !self.allow_byte_slice_handle {
            return true;
        }
        if let Some((_, bty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
        {
            if is_str_like_ty(bty) {
                return true;
            }
        }
        matches!(self.infer_expr_agg_info(base), Some((bty, _)) if is_str_like_ty(bty))
    }

    pub(super) fn lower_owned_agg_into_slots(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let prev = self.own_agg_dest;
        self.own_agg_dest = true;
        let r = (self.eval_agg_cb)(self, expr_id, dest_base, dest_ty);
        self.own_agg_dest = prev;
        r
    }

    pub(super) fn lower_temp_agg_with_ownership(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
        owned: bool,
    ) -> u16 {
        let prev = self.own_agg_dest;
        self.own_agg_dest = owned;
        let r = (self.eval_agg_cb)(self, expr_id, dest_base, dest_ty);
        self.own_agg_dest = prev;
        r
    }

    pub(super) fn is_promoted_dyn_str_let(
        &self,
        name: SymbolId,
        ty: TypeId,
        init: ExprId,
    ) -> bool {
        if !self.promoted_dyn_str_vars.contains(&name) {
            return false;
        }
        matches!(ty, TypeId::STR | TypeId::BYTES)
            || (ty == TypeId::UNKNOWN
                && (self.is_slice_handle_expr(init)
                    || self.is_dyn_slice_source_expr(init)
                    || (matches!(self.infer_expr_agg_info(init), Some((t, _)) if is_str_like_ty(t))
                        && self.infer_expr_is_borrowed_agg(init))))
    }

    pub(super) fn is_dyn_slice_source_expr(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Var(s) if self.dyn_slice_vars.contains(&s) => true,
            ExprView::SubSlice { .. } => self.is_dyn_subslice_expr(expr_id),
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.dyn_slice_vars.contains(&sym)
            }
            ExprView::Deref(inner) => self.is_dyn_slice_source_expr(inner),
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.is_dyn_slice_source_expr(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.is_dyn_slice_source_expr(else_expr))
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| self.is_dyn_slice_source_expr(arm.body))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        return self.is_dyn_slice_source_expr(linit);
                    }
                }
                self.is_dyn_slice_source_expr(tail)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                        })
                        .unwrap_or(false);
                }
                if matches!(cname, "String::as_str" | "String::as_bytes") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                                || self.is_dyn_slice_source_expr(a)
                        })
                        .unwrap_or(false);
                }
                if let Some((ctable, _, f)) = self.resolve_ast_callee(callee) {
                    if fn_uses_str_sret(ctable, self.all_modules, f) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn find_block_let_init(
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

    fn unwrap_block_tail_var(&self, expr_id: ExprId) -> Option<SymbolId> {
        let cur = expr_id;
        for _ in 0..8 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v)? {
                ExprView::Var(sym) => return Some(sym),
                ExprView::Block {
                    stmt_start,
                    stmt_len,
                    tail,
                } if tail != ExprId::NONE => {
                    if let Some(sym) = self.unwrap_block_tail_var(tail) {
                        if self.find_block_let_init(stmt_start, stmt_len, sym).is_none() {
                            return Some(sym);
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn infer_expr_is_borrowed_agg(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Var(sym) => self.ref_agg_vars.contains(&sym),
            ExprView::Borrow { .. } | ExprView::BorrowField { .. } => true,
            ExprView::Deref(inner) => self.infer_expr_is_borrowed_agg(inner),
            ExprView::FieldAccess { base, .. } => {
                if let Some((rsym, roff)) = super::agg_help::resolve_agg_root_and_rel_offset(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    expr_id,
                ) {
                    if let Some((_, rty)) =
                        resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
                    {
                        if self.borrowed_struct_fields.contains(&(rsym, roff, rty)) {
                            return true;
                        }
                    }
                }
                if super::agg_help::resolve_field_path_struct_borrow(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    expr_id,
                ) {
                    return true;
                }
                self.infer_expr_is_borrowed_agg(base)
            }
            ExprView::SliceIndex { base, .. } => {
                self.infer_expr_agg_info(base).is_some_and(|(t, _)| match t.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e.is_explicit_ref(),
                    _ => false,
                }) || self.infer_expr_is_borrowed_agg(base)
            }
            ExprView::ArrayIndex { base, .. } => {
                self.ref_agg_vars.contains(&base)
                    || self.agg_vars.get(&base).is_some_and(|&(_, t)| match t.classify() {
                        TypeKind::Vec(e) | TypeKind::Array(e, _) => e.is_explicit_ref(),
                        _ => false,
                    })
            }
            ExprView::Call { callee, .. } => matches!(
                self.table.symbols.resolve(callee),
                "HashMap::get"
                    | "HashMap::index"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
                    | "__elem_borrow"
                    | "String::as_str"
                    | "String::as_bytes"
            ),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_borrowed = self.infer_expr_is_borrowed_agg(scrutinee);
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| {
                    if self.infer_expr_is_borrowed_agg(arm.body) {
                        return true;
                    }
                    if scrut_borrowed {
                        if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                            let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                            return arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs);
                        }
                    }
                    false
                })
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.infer_expr_is_borrowed_agg(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.infer_expr_is_borrowed_agg(else_expr))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return self.infer_expr_is_borrowed_agg(linit);
                    }
                }
                self.infer_expr_is_borrowed_agg(tail)
            }
            _ => false,
        }
    }

    pub(super) fn expr_owns_temp_agg(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::StructInit { .. }
            | ExprView::EnumInit { .. }
            | ExprView::ArrayLit { .. }
            | ExprView::Try(_) => true,
            ExprView::Var(s) if self.dyn_slice_vars.contains(&s) => true,
            ExprView::SubSlice { .. } => self.is_dyn_subslice_expr(expr_id),
            ExprView::Call { callee, .. } => !matches!(
                self.table.symbols.resolve(callee),
                "HashMap::index"
                    | "HashMap::get"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
                    | "__elem_borrow"
                    | "String::as_str"
                    | "String::as_bytes"
            ),
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => {
                self.expr_owns_temp_agg(base)
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.expr_owns_temp_agg(then_expr)
                    || (has_else && else_expr != ExprId::NONE && self.expr_owns_temp_agg(else_expr))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return !self.infer_expr_is_borrowed_agg(linit)
                            && !super::agg_help::expr_has_borrow_root(self.table, linit);
                    }
                }
                self.expr_owns_temp_agg(tail)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_owns = self.expr_owns_temp_agg(scrutinee)
                    || matches!(
                        self.table.pod.expr_node(scrutinee).map(|(v, _)| v),
                        Some(ExprView::Var(s)) if !self.ref_agg_vars.contains(&s)
                    );
                arms.iter().any(|arm| {
                    if self.expr_owns_temp_agg(arm.body) {
                        return true;
                    }
                    if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                        let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                        if arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs) {
                            return scrut_owns;
                        }
                    }
                    false
                })
            }
            _ => false,
        }
    }

    pub(super) fn expr_has_mixed_agg_ownership(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } if has_else && else_expr != ExprId::NONE => {
                self.expr_owns_temp_agg(then_expr) != self.expr_owns_temp_agg(else_expr)
                    || self.expr_has_mixed_agg_ownership(then_expr)
                    || self.expr_has_mixed_agg_ownership(else_expr)
            }
            ExprView::Block { tail, .. } => {
                tail != ExprId::NONE && self.expr_has_mixed_agg_ownership(tail)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_owns = self.expr_owns_temp_agg(scrutinee)
                    || matches!(
                        self.table.pod.expr_node(scrutinee).map(|(v, _)| v),
                        Some(ExprView::Var(s)) if !self.ref_agg_vars.contains(&s)
                    );
                let mut saw_own = false;
                let mut saw_borrow = false;
                for arm in arms {
                    let owns = if self.expr_owns_temp_agg(arm.body) {
                        true
                    } else if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                        let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                        arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs)
                            && scrut_owns
                    } else {
                        false
                    };
                    if owns {
                        saw_own = true;
                    } else {
                        saw_borrow = true;
                    }
                }
                saw_own && saw_borrow
            }
            _ => false,
        }
    }

    pub(super) fn root_var_sym(&self, mut expr_id: ExprId) -> Option<SymbolId> {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v)? {
                ExprView::Var(sym) => return Some(sym),
                ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
                _ => return None,
            }
        }
        None
    }

    pub(super) fn root_var_sym_with_borrow(&self, mut expr_id: ExprId) -> Option<SymbolId> {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v)? {
                ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => return Some(sym),
                ExprView::BorrowField { base, .. } => return Some(base),
                ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                } if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    expr_id = *exprs.last()?;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn infer_init_enum_payload_ty(&self, expr_id: ExprId) -> Option<TypeId> {
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.enum_payload_tys.get(&sym).copied()
            }
            ExprView::Deref(inner) => self.infer_init_enum_payload_ty(inner),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                let exprs = self.table.pod.expr_list(list_start, arg_count);
                let first = *exprs.first()?;
                if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                    self.resolve_map_layout(first).map(|l| l.val_ty)
                } else if cname == "Vec::pop" {
                    Some(self.resolve_vec_slot_and_elem(first).1)
                } else {
                    None
                }
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
                ..
            } => {
                let ename = self.table.symbols.resolve(enum_name);
                let vname = self.table.symbols.resolve(variant);
                if (is_option_enum_name(ename) || is_result_enum_name(ename))
                    && matches!(vname, "Some" | "Ok")
                    && payload_len >= 1
                {
                    let items = self.table.pod.expr_list(list_start, payload_len as u16);
                    items.first().and_then(|&e| {
                        let (pty, _) = self.infer_expr_agg_info(e)?;
                        if !pty.is_explicit_ref() && self.infer_expr_is_borrowed_agg(e) {
                            let bk = match self.table.pod.expr_node(e).map(|(v, _)| v) {
                                Some(ExprView::Borrow { kind, .. })
                                | Some(ExprView::BorrowField { kind, .. }) => kind,
                                _ => BorrowKind::Shared,
                            };
                            Some(TypeId::ref_of_elem(pty, bk))
                        } else {
                            Some(pty)
                        }
                    })
                } else {
                    None
                }
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self.infer_init_enum_payload_ty(then_expr).or_else(|| {
                if has_else && else_expr != ExprId::NONE {
                    self.infer_init_enum_payload_ty(else_expr)
                } else {
                    None
                }
            }),
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter()
                    .find_map(|arm| self.infer_init_enum_payload_ty(arm.body))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return self.infer_init_enum_payload_ty(linit);
                    }
                }
                self.infer_init_enum_payload_ty(tail)
            }
            _ => None,
        }
    }

    pub(super) fn copy_agg_slots(&mut self, src_base: u16, dst_base: u16, count: u16) -> u16 {
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_copy_slots(src_base, dst_base, count)
    }

    pub(super) fn lower_dyn_pop(&mut self, vslot: u16, dst_opt_slot: u16, stride: u16) {
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_dyn_pop(vslot, dst_opt_slot, stride);
    }

    pub(super) fn extract_str_arg(&mut self, expr_id: ExprId) -> Option<u16> {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                Some(self.intern_str(self.table.symbols.resolve(sym)))
            }
            _ => None,
        }
    }

    fn find_builtin_enum_idx(&self, primary: &str, mono_prefix: &str) -> u32 {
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

    pub(super) fn infer_expr_agg_info(&self, expr_id: ExprId) -> Option<(TypeId, u16)> {
        self.infer_expr_agg_info_masked(expr_id, &HashSet::new(), 0)
    }

    fn infer_expr_agg_info_masked(
        &self,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> Option<(TypeId, u16)> {
        if expr_id == ExprId::NONE || depth >= 32 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                if masked.contains(&sym) {
                    return None;
                }
                let &(_, ty) = self.agg_vars.get(&sym)?;
                let slots = self
                    .agg_var_slots
                    .get(&sym)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(ty));
                Some((ty, slots))
            }
            ExprView::BorrowField { base, field, .. } => {
                if masked.contains(&base) {
                    return None;
                }
                let &(_, base_ty) = self.agg_vars.get(&base)?;
                let (_, fty) =
                    resolve_struct_field_layout(self.table, self.all_modules, base_ty, field);
                if self.is_agg_ty(fty) {
                    Some((fty, self.agg_type_slots(fty)))
                } else {
                    None
                }
            }
            ExprView::Deref(inner) => self.infer_expr_agg_info_masked(inner, masked, depth + 1),
            ExprView::FieldAccess { base, field } => {
                let (base_ty, _) = self.infer_expr_agg_info_masked(base, masked, depth + 1)?;
                let (_, fty) =
                    resolve_struct_field_layout(self.table, self.all_modules, base_ty, field);
                if self.is_agg_ty(fty) {
                    Some((fty, self.agg_type_slots(fty)))
                } else {
                    None
                }
            }
            ExprView::StructInit { struct_name, .. } => {
                let (sidx, sdef) = self.find_struct_by_name(struct_name)?;
                Some((TypeId::struct_type(sidx as u32), sdef.total_slots as u16))
            }
            ExprView::EnumInit {
                enum_name,
                list_start,
                payload_len,
                ..
            } => {
                if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
                    if edef.max_payload_slots == 0 {
                        return None;
                    }
                    let mut total = edef.total_slots as u16;
                    if payload_len > 0 {
                        let items = self.table.pod.expr_list(list_start, payload_len as u16);
                        let mut payload_slots = 0u16;
                        for &eid in items {
                            payload_slots = payload_slots.saturating_add(
                                self.infer_expr_agg_info(eid).map(|(_, s)| s).unwrap_or(1),
                            );
                        }
                        total = total.max(1u16.saturating_add(payload_slots));
                    }
                    return Some((TypeId::enum_type(eidx as u32), total));
                }
                let ename = self.table.symbols.resolve(enum_name);
                if is_option_enum_name(ename) || is_result_enum_name(ename) {
                    return Some((TypeId::enum_type(0), 2));
                }
                None
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let items = self.table.pod.expr_list(list_start, list_len);
                let mut chosen: Option<TypeId> = None;
                for &eid in items {
                    let cand = if let Some((t, _)) = self.infer_expr_agg_info(eid) {
                        Some(t)
                    } else if self.is_slice_handle_expr(eid) {
                        Some(TypeId::STR)
                    } else {
                        None
                    };
                    if let Some(t) = cand {
                        let is_ph = matches!(t.classify(), TypeKind::Enum(ei) if self.table.enums.get(ei).is_some_and(|e| matches!(self.table.symbols.resolve(e.name), "Option" | "Result")));
                        if chosen.is_none() || !is_ph {
                            chosen = Some(t);
                            if !is_ph {
                                break;
                            }
                        }
                    }
                }
                let elem_ty = chosen.unwrap_or(TypeId::I32);
                let arr_ty = TypeId::array_of(elem_ty, list_len as u32);
                if self.is_agg_ty(arr_ty) {
                    Some((arr_ty, self.agg_type_slots(arr_ty)))
                } else {
                    None
                }
            }
            ExprView::ArrayIndex { base, .. } => {
                if masked.contains(&base) {
                    return None;
                }
                let &(_, ty) = self.agg_vars.get(&base)?;
                let elem = match ty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                    _ => return None,
                };
                if self.is_agg_ty(elem) {
                    Some((elem, self.agg_type_slots(elem)))
                } else {
                    None
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let ty = if masked.is_empty() {
                    resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        base,
                    )
                    .map(|(_, t)| t)
                } else {
                    None
                }
                .or_else(|| self.infer_expr_agg_info_masked(base, masked, depth + 1).map(|(t, _)| t))?;
                let elem = match ty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                    _ => return None,
                };
                if self.is_agg_ty(elem) {
                    Some((elem, self.agg_type_slots(elem)))
                } else {
                    None
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .last()
                        .and_then(|&e| self.infer_expr_agg_info_masked(e, masked, depth + 1));
                }
                if matches!(cname, "Vec::new" | "Vec::with_capacity") {
                    return Some((TypeId::VEC_I32, 4));
                }
                if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
                    return Some((TypeId::map_of(TypeId::I32, TypeId::I32), 6));
                }
                if matches!(cname, "String::new" | "String::from" | "to_string" | "__rux_cli_arg") {
                    return Some((TypeId::STRING, 4));
                }
                if cname == "__rux_fs_read_to_string" {
                    let eidx = self.find_builtin_enum_idx("__Result_String_i32", "Result");
                    return Some((TypeId::enum_type(eidx), 5));
                }
                if cname == "__rux_fs_read" {
                    let eidx = self.find_builtin_enum_idx("__Result_Vec_u8_i32", "Result");
                    return Some((TypeId::enum_type(eidx), 5));
                }
                if cname == "String::as_str" {
                    return Some((TypeId::STR, 4));
                }
                if cname == "String::as_bytes" {
                    return Some((TypeId::BYTES, 4));
                }
                if cname == "__rux_str_parse_i32" {
                    let eidx = self.find_builtin_enum_idx("Result", "__Result_");
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(&arg0) = exprs.first() {
                        if let Some((t, _)) =
                            self.infer_expr_agg_info_masked(arg0, masked, depth + 1)
                        {
                            if is_str_like_ty(t) {
                                return Some((TypeId::STR, 4));
                            }
                        }
                    }
                    return None;
                }
                if cname == "__rux_hashmap_slot_key" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.key_is_string {
                            return Some((layout.key_ty, 4));
                        }
                    }
                    return None;
                }
                if cname == "__rux_hashmap_slot_val" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.val_stride > 1 || self.is_agg_ty(layout.val_ty) {
                            return Some((layout.val_ty, layout.val_stride));
                        }
                    }
                    return None;
                }
                if cname == "Vec::pop" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .map(|&e| self.vec_elem_stride_for_expr(e))
                        .unwrap_or(1);
                    let eidx = self.find_builtin_enum_idx("Option", "__Option_");
                    return Some((TypeId::enum_type(eidx), 1 + stride));
                }
                if matches!(cname, "HashMap::insert" | "HashMap::get" | "HashMap::remove") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .and_then(|&e| self.resolve_map_layout(e))
                        .map(|l| l.val_stride)
                        .unwrap_or(1);
                    let eidx = self.find_builtin_enum_idx("Option", "__Option_");
                    return Some((TypeId::enum_type(eidx), 1 + stride));
                }
                if cname == "HashMap::index" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.val_stride > 1 || self.is_agg_ty(layout.val_ty) {
                            return Some((layout.val_ty, layout.val_stride));
                        }
                    }
                    return None;
                }
                let (ctable, _, func) = self.resolve_ast_callee(callee)?;
                let eff_ret = fn_effective_return_ty(ctable, func);
                self.map_callee_agg_type(ctable, eff_ret).or_else(|| {
                    if fn_uses_str_sret(ctable, self.all_modules, func) {
                        Some((TypeId::STR, 4))
                    } else {
                        None
                    }
                })
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self
                .infer_expr_agg_info_masked(then_expr, masked, depth + 1)
                .or_else(|| {
                    if has_else && else_expr != ExprId::NONE {
                        self.infer_expr_agg_info_masked(else_expr, masked, depth + 1)
                    } else {
                        None
                    }
                }),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_info = self.infer_expr_agg_info_masked(scrutinee, masked, depth + 1);
                for arm in arms {
                    let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    let mut arm_masked = masked.clone();
                    for &b in &arm.bindings[..cnt] {
                        if b != SymbolId::NONE {
                            arm_masked.insert(b);
                        }
                    }
                    if let Some(found) =
                        self.infer_expr_agg_info_masked(arm.body, &arm_masked, depth + 1)
                    {
                        return Some(found);
                    }
                    if let Some((scrut_ty, _)) = scrut_info {
                        if let TypeKind::Enum(eidx) = scrut_ty.classify() {
                            if let Some(edef) = self.table.enums.get(eidx) {
                                if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                                    if let Some(bi) =
                                        arm.bindings[..cnt].iter().position(|&b| b == bs)
                                    {
                                        if let Some(vdef) = edef
                                            .variants
                                            .iter()
                                            .find(|v| v.name == arm.variant_name)
                                        {
                                            if let Some(&pty) = vdef.payload_types.get(bi) {
                                                if self.is_agg_ty(pty) {
                                                    return Some((pty, self.agg_type_slots(pty)));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                None
            }
            ExprView::SubSlice { .. } if self.is_dyn_subslice_expr(expr_id) => {
                Some((TypeId::STR, 4))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((lty, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        if lty != TypeId::UNKNOWN {
                            return if self.is_agg_ty(lty) {
                                Some((lty, self.agg_type_slots(lty)))
                            } else {
                                None
                            };
                        }
                        return self.infer_expr_agg_info_masked(linit, masked, depth + 1);
                    }
                }
                if let Some((ExprView::FieldAccess { base, field }, _)) =
                    self.table.pod.expr_node(tail)
                {
                    if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(base) {
                        if let Some((lty, linit)) =
                            self.find_block_let_init(stmt_start, stmt_len, sym)
                        {
                            let base_ty = if lty != TypeId::UNKNOWN {
                                if self.is_agg_ty(lty) {
                                    Some(lty)
                                } else {
                                    None
                                }
                            } else {
                                self.infer_expr_agg_info_masked(linit, masked, depth + 1)
                                    .map(|(t, _)| t)
                            };
                            if let Some(bty) = base_ty {
                                let (_, fty) = resolve_struct_field_layout(
                                    self.table,
                                    self.all_modules,
                                    bty,
                                    field,
                                );
                                if self.is_agg_ty(fty) {
                                    return Some((fty, self.agg_type_slots(fty)));
                                }
                            }
                            return None;
                        }
                    }
                }
                let mut sub_masked = masked.clone();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, .. }, _)) =
                        self.table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                    }
                }
                self.infer_expr_agg_info_masked(tail, &sub_masked, depth + 1)
            }
            ExprView::Try(inner) => {
                let inner_ty = if masked.is_empty() {
                    resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        inner,
                    )
                    .map(|(_, t)| t)
                } else {
                    None
                }
                .or_else(|| {
                    self.infer_expr_agg_info_masked(inner, masked, depth + 1)
                        .map(|(t, _)| t)
                })?;
                if let TypeKind::Enum(eidx) = inner_ty.classify() {
                    if let Some(edef) = self.table.enums.get(eidx) {
                        let ok_ty = edef
                            .variants
                            .iter()
                            .find(|v| {
                                matches!(self.table.symbols.resolve(v.name), "Ok" | "Some")
                                    || v.discriminant == 1
                            })
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        if self.is_agg_ty(ok_ty) {
                            return Some((ok_ty, self.agg_type_slots(ok_ty)));
                        }
                        if ok_ty != TypeId::I32 {
                            return None;
                        }
                    }
                }
                if let Some(pty) = self.infer_init_enum_payload_ty(inner) {
                    if self.is_agg_ty(pty) {
                        return Some((pty, self.agg_type_slots(pty)));
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn is_slice_handle_expr(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::StrLit(_) | ExprView::ByteStrLit(_) => true,
            ExprView::SubSlice { .. } => !self.is_dyn_subslice_expr(expr_id),
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                !self.agg_vars.contains_key(&sym) && self.slice_vars.contains(&sym)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "String::as_str" | "String::as_bytes" | "HashMap::index") {
                    return false;
                }
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            !matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                        })
                        .unwrap_or(false);
                }
                if let Some((ctable, _, func)) = self.resolve_ast_callee(callee) {
                    if fn_uses_str_sret(ctable, self.all_modules, func) {
                        return false;
                    }
                    return func.return_ty == TypeId::STR || func.return_ty == TypeId::BYTES;
                }
                false
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.is_slice_handle_expr(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.is_slice_handle_expr(else_expr))
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| self.is_slice_handle_expr(arm.body))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((lty, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        if self.is_dyn_slice_source_expr(linit)
                            || matches!(self.infer_expr_agg_info(linit), Some((t, _)) if is_str_like_ty(t))
                        {
                            return false;
                        }
                        return lty == TypeId::STR
                            || lty == TypeId::BYTES
                            || self.is_slice_handle_expr(linit);
                    }
                }
                self.is_slice_handle_expr(tail)
            }
            _ => false,
        }
    }

    /// Infers the aggregate payload `TypeId` carried by `Some(x)` / `Ok(x)` from a `match` scrutinee.
    pub(super) fn infer_scrutinee_payload_agg_ty(&self, scrutinee: ExprId) -> Option<TypeId> {
        let val_ty = match self.table.pod.expr_node(scrutinee)?.0 {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.enum_payload_tys.get(&sym).copied()?
            }
            ExprView::Deref(inner) => return self.infer_scrutinee_payload_agg_ty(inner),
            ExprView::FieldAccess { base, field } => {
                let (base_ty, _) = self.infer_expr_agg_info(base)?;
                let (_, fty) =
                    resolve_struct_field_layout(self.table, self.all_modules, base_ty, field);
                let TypeKind::Enum(eidx) = fty.classify() else {
                    return None;
                };
                let edef = self.table.enums.get(eidx)?;
                edef.variants
                    .iter()
                    .find(|v| {
                        matches!(self.table.symbols.resolve(v.name), "Some" | "Ok")
                            || v.discriminant == 1
                    })
                    .and_then(|v| v.payload_types.first().copied())?
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                let exprs = self.table.pod.expr_list(list_start, arg_count);
                let first = *exprs.first()?;
                if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                    self.resolve_map_layout(first).map(|l| l.val_ty)?
                } else if cname == "Vec::pop" {
                    self.resolve_vec_slot_and_elem(first).1
                } else {
                    return None;
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return self.infer_scrutinee_payload_agg_ty(linit);
                    }
                }
                return self.infer_scrutinee_payload_agg_ty(tail);
            }
            _ => return None,
        };
        if matches!(
            val_ty.classify(),
            TypeKind::Struct(_)
                | TypeKind::Enum(_)
                | TypeKind::Vec(_)
                | TypeKind::Map(_, _)
                | TypeKind::Array(_, _)
        ) || is_str_like_ty(val_ty)
        {
            Some(val_ty)
        } else {
            None
        }
    }

    pub(super) fn is_type_copy_mir(&self, ty: TypeId) -> bool {
        self.is_type_copy_mir_depth(ty, 0)
    }

    fn is_type_copy_mir_depth(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        match ty.borrow_kind() {
            Some(BorrowKind::Shared) => return true,
            Some(BorrowKind::Mutable) => return false,
            None => {}
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            return true;
        }
        if ty == TypeId::STRING || ty == TypeId::MUT_REF_I32 {
            return false;
        }
        match ty.classify() {
            TypeKind::Primitive(_) | TypeKind::ArrayI32(_) => true,
            TypeKind::Array(elem, _) => self.is_type_copy_mir_depth(elem, depth + 1),
            TypeKind::Vec(_) | TypeKind::Map(_, _) => false,
            TypeKind::Struct(sidx) => {
                if self.struct_has_direct_drop(sidx) {
                    return false;
                }
                self.table
                    .structs
                    .get(sidx)
                    .map(|s| {
                        s.is_copy
                            && s.fields.iter().enumerate().all(|(fi, f)| {
                                self.table.struct_field_borrow(sidx, fi)
                                    != Some(BorrowKind::Mutable)
                                    && self.is_type_copy_mir_depth(f.ty, depth + 1)
                            })
                    })
                    .unwrap_or(false)
            }
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|edef| {
                    edef.variants.iter().all(|v| {
                        v.payload_types
                            .iter()
                            .all(|&pty| self.is_type_copy_mir_depth(pty, depth + 1))
                    })
                })
                .unwrap_or(true),
        }
    }

    pub(super) fn agg_contains_str_like(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 || ty.is_explicit_ref() {
            return false;
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            return true;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| {
                    s.fields.iter().enumerate().any(|(fi, f)| {
                        self.table.struct_field_borrow(sidx, fi).is_none()
                            && self.agg_contains_str_like(f.ty, depth + 1)
                    })
                })
                .unwrap_or(false),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| {
                    e.variants.iter().any(|v| {
                        v.payload_types
                            .iter()
                            .any(|&pty| self.agg_contains_str_like(pty, depth + 1))
                    })
                })
                .unwrap_or(false),
            TypeKind::Array(elem, _) => self.agg_contains_str_like(elem, depth + 1),
            _ => false,
        }
    }
}
