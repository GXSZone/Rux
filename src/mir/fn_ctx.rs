//! Per-function lowering state (`FnLowerer`) and AST resolution / MIR support helpers.
//!
//! Boundary invariant: acyclic DAG layer below `lower` and above `{agg_help, vec_str, hashmap, ir}`.

use crate::core::pod_ast::{AstTable, EnumDef, ExprView, FunctionDef, StructDef};
use crate::core::{ExprId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    agg_type_slots as help_agg_type_slots, elem_stride as help_elem_stride, map_callee_agg_type,
    resolve_ast_callee, resolve_enum_discriminant as help_resolve_enum_disc,
    resolve_struct_field_slot, resolve_vec_slot_and_elem as help_resolve_vec_slot,
};
use super::hashmap::{resolve_map_layout as help_resolve_map_layout, HashMapBuilder, MapLayout};
use super::ir::MirInst;
use super::vec_str::{DropResource, DropScopeTracker, MirEmitView};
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

/// Cohesive per-function MIR builder (eliminating split procedural lowering state).
pub(super) struct FnLowerer<'a> {
    pub(super) table: &'a AstTable,
    pub(super) all_modules: &'a [(String, AstTable)],
    pub(super) module_prefix: Option<&'a str>,
    pub(super) is_main_fn: bool,
    pub(super) import_aliases: HashMap<String, String>,
    pub(super) var_regs: HashMap<SymbolId, u16>,
    pub(super) agg_vars: HashMap<SymbolId, (u16, TypeId)>,
    pub(super) ref_agg_vars: HashSet<SymbolId>,
    pub(super) ptr_origins: HashMap<SymbolId, PtrOrigin>,
    pub(super) strings: Vec<String>,
    pub(super) callees: Vec<String>,
    pub(super) loop_stack: Vec<(u16, u16, usize)>,
    pub(super) drop_tracker: DropScopeTracker,
    pub(super) inline_ret_stack: Vec<InlineRetTarget>,
    pub(super) next_reg: u16,
    pub(super) reg_floor: u16,
    pub(super) next_agg: u16,
    pub(super) peak_agg: usize,
    pub(super) next_lbl: u16,
    pub(super) insts: Vec<MirInst>,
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
        for po in self.ptr_origins.values() {
            if let PtrOrigin::VReg(r) = *po {
                floor = floor.max(r.saturating_add(1));
            }
        }
        for it in &self.inline_ret_stack {
            floor = floor.max(it.ret_reg.saturating_add(1));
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
        help_resolve_vec_slot(self.table, &self.agg_vars, expr_id)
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
        help_resolve_map_layout(self.table, &self.agg_vars, expr_id)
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

    pub(super) fn drop_resource_for_ty(&self, base_slot: u16, ty: TypeId) -> Option<DropResource> {
        if ty == TypeId::STRING {
            return Some(DropResource::PageBuffer {
                base_slot,
                elem_bytes: 1,
            });
        }
        if let TypeKind::Vec(elem_ty) = ty.classify() {
            return Some(DropResource::PageBuffer {
                base_slot,
                elem_bytes: self.vec_elem_stride(elem_ty) * 4,
            });
        }
        if let TypeKind::Map(k_ty, v_ty) = ty.classify() {
            let key_is_string = k_ty == TypeId::STRING || k_ty == TypeId::STR;
            let ks = if key_is_string { 4 } else { 1 };
            let vs = self.vec_elem_stride(v_ty);
            return Some(DropResource::HashMap {
                base_slot,
                key_is_string,
                bucket_stride: 2 + ks + vs,
            });
        }
        None
    }

    pub(super) fn emit_drops_from(&mut self, depth: usize) {
        self.drop_tracker.emit_from_depth_preserving(
            depth,
            &mut self.insts,
            &mut self.next_reg,
            &mut self.next_lbl,
            &mut self.next_agg,
            &mut self.peak_agg,
        );
    }

    pub(super) fn pop_drops(&mut self) {
        self.drop_tracker.pop_and_emit(
            &mut self.insts,
            &mut self.next_reg,
            &mut self.next_lbl,
            &mut self.next_agg,
            &mut self.peak_agg,
        );
    }

    pub(super) fn drop_sym_now(&mut self, sym: SymbolId) {
        self.drop_tracker.drop_sym_now(
            sym,
            &mut self.insts,
            &mut self.next_reg,
            &mut self.next_lbl,
            &mut self.next_agg,
            &mut self.peak_agg,
        );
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

    pub(super) fn lower_string_push_str(&mut self, dest_slot: u16, arg_expr: ExprId) {
        let view = self.table.pod.expr_node(arg_expr).map(|(v, _)| v);
        let src_info = match view {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let sreg = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: sreg,
                    str_idx: sidx,
                });
                let lreg = self.alloc_reg();
                self.insts
                    .push(MirInst::SliceLen { dst: lreg, src: sreg });
                Some((true, sreg, lreg))
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => {
                if let Some((src_slot, ty)) = self.agg_vars.get(&sym).copied() {
                    if ty == TypeId::STRING {
                        let lreg = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: lreg,
                            base_slot: src_slot + 2,
                            index_reg: 0,
                            has_index: false,
                        });
                        Some((false, src_slot, lreg))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((is_lit, src_id, len_reg)) = src_info {
            MirEmitView {
                insts: &mut self.insts,
                next_reg: &mut self.next_reg,
                next_lbl: &mut self.next_lbl,
            }
            .emit_string_append(dest_slot, is_lit, src_id, len_reg);
        }
    }

    pub(super) fn infer_expr_agg_info(&self, expr_id: ExprId) -> Option<(TypeId, u16)> {
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) => {
                let &(_, ty) = self.agg_vars.get(&sym)?;
                Some((ty, self.agg_type_slots(ty)))
            }
            ExprView::StructInit { struct_name, .. } => {
                let (sidx, sdef) = self.find_struct_by_name(struct_name)?;
                Some((TypeId::struct_type(sidx as u32), sdef.total_slots as u16))
            }
            ExprView::EnumInit { enum_name, .. } => {
                if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
                    if edef.max_payload_slots == 0 {
                        return None;
                    }
                    return Some((TypeId::enum_type(eidx as u32), edef.total_slots as u16));
                }
                let ename = self.table.symbols.resolve(enum_name);
                if matches!(ename, "Option" | "Result") {
                    return Some((TypeId::enum_type(0), 2));
                }
                None
            }
            ExprView::ArrayIndex { base, .. } => {
                let &(_, ty) = self.agg_vars.get(&base)?;
                let TypeKind::Vec(elem) = ty.classify() else {
                    return None;
                };
                if matches!(elem.classify(), TypeKind::Struct(_) | TypeKind::Enum(_)) {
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
                if matches!(cname, "Vec::new" | "Vec::with_capacity") {
                    return Some((TypeId::VEC_I32, 4));
                }
                if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
                    return Some((TypeId::map_of(TypeId::I32, TypeId::I32), 6));
                }
                if matches!(cname, "String::new" | "String::from" | "to_string") {
                    return Some((TypeId::STRING, 4));
                }
                if cname == "Vec::pop" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .map(|&e| self.vec_elem_stride_for_expr(e))
                        .unwrap_or(1);
                    let eidx = self
                        .table
                        .enums
                        .iter()
                        .position(|e| self.table.symbols.resolve(e.name) == "Option")
                        .unwrap_or(0);
                    return Some((TypeId::enum_type(eidx as u32), 1 + stride));
                }
                if matches!(cname, "HashMap::insert" | "HashMap::get" | "HashMap::remove") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .and_then(|&e| self.resolve_map_layout(e))
                        .map(|l| l.val_stride)
                        .unwrap_or(1);
                    let eidx = self
                        .table
                        .enums
                        .iter()
                        .position(|e| self.table.symbols.resolve(e.name) == "Option")
                        .unwrap_or(0);
                    return Some((TypeId::enum_type(eidx as u32), 1 + stride));
                }
                if cname == "HashMap::index" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.val_stride > 1
                            || matches!(
                                layout.val_ty.classify(),
                                TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Vec(_)
                            )
                            || layout.val_ty == TypeId::STRING
                        {
                            return Some((layout.val_ty, layout.val_stride));
                        }
                    }
                    return None;
                }
                let (ctable, _, func) = self.resolve_ast_callee(callee)?;
                self.map_callee_agg_type(ctable, func.return_ty)
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self.infer_expr_agg_info(then_expr).or_else(|| {
                if has_else && else_expr != ExprId::NONE {
                    self.infer_expr_agg_info(else_expr)
                } else {
                    None
                }
            }),
            _ => None,
        }
    }

    /// Infers the aggregate payload `TypeId` carried by `Some(x)` / `Ok(x)` from a `match` scrutinee.
    pub(super) fn infer_scrutinee_payload_agg_ty(&self, scrutinee: ExprId) -> Option<TypeId> {
        let (
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            },
            _,
        ) = self.table.pod.expr_node(scrutinee)?
        else {
            return None;
        };
        let cname = self.table.symbols.resolve(callee);
        let exprs = self.table.pod.expr_list(list_start, arg_count);
        let first = *exprs.first()?;
        let val_ty = if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
            self.resolve_map_layout(first).map(|l| l.val_ty)?
        } else if cname == "Vec::pop" {
            self.resolve_vec_slot_and_elem(first).1
        } else {
            return None;
        };
        if matches!(
            val_ty.classify(),
            TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Vec(_) | TypeKind::Map(_, _)
        ) || val_ty == TypeId::STRING
        {
            Some(val_ty)
        } else {
            None
        }
    }

    pub(super) fn bind_fn_params_on_entry(&mut self, func: &FunctionDef) {
        for (i, &(psym, pty)) in func.params.iter().enumerate() {
            if i == 0 {
                if let Some(sidx) = func.receiver_struct {
                    let slots = self
                        .table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u16)
                        .unwrap_or(1);
                    let base = self.alloc_agg(slots);
                    self.agg_vars
                        .insert(psym, (base, TypeId::struct_type(sidx as u32)));
                    continue;
                }
            }
            if matches!(pty.classify(), TypeKind::Vec(_)) || pty == TypeId::STRING {
                let base = self.alloc_agg(4);
                self.agg_vars.insert(psym, (base, pty));
                continue;
            }
            if matches!(pty.classify(), TypeKind::Map(_, _)) {
                let base = self.alloc_agg(6);
                self.agg_vars.insert(psym, (base, pty));
                continue;
            }
            match pty.classify() {
                TypeKind::Struct(sidx) => {
                    let slots = self
                        .table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u16)
                        .unwrap_or(1);
                    let base = self.alloc_agg(slots);
                    self.agg_vars.insert(psym, (base, pty));
                    continue;
                }
                TypeKind::Enum(eidx)
                    if self
                        .table
                        .enums
                        .get(eidx)
                        .map(|e| e.max_payload_slots > 0)
                        .unwrap_or(false) =>
                {
                    let slots = self.table.enums[eidx].total_slots as u16;
                    let base = self.alloc_agg(slots);
                    self.agg_vars.insert(psym, (base, pty));
                    continue;
                }
                _ => {}
            }
            let r = self.alloc_reg();
            self.var_regs.insert(psym, r);
            self.insts.push(MirInst::LoadParam {
                dst: r,
                param_idx: i as u8,
            });
        }
    }
}
