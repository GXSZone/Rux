//! Statement and block lowering methods for [super::super::fn_ctx::FnLowerer].

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, StmtId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    expr_has_borrow_root, is_str_like_ty, resolve_nested_agg_slot, resolve_struct_field_layout,
    strip_mut_ref_target, ty_needs_ref_identity,
};
use super::super::drop_lower::{DropResource, DropScopeTracker};
use super::super::fn_ctx::{FnLowerer, PtrOrigin, SavedSymBinding};
use super::super::ir::{MirFloatOp, MirInst};
use super::super::rt::RtEmitOp;
use std::collections::{HashMap, HashSet};

impl<'a> FnLowerer<'a> {
    pub(super) fn lower_stmts(&mut self, start: usize, len: usize) -> u16 {
        self.lower_stmts_inner(start, len, true)
    }

    pub(super) fn lower_stmts_inner(&mut self, start: usize, len: usize, push_frame: bool) -> u16 {
        if push_frame {
            let saved_shadowed_regs_len = self.shadowed_regs.len();
            let mut shadowed_syms: HashMap<SymbolId, SavedSymBinding> = HashMap::new();
            self.drop_tracker.push_frame();
            let last = self.lower_stmts_inner_tracked(start, len, Some(&mut shadowed_syms));
            self.pop_drops();
            self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
            last
        } else {
            self.lower_stmts_inner_tracked(start, len, None)
        }
    }

    pub(super) fn lower_stmts_inner_tracked(
        &mut self,
        start: usize,
        len: usize,
        mut shadowed_syms: Option<&mut HashMap<SymbolId, SavedSymBinding>>,
    ) -> u16 {
        let mut last = 0u16;
        for idx in start..(start + len) {
            let Some((stmt, cur_sp)) = self.table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let {
                    name, ty, init, ..
                } => {
                    let ty = self.resolve_mir_ty(ty);
                    if ty != TypeId::UNKNOWN {
                        self.var_tys.insert(name, ty);
                    } else if let Some(inferred) = self.infer_expr_scalar_ty(init, 0) {
                        self.var_tys.insert(name, inferred);
                    }
                    if let Some(map) = shadowed_syms.as_deref_mut() {
                        self.record_shadowed_sym(name, map);
                    }
                    let prev_own_agg_dest = self.own_agg_dest;
                    self.own_agg_dest = false;
                    let init_view = self
                        .table
                        .pod
                        .expr_node(init)
                        .map(|(v, _)| v)
                        .unwrap_or(ExprView::Tombstone);
                    match init_view {
                        ExprView::ArrayLit {
                            list_start,
                            list_len,
                        } => {
                            let inferred_arr_ty = if matches!(ty.classify(), TypeKind::Array(_, _))
                            {
                                Some(ty)
                            } else {
                                self.infer_expr_agg_info(init)
                                    .map(|(t, _)| t)
                                    .filter(|t| matches!(t.classify(), TypeKind::Array(_, _)))
                            };
                            if let Some(arr_ty) = inferred_arr_ty {
                                let mut collected_borrowed = HashSet::new();
                                self.collect_borrowed_struct_fields(
                                    init,
                                    0,
                                    name,
                                    &mut collected_borrowed,
                                    0,
                                );
                                self.borrowed_struct_fields.retain(|&(s, _, _)| s != name);
                                self.borrowed_struct_fields.extend(collected_borrowed);
                                let slots = self.agg_type_slots(arr_ty);
                                let base = self.alloc_agg(slots);
                                last = self.lower_owned_agg_into_slots(init, base, arr_ty);
                                self.agg_vars.insert(name, (base, arr_ty));
                                self.agg_var_slots.insert(name, slots);
                                self.enum_payload_tys.remove(&name);
                                self.ref_agg_vars.remove(&name);
                                self.elem_borrow_origins.remove(&name);
                                self.mut_ptr_vars.remove(&name);
                                self.scalar_addr_slots.remove(&name);
                                self.slice_vars.remove(&name);
                                self.dyn_slice_vars.remove(&name);
                                self.var_regs.remove(&name);
                                self.ptr_origins.remove(&name);
                                self.var_scope_depths.insert(
                                    name,
                                    self.drop_tracker.depth().saturating_sub(1),
                                );
                                self.register_var_drops_with_flags(name, base, arr_ty);
                            } else {
                                let declared_len = match ty.classify() {
                                    TypeKind::ArrayI32(n) => n,
                                    _ => list_len as usize,
                                };
                                let count = declared_len.max(list_len as usize);
                                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                                let mut item_regs = Vec::with_capacity(items.len());
                                for eid in items {
                                    item_regs.push(self.lower_expr(eid));
                                }
                                let base = self.alloc_agg(count as u16);
                                for (i, vr) in item_regs.into_iter().enumerate() {
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: base + i as u16,
                                        index_reg: 0,
                                        has_index: false,
                                        src: vr,
                                    });
                                }
                                self.agg_vars
                                    .insert(name, (base, TypeId::array_i32(count as u32)));
                                self.agg_var_slots.insert(name, count as u16);
                                self.enum_payload_tys.remove(&name);
                                self.ref_agg_vars.remove(&name);
                                self.elem_borrow_origins.remove(&name);
                                self.mut_ptr_vars.remove(&name);
                                self.scalar_addr_slots.remove(&name);
                                self.slice_vars.remove(&name);
                                self.dyn_slice_vars.remove(&name);
                                self.var_regs.remove(&name);
                                self.ptr_origins.remove(&name);
                            }
                        }
                        ExprView::Borrow { kind, target }
                            if !self.is_promoted_dyn_str_let(name, ty, init)
                                && !self.mut_ptr_vars.contains_key(&target)
                                && !self.ptr_origins.contains_key(&target)
                                && !(kind == BorrowKind::Mutable
                                    && self.reassigned_vars.contains(&name)) =>
                        {
                            self.mut_ptr_vars.remove(&name);
                            self.scalar_addr_slots.remove(&name);
                            let agg_target = self.agg_vars.get(&target).copied();
                            if let Some((bslot, bty)) = agg_target {
                                self.agg_vars.insert(name, (bslot, bty));
                                if let Some(&tslots) = self.agg_var_slots.get(&target) {
                                    self.agg_var_slots.insert(name, tslots);
                                } else {
                                    self.agg_var_slots.remove(&name);
                                }
                                if self.drop_resource_for_ty(bslot, bty).is_none() {
                                    if let Some(pty) = self.enum_payload_tys.get(&target).copied() {
                                        self.enum_payload_tys.insert(name, pty);
                                    } else {
                                        self.enum_payload_tys.remove(&name);
                                    }
                                } else {
                                    self.enum_payload_tys.remove(&name);
                                }
                                self.ref_agg_vars.insert(name);
                                if let Some(mut orig) = self.elem_borrow_origins.get(&target).cloned() {
                                    if kind == BorrowKind::Mutable {
                                        orig.is_mutable = true;
                                    }
                                    self.elem_borrow_origins.insert(name, orig);
                                } else {
                                    self.elem_borrow_origins.remove(&name);
                                }
                                self.slice_vars.remove(&name);
                                if self.dyn_slice_vars.contains(&target)
                                    || is_str_like_ty(bty)
                                    || matches!(ty, TypeId::STR | TypeId::BYTES)
                                {
                                    self.dyn_slice_vars.insert(name);
                                } else {
                                    self.dyn_slice_vars.remove(&name);
                                }
                                self.var_regs.remove(&name);
                                self.ptr_origins.remove(&name);
                            } else if let Some(sslot) = self.scalar_addr_slots.get(&target).copied() {
                                self.agg_vars.remove(&name);
                                self.agg_var_slots.remove(&name);
                                self.enum_payload_tys.remove(&name);
                                self.ref_agg_vars.remove(&name);
                                self.elem_borrow_origins.remove(&name);
                                self.slice_vars.remove(&name);
                                self.dyn_slice_vars.remove(&name);
                                self.var_regs.remove(&name);
                                self.ptr_origins.insert(name, PtrOrigin::AggSlot(sslot));
                            } else {
                                let tr = self.var_regs.get(&target).copied().unwrap_or(0);
                                self.agg_vars.remove(&name);
                                self.agg_var_slots.remove(&name);
                                self.enum_payload_tys.remove(&name);
                                self.ref_agg_vars.remove(&name);
                                self.elem_borrow_origins.remove(&name);
                                if self.slice_vars.contains(&target) {
                                    self.slice_vars.insert(name);
                                } else {
                                    self.slice_vars.remove(&name);
                                }
                                self.dyn_slice_vars.remove(&name);
                                self.ptr_origins.insert(name, PtrOrigin::VReg(tr));
                                self.var_regs.insert(name, tr);
                                last = tr;
                            }
                        }
                        ExprView::BorrowField { kind, base, field }
                            if !self.is_promoted_dyn_str_let(name, ty, init)
                                && !(kind == BorrowKind::Mutable
                                    && self.reassigned_vars.contains(&name))
                                && self.agg_vars.get(&base).is_some_and(|&(_, sty)| {
                                    let (_, fty) = resolve_struct_field_layout(
                                        self.table,
                                        self.all_modules,
                                        sty,
                                        field,
                                    );
                                    !self.field_is_mut_borrow(sty, field, fty)
                                }) =>
                        {
                            self.mut_ptr_vars.remove(&name);
                            self.scalar_addr_slots.remove(&name);
                            if let Some((bslot, sty)) = self.agg_vars.get(&base).copied() {
                                let (fslot, fty) = resolve_struct_field_layout(
                                    self.table,
                                    self.all_modules,
                                    sty,
                                    field,
                                );
                                if let Some(mut orig) = self.elem_borrow_origins.get(&base).cloned() {
                                    orig.target_slot = bslot + fslot;
                                    orig.target_ty = fty;
                                    if let Some(last_hop) = orig.hops.last_mut() {
                                        last_hop.field_offset =
                                            last_hop.field_offset.saturating_add(fslot);
                                    }
                                    if kind == BorrowKind::Mutable {
                                        orig.is_mutable = true;
                                    }
                                    self.elem_borrow_origins.insert(name, orig);
                                } else {
                                    self.elem_borrow_origins.remove(&name);
                                }
                                if self.is_agg_ty(fty) {
                                    self.agg_vars.insert(name, (bslot + fslot, fty));
                                    self.agg_var_slots.insert(name, self.agg_type_slots(fty));
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.insert(name);
                                    self.slice_vars.remove(&name);
                                    if is_str_like_ty(fty.strip_ref()) {
                                        self.dyn_slice_vars.insert(name);
                                    } else {
                                        self.dyn_slice_vars.remove(&name);
                                    }
                                    self.var_regs.remove(&name);
                                    self.ptr_origins.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                } else {
                                    self.agg_vars.remove(&name);
                                    self.agg_var_slots.remove(&name);
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.remove(&name);
                                    self.slice_vars.remove(&name);
                                    self.dyn_slice_vars.remove(&name);
                                    self.var_regs.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                    self.ptr_origins
                                        .insert(name, PtrOrigin::AggSlot(bslot + fslot));
                                }
                            }
                        }
                        _ => {
                            let is_promoted_dyn_str = self.is_promoted_dyn_str_let(name, ty, init);
                            let is_ref_alias = !is_promoted_dyn_str
                                && self.expr_yields_mut_ptr(init, 0).is_none()
                                && (expr_has_borrow_root(self.table, init)
                                    || matches!(init_view, ExprView::Var(s) if self.ref_agg_vars.contains(&s)));
                            let borrowed_slot = if is_ref_alias {
                                resolve_nested_agg_slot(
                                    self.table,
                                    self.all_modules,
                                    &self.agg_vars,
                                    init,
                                )
                            } else {
                                None
                            };
                            if let Some((slot, slot_ty)) = borrowed_slot {
                                if let Some(mut orig) = self
                                    .root_var_sym_with_borrow(init)
                                    .and_then(|rs| self.elem_borrow_origins.get(&rs).cloned())
                                {
                                    let delta = slot.saturating_sub(orig.target_slot);
                                    orig.target_slot = slot;
                                    orig.target_ty = slot_ty;
                                    if let Some(last_hop) = orig.hops.last_mut() {
                                        last_hop.field_offset =
                                            last_hop.field_offset.saturating_add(delta);
                                    }
                                    self.elem_borrow_origins.insert(name, orig);
                                } else {
                                    self.elem_borrow_origins.remove(&name);
                                }
                                self.mut_ptr_vars.remove(&name);
                                self.scalar_addr_slots.remove(&name);
                                if self.is_agg_ty(slot_ty) {
                                    let eff_ty = if ty != TypeId::UNKNOWN && self.is_agg_ty(ty) {
                                        ty
                                    } else {
                                        slot_ty
                                    };
                                    self.agg_vars.insert(name, (slot, eff_ty));
                                    self.agg_var_slots
                                        .insert(name, self.agg_type_slots(eff_ty));
                                    if self.drop_resource_for_ty(slot, eff_ty).is_none() {
                                        if let Some(pty) = self.infer_init_enum_payload_ty(init) {
                                            self.enum_payload_tys.insert(name, pty);
                                        } else {
                                            self.enum_payload_tys.remove(&name);
                                        }
                                    } else {
                                        self.enum_payload_tys.remove(&name);
                                    }
                                    self.ref_agg_vars.insert(name);
                                    self.slice_vars.remove(&name);
                                    if is_str_like_ty(eff_ty.strip_ref()) {
                                        self.dyn_slice_vars.insert(name);
                                    } else {
                                        self.dyn_slice_vars.remove(&name);
                                    }
                                    self.var_regs.remove(&name);
                                    self.ptr_origins.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                } else {
                                    self.agg_vars.remove(&name);
                                    self.agg_var_slots.remove(&name);
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.remove(&name);
                                    self.slice_vars.remove(&name);
                                    self.dyn_slice_vars.remove(&name);
                                    self.var_regs.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                    self.ptr_origins.insert(name, PtrOrigin::AggSlot(slot));
                                }
                            } else if let Some(orig) = if is_ref_alias {
                                self.resolve_elem_borrow_path(init)
                            } else {
                                None
                            } {
                                let slot = orig.target_slot;
                                let slot_ty = orig.target_ty;
                                self.elem_borrow_origins.insert(name, orig);
                                if self.is_agg_ty(slot_ty) {
                                    let eff_ty = if ty != TypeId::UNKNOWN && self.is_agg_ty(ty) {
                                        ty
                                    } else {
                                        slot_ty
                                    };
                                    self.agg_vars.insert(name, (slot, eff_ty));
                                    self.agg_var_slots
                                        .insert(name, self.agg_type_slots(eff_ty));
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.insert(name);
                                    self.slice_vars.remove(&name);
                                    self.dyn_slice_vars.remove(&name);
                                    self.var_regs.remove(&name);
                                    self.ptr_origins.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                } else {
                                    self.agg_vars.remove(&name);
                                    self.agg_var_slots.remove(&name);
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.remove(&name);
                                    self.slice_vars.remove(&name);
                                    self.dyn_slice_vars.remove(&name);
                                    self.var_regs.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                    self.mut_ptr_vars.remove(&name);
                                    self.scalar_addr_slots.remove(&name);
                                    self.ptr_origins.insert(name, PtrOrigin::AggSlot(slot));
                                }
                            } else {
                                self.elem_borrow_origins.remove(&name);
                                let mut_ptr_bare_ty = if !is_promoted_dyn_str
                                    && !matches!(init_view, ExprView::ArrayLit { .. })
                                {
                                    self.expr_yields_mut_ptr(init, 0)
                                        .or_else(|| {
                                            (ty.borrow_kind() == Some(BorrowKind::Mutable)
                                                && !ty.is_dyn_fat_ptr())
                                            .then(|| strip_mut_ref_target(ty))
                                        })
                                        .or_else(|| {
                                            self.expr_yields_any_ref(init, 0)
                                                .then(|| {
                                                    if ty != TypeId::UNKNOWN {
                                                        self.resolve_mir_ty(ty).strip_ref()
                                                    } else {
                                                        self.infer_d5_or_base_agg_info(init)
                                                            .map(|(t, _)| t.strip_ref())
                                                            .unwrap_or(TypeId::UNKNOWN)
                                                    }
                                                })
                                                .filter(|&bare| {
                                                    bare != TypeId::UNKNOWN
                                                        && self.is_agg_ty(bare)
                                                        && ty_needs_ref_identity(self.table, bare, 0)
                                                })
                                        })
                                } else {
                                    None
                                };
                                if let Some(bare_ty) = mut_ptr_bare_ty {
                                    let ptr_slot = self.alloc_agg(2);
                                    self.emit_store_mut_ptr(init, ptr_slot);
                                    last = 0;
                                    self.agg_vars.remove(&name);
                                    self.agg_var_slots.remove(&name);
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.remove(&name);
                                    self.slice_vars.remove(&name);
                                    self.dyn_slice_vars.remove(&name);
                                    self.var_regs.remove(&name);
                                    self.ptr_origins.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                    self.scalar_addr_slots.remove(&name);
                                    self.mut_ptr_vars.insert(name, (ptr_slot, bare_ty));
                                } else {
                                let str_view_alias = if !is_promoted_dyn_str {
                                    if let ExprView::Call {
                                        callee,
                                        list_start,
                                        arg_count,
                                    } = init_view
                                    {
                                        let cname = self.table.symbols.resolve(callee);
                                        if matches!(cname, "String::as_bytes" | "String::as_str")
                                            && arg_count >= 1
                                        {
                                            let arg0 =
                                                self.table.pod.expr_list(list_start, arg_count)[0];
                                            resolve_nested_agg_slot(
                                                self.table,
                                                self.all_modules,
                                                &self.agg_vars,
                                                arg0,
                                            )
                                            .filter(|&(_, rty)| is_str_like_ty(rty))
                                            .map(|(rslot, _)| {
                                                let aty = if ty != TypeId::UNKNOWN {
                                                    ty
                                                } else if cname == "String::as_str" {
                                                    TypeId::STR
                                                } else {
                                                    TypeId::BYTES
                                                };
                                                (rslot, aty)
                                            })
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                let fmt_temp_alias = if str_view_alias.is_none()
                                    && self.table.symbols.resolve(name).starts_with("__fmt_arg_")
                                    && !matches!(init_view, ExprView::Var(_))
                                    && self.infer_expr_agg_info(init).is_some()
                                {
                                    self.eval_temp_agg_borrowed_slot_arr(init)
                                } else {
                                    None
                                };
                                if let Some((alias_slot, alias_ty)) =
                                    str_view_alias.or(fmt_temp_alias)
                                {
                                    self.agg_vars.insert(name, (alias_slot, alias_ty));
                                    self.agg_var_slots
                                        .insert(name, self.agg_type_slots(alias_ty));
                                    self.enum_payload_tys.remove(&name);
                                    self.ref_agg_vars.insert(name);
                                    self.slice_vars.remove(&name);
                                    if is_str_like_ty(alias_ty) {
                                        self.dyn_slice_vars.insert(name);
                                    } else {
                                        self.dyn_slice_vars.remove(&name);
                                    }
                                    self.var_regs.remove(&name);
                                    self.ptr_origins.remove(&name);
                                    self.var_scope_depths.remove(&name);
                                    self.mut_ptr_vars.remove(&name);
                                    self.scalar_addr_slots.remove(&name);
                                } else {
                                    let is_pure_lit_slice = !is_promoted_dyn_str
                                        && self.pure_lit_slice_vars.contains(&name);
                                    let explicit_agg = if is_pure_lit_slice {
                                        None
                                    } else if self.is_agg_ty(ty) {
                                        Some((ty, self.agg_type_slots(ty)))
                                    } else if self.is_slice_handle_expr(init) {
                                        Some((TypeId::BYTES, 4))
                                    } else {
                                        None
                                    };
                                    let inferred_agg = if is_pure_lit_slice {
                                        None
                                    } else {
                                        self.infer_d5_or_base_agg_info(init)
                                    };
                                    let resolved_agg = if is_promoted_dyn_str {
                                        Some((TypeId::STR, 4))
                                    } else {
                                        match (explicit_agg, inferred_agg) {
                                            (Some((ety, eslots)), Some((_, islots))) => {
                                                Some((ety, eslots.max(islots)))
                                            }
                                            (Some(e), None) => Some(e),
                                            (None, Some(i)) => Some(i),
                                            (None, None) => None,
                                        }
                                    };
                                    if let Some((agg_ty, slots)) = resolved_agg {
                                        let is_dyn_slice = is_promoted_dyn_str
                                            || (is_str_like_ty(agg_ty)
                                                && (agg_ty.strip_ref() != TypeId::STRING
                                                    || self.is_dyn_slice_source_expr(init)
                                                    || matches!(ty, TypeId::BYTES | TypeId::STR)));
                                        let is_addr_borrow = !is_dyn_slice
                                            && !agg_ty.is_dyn_fat_ptr()
                                            && !ty.is_dyn_fat_ptr()
                                            && (self.expr_is_addr_of_borrow(init)
                                                || ty.borrow_kind().is_some()
                                                || agg_ty.borrow_kind().is_some());
                                        let is_borrowed = is_addr_borrow
                                            || (!is_dyn_slice
                                                && !agg_ty.is_dyn_fat_ptr()
                                                && !ty.is_dyn_fat_ptr()
                                                && self.infer_expr_is_borrowed_agg(init));
                                        let mut collected_borrowed = HashSet::new();
                                        self.collect_borrowed_struct_fields(
                                            init,
                                            0,
                                            name,
                                            &mut collected_borrowed,
                                            0,
                                        );
                                        self.borrowed_struct_fields.retain(|&(s, _, _)| s != name);
                                        self.borrowed_struct_fields.extend(collected_borrowed);
                                        let base = self.alloc_agg(slots);
                                        last = if is_borrowed {
                                            self.lower_agg_into_slots(init, base, agg_ty)
                                        } else {
                                            self.lower_owned_agg_into_slots(init, base, agg_ty)
                                        };
                                        self.agg_vars.insert(name, (base, agg_ty));
                                        self.agg_var_slots.insert(name, slots);
                                        self.mut_ptr_vars.remove(&name);
                                        self.scalar_addr_slots.remove(&name);
                                        self.ref_agg_vars.remove(&name);
                                        self.slice_vars.remove(&name);
                                        if is_dyn_slice {
                                            self.dyn_slice_vars.insert(name);
                                        } else {
                                            self.dyn_slice_vars.remove(&name);
                                        }
                                        self.var_regs.remove(&name);
                                        self.ptr_origins.remove(&name);
                                        let is_concrete_registered_enum = matches!(
                                            agg_ty.classify(),
                                            TypeKind::Enum(eidx) if self.table.enums.get(eidx).is_some()
                                        ) && !self.is_placeholder_enum_ty(agg_ty);
                                        if !is_concrete_registered_enum
                                            && self.drop_resource_for_ty(base, agg_ty).is_none()
                                        {
                                            if let Some(pty) = self.infer_d5_or_base_enum_payload_ty(init) {
                                                self.enum_payload_tys.insert(name, pty);
                                            } else {
                                                self.enum_payload_tys.remove(&name);
                                            }
                                        } else {
                                            self.enum_payload_tys.remove(&name);
                                        }
                                        if is_borrowed {
                                            self.ref_agg_vars.insert(name);
                                            self.var_scope_depths.remove(&name);
                                        } else if self.static_only_slice_vars.contains(&name) {
                                            self.var_scope_depths.remove(&name);
                                        } else {
                                            self.var_scope_depths.insert(
                                                name,
                                                self.drop_tracker.depth().saturating_sub(1),
                                            );
                                            self.register_var_drops_with_flags(name, base, agg_ty);
                                        }
                                    } else {
                                        let is_slice = ty == TypeId::STR
                                            || ty == TypeId::BYTES
                                            || self.is_slice_handle_expr(init);
                                        let ir = self.lower_expr(init);
                                        self.agg_vars.remove(&name);
                                        self.agg_var_slots.remove(&name);
                                        self.enum_payload_tys.remove(&name);
                                        self.ref_agg_vars.remove(&name);
                                        self.dyn_slice_vars.remove(&name);
                                        self.ptr_origins.remove(&name);
                                        self.mut_ptr_vars.remove(&name);
                                        if is_slice {
                                            self.slice_vars.insert(name);
                                        } else {
                                            self.slice_vars.remove(&name);
                                        }
                                        let eff_scalar_ty = if ty != TypeId::UNKNOWN {
                                            ty
                                        } else {
                                            self.var_tys.get(&name).copied().unwrap_or(TypeId::I32)
                                        };
                                        let is_multi_scalar = eff_scalar_ty.strip_ref().is_float()
                                            || eff_scalar_ty.strip_ref().is_64bit_int();
                                        if self.addr_taken_scalars.contains(&name)
                                            || (is_multi_scalar && self.reassigned_vars.contains(&name))
                                        {
                                            let slots = self.scalar_slot_count(eff_scalar_ty);
                                            let sslot = self.alloc_agg(slots);
                                            self.emit_scalar_stack_store(
                                                sslot,
                                                0,
                                                false,
                                                ir,
                                                eff_scalar_ty,
                                            );
                                            self.var_regs.remove(&name);
                                            self.scalar_addr_slots.insert(name, sslot);
                                        } else if is_multi_scalar {
                                            self.scalar_addr_slots.remove(&name);
                                            self.var_regs.insert(name, ir);
                                        } else {
                                            self.scalar_addr_slots.remove(&name);
                                            let vr = self.alloc_reg();
                                            self.var_regs.insert(name, vr);
                                            if vr != ir {
                                                self.insts
                                                    .push(MirInst::MoveReg { dst: vr, src: ir });
                                            }
                                        }
                                        last = ir;
                                    }
                                }
                                }
                            }
                        }
                    }
                    self.own_agg_dest = prev_own_agg_dest;
                }
                StmtView::Assign { target, value } => {
                    let mut collected_borrowed = HashSet::new();
                    self.collect_borrowed_struct_fields(
                        value,
                        0,
                        target,
                        &mut collected_borrowed,
                        0,
                    );
                    self.borrowed_struct_fields.retain(|&(s, _, _)| s != target);
                    self.borrowed_struct_fields.extend(collected_borrowed);
                    last = self.lower_assign_stmt(target, value);
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&target) {
                        if !self.ref_agg_vars.contains(&target)
                            && !self.static_only_slice_vars.contains(&target)
                            && self.drop_resource_for_var(target, bslot, sty).is_some()
                        {
                            let slots = self
                                .agg_var_slots
                                .get(&target)
                                .copied()
                                .unwrap_or_else(|| self.agg_type_slots(sty));
                            if self
                                .drop_tracker
                                .find_entries_in_range(target, bslot, bslot.saturating_add(slots))
                                .is_empty()
                            {
                                self.register_var_drops_with_flags(target, bslot, sty);
                            }
                        }
                    }
                }
                StmtView::FieldAssign { base, field, value } => {
                    last = self.lower_field_assign_stmt(base, field, value);
                }
                StmtView::PathFieldAssign { target_expr, value } => {
                    last = self.lower_path_field_assign_stmt(target_expr, value);
                }
                StmtView::IndexAssign { base, index, value } => {
                    last = self.lower_index_assign_stmt(base, index, value);
                }
                StmtView::Move { source, dest } => {
                    if let Some(map) = shadowed_syms.as_deref_mut() {
                        self.record_shadowed_sym(dest, map);
                    }
                    let moved_borrowed_fields: Vec<(u16, TypeId)> = self
                        .borrowed_struct_fields
                        .iter()
                        .filter_map(|&(s, off, ty)| if s == source { Some((off, ty)) } else { None })
                        .collect();
                    self.borrowed_struct_fields.retain(|&(s, _, _)| s != dest);
                    for (off, ty) in moved_borrowed_fields {
                        self.borrowed_struct_fields.insert((dest, off, ty));
                    }
                    if let Some((src_ptr, bare_ty)) = self.mut_ptr_vars.get(&source).copied() {
                        let dst_ptr = self.alloc_agg(2);
                        last = self.copy_agg_slots(src_ptr, dst_ptr, 2);
                        self.mut_ptr_vars.insert(dest, (dst_ptr, bare_ty));
                        self.agg_vars.remove(&dest);
                        self.agg_var_slots.remove(&dest);
                        self.enum_payload_tys.remove(&dest);
                        self.ref_agg_vars.remove(&dest);
                        self.dyn_slice_vars.remove(&dest);
                        self.ptr_origins.remove(&dest);
                        self.var_regs.remove(&dest);
                        self.scalar_addr_slots.remove(&dest);
                    } else if let Some((src_base, sty)) = self.agg_vars.get(&source).copied() {
                        self.mut_ptr_vars.remove(&dest);
                        self.scalar_addr_slots.remove(&dest);
                        let src_slots = self
                            .agg_var_slots
                            .get(&source)
                            .copied()
                            .unwrap_or_else(|| self.agg_type_slots(sty));
                        if self.ref_agg_vars.contains(&source) {
                            self.agg_vars.insert(dest, (src_base, sty));
                            self.agg_var_slots.insert(dest, src_slots);
                            if let Some(pty) = self.enum_payload_tys.get(&source).copied() {
                                self.enum_payload_tys.insert(dest, pty);
                            } else {
                                self.enum_payload_tys.remove(&dest);
                            }
                            self.ref_agg_vars.insert(dest);
                            if self.dyn_slice_vars.contains(&source) {
                                self.dyn_slice_vars.insert(dest);
                            } else {
                                self.dyn_slice_vars.remove(&dest);
                            }
                            self.var_regs.remove(&dest);
                            self.ptr_origins.remove(&dest);
                        } else {
                            let dst_base = self.alloc_agg(src_slots);
                            last = self.copy_agg_slots(src_base, dst_base, src_slots);
                            let moved_pty = self.enum_payload_tys.get(&source).copied();
                            self.mark_sym_moved_and_zero(source, src_base, sty);
                            self.agg_vars.insert(dest, (dst_base, sty));
                            self.agg_var_slots.insert(dest, src_slots);
                            if let Some(pty) = moved_pty {
                                self.enum_payload_tys.insert(dest, pty);
                            } else {
                                self.enum_payload_tys.remove(&dest);
                            }
                            self.ref_agg_vars.remove(&dest);
                            if self.dyn_slice_vars.contains(&source) {
                                self.dyn_slice_vars.insert(dest);
                            } else {
                                self.dyn_slice_vars.remove(&dest);
                            }
                            self.var_regs.remove(&dest);
                            self.ptr_origins.remove(&dest);
                            self.var_scope_depths
                                .insert(dest, self.drop_tracker.depth().saturating_sub(1));
                            self.register_var_drops_with_flags(dest, dst_base, sty);
                        }
                    } else {
                        let src_ty = self.var_tys.get(&source).copied().unwrap_or(TypeId::I32);
                        let sr = if let Some(sslot) = self.scalar_addr_slots.get(&source).copied() {
                            self.emit_scalar_stack_load(sslot, 0, false, src_ty)
                        } else {
                            self.var_regs.get(&source).copied().unwrap_or(0)
                        };
                        self.agg_vars.remove(&dest);
                        self.agg_var_slots.remove(&dest);
                        self.enum_payload_tys.remove(&dest);
                        self.ref_agg_vars.remove(&dest);
                        self.dyn_slice_vars.remove(&dest);
                        self.ptr_origins.remove(&dest);
                        self.mut_ptr_vars.remove(&dest);
                        self.var_tys.insert(dest, src_ty);
                        let is_multi_scalar =
                            src_ty.strip_ref().is_float() || src_ty.strip_ref().is_64bit_int();
                        if self.addr_taken_scalars.contains(&dest)
                            || (is_multi_scalar && self.reassigned_vars.contains(&dest))
                        {
                            let slots = self.scalar_slot_count(src_ty);
                            let sslot = self.alloc_agg(slots);
                            self.emit_scalar_stack_store(sslot, 0, false, sr, src_ty);
                            self.var_regs.remove(&dest);
                            self.scalar_addr_slots.insert(dest, sslot);
                            last = sr;
                        } else if is_multi_scalar {
                            self.scalar_addr_slots.remove(&dest);
                            self.var_regs.insert(dest, sr);
                            last = sr;
                        } else {
                            self.scalar_addr_slots.remove(&dest);
                            let dr = self.alloc_reg();
                            self.insts.push(MirInst::MoveReg { dst: dr, src: sr });
                            self.var_regs.insert(dest, dr);
                            last = dr;
                        }
                    }
                }
                StmtView::DerefAssign { target, value } => {
                    last = self.lower_deref_assign_stmt(target, value);
                }
                StmtView::Print { value, newline } => {
                    last = self.lower_print_value(value, newline);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let lh = self.alloc_label();
                    let lx = self.alloc_label();
                    self.insts.push(MirInst::Label(lh));
                    let cr = self.lower_expr(cond);
                    self.flush_top_stmt_temp_drops();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: lx,
                    });
                    let loop_drop_depth = self.drop_tracker.depth();
                    self.loop_stack.push((lh, lx, loop_drop_depth));
                    last = self.lower_stmts(body_start as usize, body_len as usize);
                    self.loop_stack.pop();
                    self.insts.push(MirInst::Jump(lh));
                    self.insts.push(MirInst::Label(lx));
                }
                StmtView::Break => {
                    if let Some(&(_, lx, ldepth)) = self.loop_stack.last() {
                        self.emit_drops_from(ldepth);
                        self.insts.push(MirInst::Jump(lx));
                    }
                }
                StmtView::Continue => {
                    if let Some(&(lh, _, ldepth)) = self.loop_stack.last() {
                        self.emit_drops_from(ldepth);
                        self.insts.push(MirInst::Jump(lh));
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    let le = self.alloc_label();
                    let ld = self.alloc_label();
                    let cr = self.lower_expr(cond);
                    self.flush_top_stmt_temp_drops();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: if else_len > 0 { le } else { ld },
                    });
                    let snap_before = self.drop_tracker.clone();
                    let then_r = self.lower_stmts(then_start as usize, then_len as usize);
                    let snap_after_then = self.drop_tracker.clone();
                    let snap_after_else = if else_len > 0 {
                        let merge_r = self.alloc_reg();
                        self.insts.push(MirInst::MoveReg {
                            dst: merge_r,
                            src: then_r,
                        });
                        self.insts.push(MirInst::Jump(ld));
                        self.insts.push(MirInst::Label(le));
                        self.drop_tracker = snap_before.clone();
                        let else_r = self.lower_stmts(
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        );
                        self.insts.push(MirInst::MoveReg {
                            dst: merge_r,
                            src: else_r,
                        });
                        last = merge_r;
                        self.drop_tracker.clone()
                    } else {
                        last = then_r;
                        snap_before.clone()
                    };
                    self.drop_tracker = DropScopeTracker::reconcile_branch(
                        snap_before,
                        snap_after_then,
                        snap_after_else,
                    );
                    self.insts.push(MirInst::Label(ld));
                }
                StmtView::Return(e) => {
                    let ret_var_sym = match self.table.pod.expr_node(e).map(|(v, _)| v) {
                        Some(ExprView::Var(s))
                            if !self.ref_agg_vars.contains(&s)
                                && !self.dyn_slice_vars.contains(&s)
                                && !self
                                    .agg_vars
                                    .get(&s)
                                    .is_some_and(|&(_, sty)| self.is_expr_var_copy_mir(s, sty)) =>
                        {
                            Some(s)
                        }
                        _ => None,
                    };
                    if let Some(&inline_target) = self.inline_ret_stack.last() {
                        let mut moved_ret_sym = None;
                        if let Some((dest_base, dest_ty)) = inline_target.dest_agg {
                            last = self.lower_owned_agg_into_slots(e, dest_base, dest_ty);
                            if let Some(rsym) = ret_var_sym {
                                if self.agg_vars.contains_key(&rsym) {
                                    moved_ret_sym = Some(rsym);
                                }
                            }
                        } else if let Some((fslot, is_f64)) = inline_target.float_ret {
                            let r = self.lower_expr(e);
                            self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                                base_slot: fslot,
                                index_reg: 0,
                                has_index: false,
                                src: r,
                                is_f64,
                            }));
                            last = r;
                        } else {
                            let r = self.lower_expr(e);
                            self.insts.push(MirInst::MoveReg {
                                dst: inline_target.ret_reg,
                                src: r,
                            });
                            last = inline_target.ret_reg;
                        }
                        self.emit_drops_from_excluding(0, moved_ret_sym);
                        self.insts.push(MirInst::Jump(inline_target.exit_label));
                    } else if self.async_ctx.is_some() {
                        last = self.emit_async_ready_return(e, false);
                    } else if let Some((ety, eslots)) =
                        if self.is_main_fn { self.infer_expr_agg_info(e) } else { None }
                    {
                        let tmp = self.alloc_agg(eslots.max(2));
                        let owned = self.expr_owns_temp_agg(e);
                        let _ = self.lower_temp_agg_with_ownership(e, tmp, ety, owned);
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: tmp,
                            index_reg: 0,
                            has_index: false,
                        });
                        let err_is_agg = match ety.classify() {
                            TypeKind::Enum(eidx) => self
                                .table
                                .enums
                                .get(eidx)
                                .and_then(|ed| {
                                    ed.variants
                                        .iter()
                                        .find(|v| v.discriminant == 0)
                                        .and_then(|v| v.payload_types.first().copied())
                                })
                                .map(|t| self.is_agg_ty(t))
                                .unwrap_or(false),
                            _ => false,
                        };
                        let err_v = self.alloc_reg();
                        if err_is_agg {
                            self.insts.push(MirInst::LoadImm { dst: err_v, imm: 1 });
                        } else {
                            self.insts.push(MirInst::StackLoad {
                                dst: err_v,
                                base_slot: tmp + 1,
                                index_reg: 0,
                                has_index: false,
                            });
                        }
                        if self.expr_owns_temp_agg(e) {
                            if let Some(res) = self.drop_resource_for_ty(tmp, ety) {
                                self.emit_drop_resource(res, 0);
                            }
                        }
                        self.emit_drops_from(0);
                        self.emit_mut_ref_param_writebacks();
                        last = self.emit_rt(RtEmitOp::MainResultBranch { tag_r, err_v });
                    } else if let Some(r) = self.emit_sret_return_expr(e, false) {
                        last = r;
                    } else {
                        let r = self.lower_expr(e);
                        self.emit_drops_from(0);
                        self.emit_mut_ref_param_writebacks();
                        self.insts.push(MirInst::Ret { src: r });
                        last = r;
                    }
                }
                StmtView::Expr(e) => {
                    let skip_agg_wrap = matches!(
                        self.table.pod.expr_node(e).map(|(v, _)| v),
                        Some(ExprView::Call { callee, .. })
                            if matches!(
                                self.table.symbols.resolve(callee),
                                "HashMap::insert"
                                    | "HashMap::get"
                                    | "HashMap::remove"
                                    | "Vec::pop"
                            )
                    );
                    if !skip_agg_wrap {
                        if let Some((agg_ty, slots)) = self.infer_d5_or_base_agg_info(e) {
                            let tmp = self.alloc_agg(slots);
                            let owned = self.expr_owns_temp_agg(e);
                            last = self.lower_temp_agg_with_ownership(e, tmp, agg_ty, owned);
                            if owned {
                                if let Some(res) = self.drop_resource_for_ty(tmp, agg_ty) {
                                    self.emit_drop_resource(res, 0);
                                } else if let Some(pty) = self.infer_init_enum_payload_ty(e) {
                                    if self.drop_resource_for_ty(tmp + 1, pty).is_some() {
                                        self.emit_drop_resource(
                                            DropResource::OptionPayload {
                                                tag_slot: tmp,
                                                payload_ty: pty,
                                            },
                                            0,
                                        );
                                    }
                                }
                            }
                        } else {
                            last = self.lower_expr(e);
                        }
                    } else {
                        last = self.lower_expr(e);
                    }
                }
                StmtView::RawDerefAssign { ptr_expr, value } => {
                    last = self.lower_raw_deref_lvalue_assign(ptr_expr, value);
                }
                StmtView::LetElse(meta_idx) => {
                    last = self.lower_let_else_stmt(meta_idx, shadowed_syms.as_deref_mut());
                }
            }
            if matches!(stmt, StmtView::Return(_)) {
                if let Some(top) = self.stmt_temp_drop_frames.last_mut() {
                    top.clear();
                }
            } else {
                let defer_for_print_seq = if idx + 1 < start + len {
                    if let Some((next_stmt, next_sp)) =
                        self.table.pod.stmt_node(StmtId((idx + 1) as u32))
                    {
                        let cur_is_fmt_let = matches!(stmt, StmtView::Let { name, .. }
                            if self.table.symbols.resolve(name).starts_with("__fmt_arg_"));
                        let cur_is_cont_print =
                            matches!(stmt, StmtView::Print { newline: false, .. });
                        let next_is_fmt_or_print = matches!(next_stmt, StmtView::Print { .. })
                            || matches!(next_stmt, StmtView::Let { name, .. }
                                if self.table.symbols.resolve(name).starts_with("__fmt_arg_"));
                        let next_is_print = matches!(next_stmt, StmtView::Print { .. });
                        next_sp == cur_sp
                            && ((cur_is_fmt_let && next_is_fmt_or_print)
                                || (cur_is_cont_print && next_is_print))
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !defer_for_print_seq {
                    self.flush_top_stmt_temp_drops();
                }
            }
            self.recycle_dead_temp_regs(last);
        }
        last
    }

}
