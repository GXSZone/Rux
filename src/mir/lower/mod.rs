//! Per-function AST-to-MIR lowering pass (`FnLowerer` and `MirLowerer`).

mod agg;
mod builtin;
mod drop_emit;
mod lvalue;
mod match_expr;
mod sret;
mod sys_bridge;

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, OptLevel, StmtId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    build_import_aliases, call_exprs_pass_agg, collect_promoted_dyn_str_vars,
    collect_pure_lit_slice_vars, expr_has_borrow_root, fn_effective_return_ty, fn_uses_str_sret,
    is_str_like_ty, resolve_nested_agg_slot, resolve_struct_field_layout,
};
use super::drop_lower::{
    collect_addr_taken_scalar_vars, collect_escaping_mut_params, collect_reassigned_vars,
    DropScopeTracker,
};
use super::fn_ctx::{ElemBorrowOrigin, FnLowerer, PtrOrigin};
use super::ir::{MirFunction, MirInst, MirVecOp};
use self::lvalue::strip_mut_ref_target;
use super::opt::{MirOptStats, MirOptimizer};
use super::vec_str::MirEmitView;
use std::collections::{HashMap, HashSet};

pub(super) struct SavedSymBinding {
    var_reg: Option<u16>,
    agg_var: Option<(u16, TypeId)>,
    agg_var_slots: Option<u16>,
    enum_payload_ty: Option<TypeId>,
    is_ref_agg: bool,
    borrowed_fields: Vec<(u16, TypeId)>,
    elem_borrow_origin: Option<ElemBorrowOrigin>,
    mut_ptr_var: Option<(u16, TypeId)>,
    scalar_addr_slot: Option<u16>,
    is_slice_var: bool,
    is_dyn_slice: bool,
    ptr_origin: Option<PtrOrigin>,
    var_scope_depth: Option<usize>,
}

pub(super) fn compile_fn(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    module_prefix: Option<&str>,
    func: &FunctionDef,
    concrete_ty: TypeId,
    opt: OptLevel,
    allow_byte_slice_handle: bool,
) -> MirFunction {
    FnLowerer::compile(
        table,
        all_modules,
        module_prefix,
        func,
        concrete_ty,
        opt,
        allow_byte_slice_handle,
    )
}

impl<'a> FnLowerer<'a> {
    fn compile(
        table: &'a AstTable,
        all_modules: &'a [(String, AstTable)],
        module_prefix: Option<&'a str>,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
        allow_byte_slice_handle: bool,
    ) -> MirFunction {
        let base_name = table.symbols.resolve(func.name);
        let is_main_fn = module_prefix.is_none() && base_name == "main";
        let prefixed = match module_prefix {
            Some(pfx) if !pfx.is_empty() => format!("{}::{}", pfx, base_name),
            _ => base_name.to_string(),
        };
        let mono_suffix = match concrete_ty.classify() {
            TypeKind::Primitive(lbl) => lbl,
            TypeKind::Struct(_) => "struct",
            TypeKind::Enum(_) => "enum",
            TypeKind::ArrayI32(_) | TypeKind::Array(_, _) => "array",
            TypeKind::Vec(_) => "vec",
            TypeKind::Map(_, _) => "map",
        };
        let symbol_name = if func.is_generic {
            format!("{}$mono_{}", prefixed, mono_suffix)
        } else {
            prefixed
        };

        let promoted_dyn_str_vars = collect_promoted_dyn_str_vars(
            table,
            all_modules,
            &func.params,
            &HashSet::new(),
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let pure_lit_candidates = collect_pure_lit_slice_vars(
            table,
            &promoted_dyn_str_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let (pure_lit_slice_vars, static_only_slice_vars) = if allow_byte_slice_handle {
            (pure_lit_candidates, HashSet::new())
        } else {
            (HashSet::new(), pure_lit_candidates)
        };
        let addr_taken_scalars = collect_addr_taken_scalar_vars(
            table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let escaping_mut_params = collect_escaping_mut_params(table, func);
        let reassigned_vars = collect_reassigned_vars(
            table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let mut low = Self {
            table,
            all_modules,
            module_prefix,
            is_main_fn,
            import_aliases: build_import_aliases(table),
            var_regs: HashMap::new(),
            var_tys: HashMap::new(),
            agg_vars: HashMap::new(),
            agg_var_slots: HashMap::new(),
            enum_payload_tys: HashMap::new(),
            ref_agg_vars: HashSet::new(),
            borrowed_struct_fields: HashSet::new(),
            elem_borrow_depth: 0,
            elem_borrow_origins: HashMap::new(),
            mut_ptr_vars: HashMap::new(),
            addr_taken_scalars,
            scalar_addr_slots: HashMap::new(),
            escaping_mut_params,
            reassigned_vars,
            slice_vars: HashSet::new(),
            pure_lit_slice_vars,
            static_only_slice_vars,
            dyn_slice_vars: HashSet::new(),
            promoted_dyn_str_vars,
            allow_byte_slice_handle,
            own_agg_dest: false,
            sret_target: None,
            ptr_origins: HashMap::new(),
            mut_ref_param_writebacks: Vec::new(),
            shadowed_regs: Vec::new(),
            strings: Vec::new(),
            callees: Vec::new(),
            loop_stack: Vec::new(),
            drop_tracker: DropScopeTracker::default(),
            var_scope_depths: HashMap::new(),
            var_drop_flags: HashMap::new(),
            active_drop_slots: HashSet::new(),
            stmt_temp_drop_frames: vec![Vec::new()],
            inline_ret_stack: Vec::new(),
            next_reg: 0,
            reg_floor: 0,
            next_agg: 0,
            peak_agg: 0,
            next_lbl: 0,
            insts: Vec::with_capacity(func.stmt_len as usize * 4 + 8),
            eval_expr_cb: Self::lower_expr,
            eval_agg_cb: Self::lower_agg_into_slots,
            eval_stmts_cb: Self::lower_stmts_inner,
            emit_drop_cb: Self::emit_drop_resource,
            inline_drop_cb: Self::lower_inline_with_bound_params,
        };

        low.drop_tracker.push_frame();
        low.bind_fn_params_on_entry(func);
        low.emit_sret_entry_load(func);
        let tail_expr_opt = if low.sret_target.is_some() && func.stmt_len > 0 {
            match table
                .pod
                .stmt_node(StmtId(func.stmt_start + func.stmt_len as u32 - 1))
            {
                Some((StmtView::Expr(tail_e), _)) => Some(tail_e),
                _ => None,
            }
        } else {
            None
        };
        let ret_reg = if let Some(tail_e) = tail_expr_opt {
            let _ = low.lower_stmts_inner(
                func.stmt_start as usize,
                (func.stmt_len as usize).saturating_sub(1),
                false,
            );
            let mut r = 0u16;
            if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
                if let Some(sret_r) = low.emit_sret_return_expr(tail_e, true) {
                    r = sret_r;
                }
            }
            r
        } else {
            low.lower_stmts_inner(func.stmt_start as usize, func.stmt_len as usize, false)
        };
        low.flush_top_stmt_temp_drops();
        low.pop_drops();
        if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
            if tail_expr_opt.is_none() {
                low.emit_sret_fallback_zero();
            }
            low.emit_mut_ref_param_writebacks();
            if func.return_ty == TypeId::UNIT {
                let z = low.alloc_reg();
                low.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                low.insts.push(MirInst::Ret { src: z });
            } else {
                low.insts.push(MirInst::Ret { src: ret_reg });
            }
        }

        let raw_len = low.insts.len();
        let (insts, opt_stats) = match opt {
            OptLevel::O0 => (
                low.insts,
                MirOptStats {
                    raw_inst_count: raw_len,
                    opt_inst_count: raw_len,
                    ..Default::default()
                },
            ),
            OptLevel::O2 => MirOptimizer::optimize(&low.insts),
        };

        MirFunction {
            name_sym: func.name,
            symbol_name,
            agg_slots: low.peak_agg.max(low.next_agg as usize),
            strings: low.strings,
            callees: low.callees,
            insts,
            opt_stats,
        }
    }

    pub(super) fn record_shadowed_sym(
        &mut self,
        name: SymbolId,
        shadowed_syms: &mut HashMap<SymbolId, SavedSymBinding>,
    ) {
        if let std::collections::hash_map::Entry::Vacant(e) = shadowed_syms.entry(name) {
            let borrowed_fields: Vec<(u16, TypeId)> = self
                .borrowed_struct_fields
                .iter()
                .filter_map(|&(s, off, ty)| if s == name { Some((off, ty)) } else { None })
                .collect();
            let prev = SavedSymBinding {
                var_reg: self.var_regs.get(&name).copied(),
                agg_var: self.agg_vars.get(&name).copied(),
                agg_var_slots: self.agg_var_slots.get(&name).copied(),
                enum_payload_ty: self.enum_payload_tys.get(&name).copied(),
                is_ref_agg: self.ref_agg_vars.contains(&name),
                borrowed_fields,
                elem_borrow_origin: self.elem_borrow_origins.get(&name).cloned(),
                mut_ptr_var: self.mut_ptr_vars.get(&name).copied(),
                scalar_addr_slot: self.scalar_addr_slots.get(&name).copied(),
                is_slice_var: self.slice_vars.contains(&name),
                is_dyn_slice: self.dyn_slice_vars.contains(&name),
                ptr_origin: self.ptr_origins.get(&name).copied(),
                var_scope_depth: self.var_scope_depths.get(&name).copied(),
            };
            if let Some(r) = prev.var_reg {
                self.shadowed_regs.push(r);
            }
            if let Some(ref orig) = prev.elem_borrow_origin {
                for hop in &orig.hops {
                    self.shadowed_regs.push(hop.index_reg);
                }
            }
            e.insert(prev);
        }
    }

    pub(super) fn restore_shadowed_syms(
        &mut self,
        shadowed_syms: HashMap<SymbolId, SavedSymBinding>,
        saved_shadowed_regs_len: usize,
    ) {
        for (sym, saved) in shadowed_syms {
            if let Some(r) = saved.var_reg {
                self.var_regs.insert(sym, r);
            } else {
                self.var_regs.remove(&sym);
            }
            if let Some(agg) = saved.agg_var {
                self.agg_vars.insert(sym, agg);
            } else {
                self.agg_vars.remove(&sym);
            }
            if let Some(slots) = saved.agg_var_slots {
                self.agg_var_slots.insert(sym, slots);
            } else {
                self.agg_var_slots.remove(&sym);
            }
            if let Some(pty) = saved.enum_payload_ty {
                self.enum_payload_tys.insert(sym, pty);
            } else {
                self.enum_payload_tys.remove(&sym);
            }
            if saved.is_ref_agg {
                self.ref_agg_vars.insert(sym);
            } else {
                self.ref_agg_vars.remove(&sym);
            }
            self.borrowed_struct_fields.retain(|&(s, _, _)| s != sym);
            for (off, ty) in saved.borrowed_fields {
                self.borrowed_struct_fields.insert((sym, off, ty));
            }
            if let Some(orig) = saved.elem_borrow_origin {
                self.elem_borrow_origins.insert(sym, orig);
            } else {
                self.elem_borrow_origins.remove(&sym);
            }
            if let Some(mp) = saved.mut_ptr_var {
                self.mut_ptr_vars.insert(sym, mp);
            } else {
                self.mut_ptr_vars.remove(&sym);
            }
            if let Some(ss) = saved.scalar_addr_slot {
                self.scalar_addr_slots.insert(sym, ss);
            } else {
                self.scalar_addr_slots.remove(&sym);
            }
            if saved.is_slice_var {
                self.slice_vars.insert(sym);
            } else {
                self.slice_vars.remove(&sym);
            }
            if saved.is_dyn_slice {
                self.dyn_slice_vars.insert(sym);
            } else {
                self.dyn_slice_vars.remove(&sym);
            }
            if let Some(po) = saved.ptr_origin {
                self.ptr_origins.insert(sym, po);
            } else {
                self.ptr_origins.remove(&sym);
            }
            if let Some(sd) = saved.var_scope_depth {
                self.var_scope_depths.insert(sym, sd);
            } else {
                self.var_scope_depths.remove(&sym);
            }
        }
        self.shadowed_regs.truncate(saved_shadowed_regs_len);
    }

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
                                    self.expr_yields_mut_ptr(init, 0).or_else(|| {
                                        (ty.borrow_kind() == Some(BorrowKind::Mutable))
                                            .then(|| strip_mut_ref_target(ty))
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
                                        self.infer_expr_agg_info(init)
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
                                        let is_borrowed = !is_dyn_slice
                                            && (agg_ty.borrow_kind() == Some(BorrowKind::Shared)
                                                || ty.borrow_kind() == Some(BorrowKind::Shared)
                                                || self.infer_expr_is_borrowed_agg(init));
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
                                            if let Some(pty) = self.infer_init_enum_payload_ty(init) {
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
                                        if self.addr_taken_scalars.contains(&name) {
                                            let sslot = self.alloc_agg(1);
                                            self.insts.push(MirInst::StackStore {
                                                base_slot: sslot,
                                                index_reg: 0,
                                                has_index: false,
                                                src: ir,
                                            });
                                            self.var_regs.remove(&name);
                                            self.scalar_addr_slots.insert(name, sslot);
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
                        let sr = if let Some(sslot) = self.scalar_addr_slots.get(&source).copied() {
                            let r = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: r,
                                base_slot: sslot,
                                index_reg: 0,
                                has_index: false,
                            });
                            r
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
                        if self.addr_taken_scalars.contains(&dest) {
                            let sslot = self.alloc_agg(1);
                            self.insts.push(MirInst::StackStore {
                                base_slot: sslot,
                                index_reg: 0,
                                has_index: false,
                                src: sr,
                            });
                            self.var_regs.remove(&dest);
                            self.scalar_addr_slots.insert(dest, sslot);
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
                    last = self.lower_stmts(then_start as usize, then_len as usize);
                    let snap_after_then = self.drop_tracker.clone();
                    let snap_after_else = if else_len > 0 {
                        self.insts.push(MirInst::Jump(ld));
                        self.insts.push(MirInst::Label(le));
                        self.drop_tracker = snap_before.clone();
                        last = self.lower_stmts(
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        );
                        self.drop_tracker.clone()
                    } else {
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
                        last = MirEmitView {
                            insts: &mut self.insts,
                            next_reg: &mut self.next_reg,
                            next_lbl: &mut self.next_lbl,
                        }
                        .emit_main_result_branch(tag_r, err_v);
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
                        if let Some((agg_ty, slots)) = self.infer_expr_agg_info(e) {
                            let tmp = self.alloc_agg(slots);
                            let owned = self.expr_owns_temp_agg(e);
                            last = self.lower_temp_agg_with_ownership(e, tmp, agg_ty, owned);
                            if owned {
                                if let Some(res) = self.drop_resource_for_ty(tmp, agg_ty) {
                                    self.emit_drop_resource(res, 0);
                                } else if let Some(pty) = self.infer_init_enum_payload_ty(e) {
                                    if self.drop_resource_for_ty(tmp + 1, pty).is_some() {
                                        self.emit_drop_resource(
                                            super::drop_lower::DropResource::OptionPayload {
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

    pub(super) fn lower_expr(&mut self, expr_id: ExprId) -> u16 {
        let Some((expr, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match expr {
            ExprView::IntLit(v) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: v });
                d
            }
            ExprView::BoolLit(b) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: i32::from(b),
                });
                d
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: d,
                    str_idx: sidx,
                });
                d
            }
            ExprView::SliceLen(inner) => {
                if let Some((bslot, bty)) = self.eval_temp_agg_borrowed_slot_arr(inner) {
                    if is_str_like_ty(bty) || matches!(bty.classify(), TypeKind::Vec(_)) {
                        let d = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: d,
                            base_slot: bslot + 2,
                            index_reg: 0,
                            has_index: false,
                        });
                        return d;
                    }
                    if let TypeKind::ArrayI32(n) | TypeKind::Array(_, n) = bty.classify() {
                        let d = self.alloc_reg();
                        self.insts.push(MirInst::LoadImm {
                            dst: d,
                            imm: n as i32,
                        });
                        return d;
                    }
                }
                let s = self.lower_expr(inner);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLen { dst: d, src: s });
                d
            }
            ExprView::SliceIndex { base, index } => {
                let ir = self.lower_expr(index);
                if let Some((bslot, bty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
                    let d = self.alloc_reg();
                    if let TypeKind::Vec(elem) = bty.classify() {
                        if elem == TypeId::U8 {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                                dst: d,
                                base_slot: bslot,
                                index_reg: ir,
                            }));
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::Get {
                                dst: d,
                                base_slot: bslot,
                                index_reg: ir,
                            }));
                        }
                        return d;
                    }
                    if matches!(bty.classify(), TypeKind::ArrayI32(_) | TypeKind::Array(_, _)) {
                        self.insts.push(MirInst::StackLoad {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                            has_index: true,
                        });
                        return d;
                    }
                    if is_str_like_ty(bty) {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                        return d;
                    }
                    let sr = self.lower_expr(base);
                    self.insts.push(MirInst::SliceLoadByte {
                        dst: d,
                        slice: sr,
                        index: ir,
                    });
                    return d;
                }
                let sr = self.lower_expr(base);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLoadByte {
                    dst: d,
                    slice: sr,
                    index: ir,
                });
                d
            }
            ExprView::SubSlice { base, start, end } => self.lower_subslice_expr(base, start, end),
            ExprView::Try(inner) => self.lower_try_expr(inner),
            ExprView::EnumInit {
                enum_name, variant, ..
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: discr,
                });
                d
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match(scrutinee, arm_start, arm_count),
            ExprView::Var(s) => {
                if let Some(sslot) = self.scalar_addr_slots.get(&s).copied() {
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: sslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    d
                } else {
                    self.var_regs.get(&s).copied().unwrap_or(0)
                }
            }
            ExprView::Borrow { target: s, .. } => {
                self.var_regs.get(&s).copied().unwrap_or(0)
            }
            ExprView::BorrowField { base, field, .. } => {
                if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                    let fslot = self.resolve_field_slot(sty, field);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + fslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    d
                } else {
                    0
                }
            }
            ExprView::Deref(t) => {
                if let Some(d) = self.lower_indirect_scalar_deref(t) {
                    return d;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(t) {
                    match self.ptr_origins.get(&sym).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: d,
                                base_slot: slot,
                                index_reg: 0,
                                has_index: false,
                            });
                            return d;
                        }
                        Some(PtrOrigin::VReg(r)) => return r,
                        None => {}
                    }
                }
                self.lower_expr(t)
            }
            ExprView::FieldAccess { base, field } => {
                if let Some(d) = self.lower_indirect_scalar_field(base, field) {
                    return d;
                }
                if let Some((bslot, sty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
                    let (fslot, _) =
                        resolve_struct_field_layout(self.table, self.all_modules, sty, field);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + fslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    return d;
                }
                self.lower_expr(base)
            }
            ExprView::ArrayIndex { base, index } => {
                if !self.agg_vars.contains_key(&base) {
                    if let Some(d) = self.lower_indirect_scalar_index(base, index) {
                        return d;
                    }
                }
                let ir = self.lower_expr(index);
                let (bslot, vec_elem) = self
                    .agg_vars
                    .get(&base)
                    .map(|&(s, ty)| match ty.classify() {
                        TypeKind::Vec(elem) => (s, Some(elem)),
                        _ => (s, None),
                    })
                    .unwrap_or((0, None));
                let d = self.alloc_reg();
                if let Some(elem) = vec_elem {
                    if elem == TypeId::U8 {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                    } else {
                        self.insts.push(MirInst::VecOp(MirVecOp::Get {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                    }
                } else {
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                        has_index: true,
                    });
                }
                d
            }
            ExprView::Cast { expr, ty } => self.lower_cast_expr(expr, ty),
            ExprView::Binary { op, lhs, rhs } => {
                let op = self.resolve_binop_unsigned(op, lhs, rhs);
                let lr = self.lower_expr(lhs);
                let rr = self.lower_expr(rhs);
                let d = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op,
                    dst: d,
                    lhs: lr,
                    rhs: rr,
                });
                d
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let callee_name = self.table.symbols.resolve(callee);
                if callee_name == "__elem_borrow" {
                    if let Some(&last_arg) = exprs.last() {
                        return self.lower_expr(last_arg);
                    }
                    return 0;
                }
                if callee_name == "Vec::push" && exprs.len() >= 2 {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    let inferred = self.infer_expr_agg_info(exprs[1]);
                    let eff_ty =
                        if elem_ty.is_explicit_ref()
                            || matches!(elem_ty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_))
                        {
                            elem_ty
                        } else if let Some((inf_ty, _)) = inferred {
                            inf_ty
                        } else {
                            elem_ty
                        };
                    let stride = self.vec_elem_stride(eff_ty);
                    if stride > 1 || self.is_agg_ty(eff_ty) {
                        let tmp = self.alloc_agg(stride);
                        if eff_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                            let _ = self.emit_store_mut_ptr(exprs[1], tmp);
                        } else {
                            let own_elem = !eff_ty.is_explicit_ref();
                            let _ = self.lower_temp_agg_with_ownership(exprs[1], tmp, eff_ty, own_elem);
                        }
                        self.insts.push(MirInst::VecOp(MirVecOp::PushSlots {
                            base_slot: bslot,
                            src_slot: tmp,
                            stride_slots: stride,
                        }));
                    } else {
                        let vr = self.lower_expr(exprs[1]);
                        if eff_ty == TypeId::U8 {
                            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                                base_slot: bslot,
                                byte_reg: vr,
                            }));
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::Push {
                                base_slot: bslot,
                                val_reg: vr,
                            }));
                        }
                    }
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if callee_name == "String::push_str" && exprs.len() >= 2 {
                    let (bslot, writeback) =
                        if let Some((slot, _, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            (slot, wb)
                        } else {
                            (self.resolve_vec_slot(exprs[0]), None)
                        };
                    if !self.append_str_arg_with_arr(bslot, exprs[1]) {
                        self.lower_string_push_str(bslot, exprs[1]);
                    }
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if callee_name == "String::push_byte" && exprs.len() >= 2 {
                    let (bslot, writeback) =
                        if let Some((slot, _, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            (slot, wb)
                        } else {
                            (self.resolve_vec_slot(exprs[0]), None)
                        };
                    let br = self.lower_expr(exprs[1]);
                    self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                        base_slot: bslot,
                        byte_reg: br,
                    }));
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if matches!(callee_name, "String::as_bytes" | "String::as_str") {
                    return 0;
                }
                if callee_name == "String::byte_at" && exprs.len() >= 2 {
                    let (bslot, tmp_agg) = self.resolve_or_eval_vec_slot(exprs[0]);
                    let ir = self.lower_expr(exprs[1]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                    }));
                    if let Some((tmp_ty, tmp_slot)) = tmp_agg {
                        if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                            self.emit_drop_resource(res, 0);
                        }
                    }
                    return d;
                }
                if matches!(callee_name, "Vec::len" | "String::len") && !exprs.is_empty() {
                    if let Some((_, bty)) = resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        exprs[0],
                    ) {
                        if let TypeKind::ArrayI32(n) | TypeKind::Array(_, n) = bty.classify() {
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::LoadImm {
                                dst: d,
                                imm: n as i32,
                            });
                            return d;
                        }
                    }
                    let (bslot, tmp_agg) = self.resolve_or_eval_vec_slot(exprs[0]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                    if let Some((tmp_ty, tmp_slot)) = tmp_agg {
                        if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                            self.emit_drop_resource(res, 0);
                        }
                    }
                    return d;
                }
                if matches!(callee_name, "Vec::clear" | "String::clear") && !exprs.is_empty() {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    if callee_name == "Vec::clear"
                        && self.drop_resource_for_ty(0, elem_ty).is_some()
                    {
                        let stride = self.vec_elem_stride(elem_ty);
                        self.emit_drop_vec_elements(bslot, elem_ty, stride, 0);
                    }
                    let z = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                        src: z,
                    });
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return z;
                }
                if callee_name == "Vec::pop" && !exprs.is_empty() {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    let stride = self.vec_elem_stride(elem_ty);
                    let tmp = self.alloc_agg(1 + stride);
                    self.lower_dyn_pop(bslot, tmp, stride);
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    if let Some(vres) = self.drop_resource_for_ty(tmp + 1, elem_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: tmp,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        self.emit_drop_resource(vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                    return 0;
                }
                if callee_name.starts_with("HashMap::") {
                    if let Some(r) = self.lower_hashmap_call(callee_name, &exprs, None) {
                        return r;
                    }
                }
                if let Some(sys_dst) = self.try_lower_sys_intrinsic(callee_name, &exprs) {
                    return sys_dst;
                }
                if let Some(arr_dst) = self.try_lower_str_builtin_with_arr(callee_name, &exprs, None)
                {
                    return arr_dst;
                }
                if let Some(builtin_dst) = self.try_lower_builtin_call(callee_name, &exprs, None) {
                    return builtin_dst;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(callee) {
                        let eff_ret = fn_effective_return_ty(ctable, f);
                        let inline_agg_ret = if eff_ret == TypeId::MUT_REF_I32 {
                            Some((TypeId::MUT_REF_I32, 2))
                        } else {
                            self.map_callee_agg_type(ctable, eff_ret).or_else(|| {
                                if fn_uses_str_sret(ctable, self.all_modules, f) {
                                    Some((TypeId::STR, 4))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((ret_ty, ret_slots)) = inline_agg_ret {
                            let tmp = self.alloc_agg(ret_slots);
                            let r = self.lower_inline_fn_call(
                                ctable,
                                cprefix,
                                f,
                                &exprs,
                                Some((tmp, ret_ty)),
                            );
                            self.push_stmt_temp_drop(tmp, ret_ty, None);
                            return r;
                        }
                        let needs_agg_inline = f.receiver_struct.is_some()
                            || f.params.iter().any(|&(_, pty)| {
                                self.map_callee_agg_type(ctable, pty).is_some()
                                    || self.is_agg_ty(pty)
                                    || pty == TypeId::MUT_REF_I32
                            })
                            || call_exprs_pass_agg(
                                self.table,
                                self.all_modules,
                                &self.agg_vars,
                                &exprs,
                            )
                            || exprs
                                .iter()
                                .any(|&eid| self.infer_expr_agg_info(eid).is_some());
                        if needs_agg_inline {
                            return self.lower_inline_fn_call(ctable, cprefix, f, &exprs, None);
                        }
                    }
                }
                return self.lower_noninline_call(callee_name, callee, &exprs, None);
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let saved_shadowed_regs_len = self.shadowed_regs.len();
                let mut shadowed_syms = HashMap::new();
                self.drop_tracker.push_frame();
                self.stmt_temp_drop_frames.push(Vec::new());
                let mut last = self.lower_stmts_inner_tracked(
                    stmt_start as usize,
                    stmt_len as usize,
                    Some(&mut shadowed_syms),
                );
                if tail != ExprId::NONE {
                    last = self.lower_expr(tail);
                }
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.pop_drops();
                self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
                last
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let d = self.alloc_reg();
                let le = self.alloc_label();
                let ld = self.alloc_label();
                self.stmt_temp_drop_frames.push(Vec::new());
                let cr = self.lower_expr(cond);
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let snap_before = self.drop_tracker.clone();
                let tr = self.lower_expr(then_expr);
                self.insts.push(MirInst::MoveReg { dst: d, src: tr });
                let snap_after_then = self.drop_tracker.clone();
                let snap_after_else = if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.drop_tracker = snap_before.clone();
                    let er = self.lower_expr(else_expr);
                    self.insts.push(MirInst::MoveReg { dst: d, src: er });
                    self.drop_tracker.clone()
                } else {
                    snap_before.clone()
                };
                self.drop_tracker =
                    DropScopeTracker::reconcile_branch(snap_before, snap_after_then, snap_after_else);
                self.insts.push(MirInst::Label(ld));
                d
            }
            _ => 0,
        }
    }
}
