//! Pattern-match and `?` error-propagation MIR lowering methods for [`super::fn_ctx::FnLowerer`].

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{is_str_like_ty, resolve_nested_agg_slot, strip_mut_ref_target};
use super::super::b2_meta::resolve_arm_discriminant as help_resolve_arm_disc;
use super::super::drop_lower::{emit_set_drop_flag, DropResource, DropScopeTracker};
use super::super::fn_ctx::{FnLowerer, PtrOrigin};
use super::super::ir::{MirFloatOp, MirInst, MirPtrOp};

struct SavedArmBind {
    sym: SymbolId,
    var_reg: Option<u16>,
    var_ty: Option<TypeId>,
    agg_var: Option<(u16, TypeId)>,
    agg_var_slots: Option<u16>,
    enum_payload_ty: Option<TypeId>,
    is_ref_agg: bool,
    ptr_origin: Option<PtrOrigin>,
    mut_ptr_var: Option<(u16, TypeId)>,
    var_scope_depth: Option<usize>,
    is_slice_var: bool,
    is_dyn_slice: bool,
}

impl<'a> FnLowerer<'a> {
    fn emit_drop_temp_enum_slot(
        &mut self,
        bslot: u16,
        sty: TypeId,
        fallback_pty: Option<TypeId>,
    ) {
        if let Some(res) = self.drop_resource_for_ty(bslot, sty) {
            self.emit_drop_resource(res, 0);
        } else if let Some(fpty) = fallback_pty {
            if self.drop_resource_for_ty(bslot + 1, fpty).is_some() {
                self.emit_drop_resource(
                    DropResource::OptionPayload {
                        tag_slot: bslot,
                        payload_ty: fpty,
                    },
                    0,
                );
            }
        }
    }

    pub(super) fn lower_match(
        &mut self,
        scrutinee: ExprId,
        arm_start: u32,
        arm_count: u16,
    ) -> u16 {
        self.lower_match_impl(scrutinee, arm_start, arm_count, None)
    }

    pub(super) fn lower_match_impl(
        &mut self,
        scrutinee: ExprId,
        arm_start: u32,
        arm_count: u16,
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
        let arm_refs = self.table.pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
        let any_arm_has_ref = arm_refs.iter().any(|&r| r != 0);
        let float_res = if dest_agg.is_none() {
            arms.iter().find_map(|arm| {
                self.infer_expr_scalar_ty(arm.body, 0)
                    .map(|t| t.strip_ref())
                    .filter(|t| t.is_float())
                    .map(|t| {
                        let is_f64 = t == TypeId::F64;
                        (self.alloc_agg(if is_f64 { 2 } else { 1 }), is_f64)
                    })
            })
        } else {
            None
        };
        let result_reg = if float_res.is_some() {
            0
        } else {
            let r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: r, imm: 0 });
            r
        };
        if arms.is_empty() {
            return result_reg;
        }

        let (tag_reg, payload_base, enum_idx, scrut_sym_opt, scrut_agg_ty, scrut_is_temp_owned) =
            match self.table.pod.expr_node(scrutinee).map(|(v, _)| v) {
                Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => {
                    let (bslot, ty) = self.agg_vars[&sym];
                    let eidx = match ty.classify() {
                        TypeKind::Enum(i) => Some(i),
                        _ => None,
                    };
                    let tr = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: tr,
                        base_slot: bslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    (tr, Some(bslot), eidx, Some(sym), Some(ty), false)
                }
                _ => {
                    if let Some((ptr_slot, ty)) = self.resolve_indirect_target(scrutinee) {
                        let slots = self.agg_type_slots(ty).max(2);
                        let bslot = self.alloc_agg(slots);
                        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                            dst_slot: bslot,
                            ptr_slot,
                            slot_count: slots,
                        }));
                        let eidx = match ty.classify() {
                            TypeKind::Enum(i) => Some(i),
                            _ => None,
                        };
                        let tr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tr,
                            base_slot: bslot,
                            index_reg: 0,
                            has_index: false,
                        });
                        (tr, Some(bslot), eidx, None, Some(ty), false)
                    } else if let Some((bslot, ty)) = any_arm_has_ref
                        .then(|| {
                            resolve_nested_agg_slot(
                                self.table,
                                self.all_modules,
                                &self.agg_vars,
                                scrutinee,
                            )
                        })
                        .flatten()
                    {
                        let eidx = match ty.classify() {
                            TypeKind::Enum(i) => Some(i),
                            _ => None,
                        };
                        let tr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tr,
                            base_slot: bslot,
                            index_reg: 0,
                            has_index: false,
                        });
                        (tr, Some(bslot), eidx, None, Some(ty), false)
                    } else if let Some((agg_ty, slots)) = self.infer_d5_or_base_agg_info(scrutinee) {
                        let bslot = self.alloc_agg(slots.max(2));
                        let is_temp_owned = self.expr_owns_temp_agg(scrutinee);
                        let _ = self.lower_temp_agg_with_ownership(
                            scrutinee,
                            bslot,
                            agg_ty,
                            is_temp_owned,
                        );
                        let eidx = match agg_ty.classify() {
                            TypeKind::Enum(i) => Some(i),
                            _ => None,
                        };
                        let tr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tr,
                            base_slot: bslot,
                            index_reg: 0,
                            has_index: false,
                        });
                        (tr, Some(bslot), eidx, None, Some(agg_ty), is_temp_owned)
                    } else {
                        let tr = (self.eval_expr_cb)(self, scrutinee);
                        (tr, None, None, None, None, false)
                    }
                }
            };

        let snap_before = self.drop_tracker.clone();
        let mut arm_snaps = Vec::with_capacity(arms.len() + 1);
        let mut saw_wildcard = false;

        let done_lbl = self.alloc_label();
        let scrut_ctx = super::aux_ext::match_ext::ScrutineeContext {
            scrutinee,
            tag_reg,
            payload_base,
            scrut_sym_opt,
            scrut_agg_ty,
            scrut_is_temp_owned,
            dest_agg,
            float_res,
            result_reg,
        };
        for (arm_idx, arm) in arms.iter().enumerate() {
            let arm_ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
            let arm_has_ref_binding = arm_ref_mask != 0;
            self.drop_tracker = snap_before.clone();
            if let Some(is_uncond) = self.lower_match_ext_arm(
                scrut_ctx,
                arm,
                arm_ref_mask,
                done_lbl,
                &mut arm_snaps,
            ) {
                if is_uncond {
                    saw_wildcard = true;
                    break;
                }
                continue;
            }
            if arm.is_wildcard {
                saw_wildcard = true;
                if let Some((dbase, dty)) = dest_agg {
                    let _ = (self.eval_agg_cb)(self, arm.body, dbase, dty);
                } else if let Some((fslot, is_f64)) = float_res {
                    let body_r = (self.eval_expr_cb)(self, arm.body);
                    self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                        base_slot: fslot,
                        index_reg: 0,
                        has_index: false,
                        src: body_r,
                        is_f64,
                    }));
                } else {
                    let body_r = (self.eval_expr_cb)(self, arm.body);
                    self.insts.push(MirInst::MoveReg {
                        dst: result_reg,
                        src: body_r,
                    });
                }
                if scrut_is_temp_owned {
                    if let (Some(bslot), Some(sty)) = (payload_base, scrut_agg_ty) {
                        let fallback_pty = self.infer_scrutinee_payload_agg_ty(scrutinee);
                        self.emit_drop_temp_enum_slot(bslot, sty, fallback_pty);
                    }
                }
                arm_snaps.push(self.drop_tracker.clone());
                self.insts.push(MirInst::Jump(done_lbl));
                break;
            }

            let next_arm_lbl = self.alloc_label();
            let expected = help_resolve_arm_disc(self.table, enum_idx, arm);
            let exp_r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: exp_r,
                imm: expected,
            });
            let cmp_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: cmp_r,
                lhs: tag_reg,
                rhs: exp_r,
            });
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: cmp_r,
                target_label: next_arm_lbl,
            });

            let scrut_is_borrowed = self.infer_expr_is_borrowed_agg(scrutinee);
            let fallback_pty = self.infer_scrutinee_payload_agg_ty(scrutinee);
            let is_placeholder_enum = enum_idx
                .and_then(|eidx| self.table.enums.get(eidx))
                .map(|edef| {
                    let ename = self.table.symbols.resolve(edef.name);
                    ename == "Option" || ename == "Result"
                })
                .unwrap_or(false);
            let is_tag_probe_arm = arms.iter().all(|a| {
                matches!(
                    self.table.pod.expr_node(a.body).map(|(v, _)| v),
                    Some(ExprView::IntLit(_) | ExprView::BoolLit(_))
                )
            });
            let vdef_payload_types: Option<Vec<TypeId>> = enum_idx
                .and_then(|eidx| self.table.enums.get(eidx))
                .and_then(|edef| {
                    edef.variants
                        .iter()
                        .find(|v| v.name == arm.variant_name)
                        .or_else(|| edef.variants.iter().find(|v| v.discriminant == expected))
                })
                .map(|v| v.payload_types.clone());

            self.drop_tracker.push_frame();
            let arm_depth = self.drop_tracker.depth().saturating_sub(1);
            let mut shadowed: Vec<SavedArmBind> = Vec::new();
            let mut bound_payload_indices: Vec<usize> = Vec::new();
            let mut any_non_copy_bound = false;
            let mut moved_payload_indices: Vec<usize> = Vec::new();

            if !is_tag_probe_arm {
                if let Some(bslot) = payload_base {
                    let mut cur_off = 1u16;
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        let mut pty = if is_placeholder_enum && bi == 0 && fallback_pty.is_some() {
                            fallback_pty.unwrap()
                        } else if let Some(ref pts) = vdef_payload_types {
                            pts.get(bi).copied().unwrap_or(TypeId::I32)
                        } else if bi == 0 {
                            fallback_pty.unwrap_or(TypeId::I32)
                        } else {
                            TypeId::I32
                        };
                        if pty == TypeId::I32 {
                            if let Some((_, dty)) = dest_agg {
                                if (self.is_agg_ty(dty)
                                    || dty.borrow_kind() == Some(BorrowKind::Mutable))
                                    && matches!(
                                        self.table.pod.expr_node(arm.body).map(|(v, _)| v),
                                        Some(ExprView::Var(body_sym)) if body_sym == bsym
                                    )
                                {
                                    pty = dty;
                                }
                            }
                        }
                        let slot_off = if !is_placeholder_enum {
                            if let Some(ref pts) = vdef_payload_types {
                                let off = cur_off;
                                let step = pts
                                    .get(bi)
                                    .map(|&t| self.vec_elem_stride(t))
                                    .unwrap_or(1);
                                cur_off = cur_off.saturating_add(step);
                                off
                            } else {
                                1u16.saturating_add(bi as u16)
                            }
                        } else {
                            1u16.saturating_add(bi as u16)
                        };
                        if bsym == SymbolId::NONE {
                            continue;
                        }
                        bound_payload_indices.push(bi);
                        shadowed.push(SavedArmBind {
                            sym: bsym,
                            var_reg: self.var_regs.get(&bsym).copied(),
                            var_ty: self.var_tys.get(&bsym).copied(),
                            agg_var: self.agg_vars.get(&bsym).copied(),
                            agg_var_slots: self.agg_var_slots.get(&bsym).copied(),
                            enum_payload_ty: self.enum_payload_tys.get(&bsym).copied(),
                            is_ref_agg: self.ref_agg_vars.contains(&bsym),
                            ptr_origin: self.ptr_origins.get(&bsym).copied(),
                            mut_ptr_var: self.mut_ptr_vars.get(&bsym).copied(),
                            var_scope_depth: self.var_scope_depths.get(&bsym).copied(),
                            is_slice_var: self.slice_vars.contains(&bsym),
                            is_dyn_slice: self.dyn_slice_vars.contains(&bsym),
                        });
                        let is_ref_binding =
                            (arm_ref_mask & (1u8 << bi)) != 0 || pty.is_explicit_ref();
                        let bind_is_borrowed = scrut_is_borrowed || is_ref_binding;
                        if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                            self.var_regs.remove(&bsym);
                            self.agg_vars.remove(&bsym);
                            self.agg_var_slots.remove(&bsym);
                            self.enum_payload_tys.remove(&bsym);
                            self.ref_agg_vars.remove(&bsym);
                            self.ptr_origins.remove(&bsym);
                            self.var_scope_depths.remove(&bsym);
                            self.slice_vars.remove(&bsym);
                            self.dyn_slice_vars.remove(&bsym);
                            self.mut_ptr_vars
                                .insert(bsym, (bslot + slot_off, strip_mut_ref_target(pty)));
                        } else if self.is_agg_ty(pty) {
                            let pslots = self.vec_elem_stride(pty);
                            self.var_regs.remove(&bsym);
                            self.ptr_origins.remove(&bsym);
                            self.mut_ptr_vars.remove(&bsym);
                            self.slice_vars.remove(&bsym);
                            if is_str_like_ty(pty) {
                                self.dyn_slice_vars.insert(bsym);
                            } else {
                                self.dyn_slice_vars.remove(&bsym);
                            }
                            self.enum_payload_tys.remove(&bsym);
                            if bind_is_borrowed {
                                self.ref_agg_vars.insert(bsym);
                                self.agg_vars.insert(bsym, (bslot + slot_off, pty));
                                self.agg_var_slots.insert(bsym, pslots);
                                self.var_scope_depths.remove(&bsym);
                            } else {
                                let bind_slot = self.alloc_agg(pslots);
                                if self.is_type_copy_mir(pty) {
                                    self.copy_agg_with_str_clone(
                                        bslot + slot_off,
                                        bind_slot,
                                        pty,
                                        0,
                                    );
                                } else {
                                    self.copy_agg_slots(bslot + slot_off, bind_slot, pslots);
                                    any_non_copy_bound = true;
                                    moved_payload_indices.push(bi);
                                }
                                self.ref_agg_vars.remove(&bsym);
                                self.agg_vars.insert(bsym, (bind_slot, pty));
                                self.agg_var_slots.insert(bsym, pslots);
                                self.var_scope_depths.insert(bsym, arm_depth);
                                self.register_var_drops_with_flags(bsym, bind_slot, pty);
                            }
                        } else {
                            self.agg_vars.remove(&bsym);
                            self.agg_var_slots.remove(&bsym);
                            self.enum_payload_tys.remove(&bsym);
                            self.ref_agg_vars.remove(&bsym);
                            self.mut_ptr_vars.remove(&bsym);
                            if bind_is_borrowed {
                                self.ptr_origins.insert(bsym, PtrOrigin::AggSlot(bslot + slot_off));
                            } else {
                                self.ptr_origins.remove(&bsym);
                            }
                            self.var_scope_depths.remove(&bsym);
                            self.dyn_slice_vars.remove(&bsym);
                            self.var_tys.insert(bsym, pty);
                            let pr = self.emit_scalar_stack_load(bslot + slot_off, 0, false, pty);
                            self.var_regs.insert(bsym, pr);
                            if matches!(pty.strip_ref(), TypeId::STR | TypeId::BYTES) {
                                self.slice_vars.insert(bsym);
                            } else {
                                self.slice_vars.remove(&bsym);
                            }
                        }
                    }

                    let owner_sym = scrut_sym_opt.or_else(|| {
                        if !scrut_is_borrowed && !scrut_is_temp_owned {
                            self.root_var_sym(scrutinee)
                                .filter(|s| !self.ref_agg_vars.contains(s))
                        } else {
                            None
                        }
                    });
                    if !scrut_is_borrowed && (!arm_has_ref_binding || any_non_copy_bound) {
                        if arm_has_ref_binding && any_non_copy_bound {
                            if let Some((osym, sty)) = owner_sym.zip(scrut_agg_ty) {
                                let slots = if scrut_sym_opt == Some(osym) {
                                    self.agg_var_slots
                                        .get(&osym)
                                        .copied()
                                        .unwrap_or_else(|| self.agg_type_slots(sty))
                                } else {
                                    self.agg_type_slots(sty)
                                };
                                let moved = self.drop_tracker.move_out_slot_range(
                                    osym,
                                    bslot,
                                    bslot.saturating_add(slots),
                                );
                                for entry in moved {
                                    if let Some(fslot) = entry.flag_slot {
                                        emit_set_drop_flag(
                                            &mut self.insts,
                                            &mut self.next_reg,
                                            fslot,
                                            0,
                                        );
                                    }
                                }
                            }
                            if is_placeholder_enum {
                                if moved_payload_indices.contains(&0) {
                                    if let Some(fpty) = fallback_pty {
                                        self.emit_zero_moved_agg(bslot + 1, fpty, 0);
                                    }
                                } else if let Some(fpty) = fallback_pty {
                                    if let Some(res) = self.drop_resource_for_ty(bslot + 1, fpty) {
                                        let fslots = self.agg_type_slots(fpty);
                                        self.drop_tracker.register(
                                            SymbolId::NONE,
                                            res,
                                            fslots,
                                            None,
                                        );
                                    }
                                }
                            } else if let Some(ref pts) = vdef_payload_types {
                                let mut uoff = 1u16;
                                for (pi, &pty) in pts.iter().enumerate() {
                                    let step = self.vec_elem_stride(pty);
                                    if moved_payload_indices.contains(&pi) {
                                        self.emit_zero_moved_agg(bslot + uoff, pty, 0);
                                    } else if let Some(res) =
                                        self.drop_resource_for_ty(bslot + uoff, pty)
                                    {
                                        let fslots = self.agg_type_slots(pty);
                                        self.drop_tracker.register(
                                            SymbolId::NONE,
                                            res,
                                            fslots,
                                            None,
                                        );
                                    }
                                    uoff = uoff.saturating_add(step);
                                }
                            }
                        } else if let Some((ssym, sty)) = scrut_sym_opt.zip(scrut_agg_ty) {
                            if any_non_copy_bound {
                                if is_placeholder_enum {
                                    if vdef_payload_types
                                        .as_ref()
                                        .is_some_and(|pts| !pts.is_empty())
                                        && !moved_payload_indices.contains(&0)
                                    {
                                        if let Some(fpty) = fallback_pty {
                                            if let Some(res) =
                                                self.drop_resource_for_ty(bslot + 1, fpty)
                                            {
                                                self.emit_drop_resource(res, 0);
                                            }
                                        }
                                    }
                                } else if let Some(ref pts) = vdef_payload_types {
                                    let mut uoff = 1u16;
                                    for (pi, &pty) in pts.iter().enumerate() {
                                        let step = self.vec_elem_stride(pty);
                                        if !moved_payload_indices.contains(&pi) {
                                            if let Some(res) =
                                                self.drop_resource_for_ty(bslot + uoff, pty)
                                            {
                                                self.emit_drop_resource(res, 0);
                                            }
                                        }
                                        uoff = uoff.saturating_add(step);
                                    }
                                }
                                self.mark_sym_moved_and_zero(ssym, bslot, sty);
                            }
                        } else if scrut_is_temp_owned {
                            if any_non_copy_bound {
                                if is_placeholder_enum {
                                    if vdef_payload_types
                                        .as_ref()
                                        .is_some_and(|pts| !pts.is_empty())
                                        && !moved_payload_indices.contains(&0)
                                    {
                                        if let Some(fpty) = fallback_pty {
                                            if let Some(res) =
                                                self.drop_resource_for_ty(bslot + 1, fpty)
                                            {
                                                self.emit_drop_resource(res, 0);
                                            }
                                        }
                                    }
                                } else if let Some(ref pts) = vdef_payload_types {
                                    let mut uoff = 1u16;
                                    for (pi, &pty) in pts.iter().enumerate() {
                                        let step = self.vec_elem_stride(pty);
                                        if !moved_payload_indices.contains(&pi) {
                                            if let Some(res) =
                                                self.drop_resource_for_ty(bslot + uoff, pty)
                                            {
                                                self.emit_drop_resource(res, 0);
                                            }
                                        }
                                        uoff = uoff.saturating_add(step);
                                    }
                                }
                            } else if let Some(sty) = scrut_agg_ty {
                                self.emit_drop_temp_enum_slot(bslot, sty, fallback_pty);
                            }
                        }
                    } else if scrut_is_temp_owned {
                        if let Some(sty) = scrut_agg_ty {
                            if let Some(res) = self.drop_resource_for_ty(bslot, sty).or_else(|| {
                                fallback_pty.and_then(|fpty| {
                                    if self.drop_resource_for_ty(bslot + 1, fpty).is_some() {
                                        Some(DropResource::OptionPayload {
                                            tag_slot: bslot,
                                            payload_ty: fpty,
                                        })
                                    } else {
                                        None
                                    }
                                })
                            }) {
                                let slots = self.agg_type_slots(sty);
                                self.drop_tracker.register(SymbolId::NONE, res, slots, None);
                            }
                        }
                    }
                }
            } else if scrut_is_temp_owned {
                if let (Some(bslot), Some(sty)) = (payload_base, scrut_agg_ty) {
                    self.emit_drop_temp_enum_slot(bslot, sty, fallback_pty);
                }
            }
            let _ = &bound_payload_indices;

            if let Some((dbase, dty)) = dest_agg {
                let _ = (self.eval_agg_cb)(self, arm.body, dbase, dty);
            } else if let Some((fslot, is_f64)) = float_res {
                let body_r = (self.eval_expr_cb)(self, arm.body);
                self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                    base_slot: fslot,
                    index_reg: 0,
                    has_index: false,
                    src: body_r,
                    is_f64,
                }));
            } else {
                let body_r = (self.eval_expr_cb)(self, arm.body);
                self.insts.push(MirInst::MoveReg {
                    dst: result_reg,
                    src: body_r,
                });
            }

            for saved in shadowed {
                if let Some(old_r) = saved.var_reg {
                    self.var_regs.insert(saved.sym, old_r);
                } else {
                    self.var_regs.remove(&saved.sym);
                }
                if let Some(old_vt) = saved.var_ty {
                    self.var_tys.insert(saved.sym, old_vt);
                } else {
                    self.var_tys.remove(&saved.sym);
                }
                if let Some(old_agg) = saved.agg_var {
                    self.agg_vars.insert(saved.sym, old_agg);
                } else {
                    self.agg_vars.remove(&saved.sym);
                }
                if let Some(old_slots) = saved.agg_var_slots {
                    self.agg_var_slots.insert(saved.sym, old_slots);
                } else {
                    self.agg_var_slots.remove(&saved.sym);
                }
                if let Some(old_pty) = saved.enum_payload_ty {
                    self.enum_payload_tys.insert(saved.sym, old_pty);
                } else {
                    self.enum_payload_tys.remove(&saved.sym);
                }
                if saved.is_ref_agg {
                    self.ref_agg_vars.insert(saved.sym);
                } else {
                    self.ref_agg_vars.remove(&saved.sym);
                }
                if let Some(old_po) = saved.ptr_origin {
                    self.ptr_origins.insert(saved.sym, old_po);
                } else {
                    self.ptr_origins.remove(&saved.sym);
                }
                if let Some(old_mp) = saved.mut_ptr_var {
                    self.mut_ptr_vars.insert(saved.sym, old_mp);
                } else {
                    self.mut_ptr_vars.remove(&saved.sym);
                }
                if let Some(old_sd) = saved.var_scope_depth {
                    self.var_scope_depths.insert(saved.sym, old_sd);
                } else {
                    self.var_scope_depths.remove(&saved.sym);
                }
                if saved.is_slice_var {
                    self.slice_vars.insert(saved.sym);
                } else {
                    self.slice_vars.remove(&saved.sym);
                }
                if saved.is_dyn_slice {
                    self.dyn_slice_vars.insert(saved.sym);
                } else {
                    self.dyn_slice_vars.remove(&saved.sym);
                }
            }

            self.pop_drops();
            arm_snaps.push(self.drop_tracker.clone());
            self.insts.push(MirInst::Jump(done_lbl));
            self.insts.push(MirInst::Label(next_arm_lbl));
        }

        if !saw_wildcard {
            arm_snaps.push(snap_before.clone());
        }
        self.drop_tracker = DropScopeTracker::reconcile_multi_branch(snap_before, &arm_snaps);
        self.insts.push(MirInst::Label(done_lbl));
        if let Some((fslot, is_f64)) = float_res {
            let dst = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
                dst,
                base_slot: fslot,
                index_reg: 0,
                has_index: false,
                is_f64,
            }));
            dst
        } else {
            result_reg
        }
    }

    pub(super) fn lower_try_expr(&mut self, inner: ExprId) -> u16 {
        self.lower_try_expr_impl(inner, None)
    }

    pub(super) fn lower_try_expr_impl(
        &mut self,
        inner: ExprId,
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let (slot, enum_ty, enum_slots, local_sym, temp_owned) =
            match self.table.pod.expr_node(inner).map(|(v, _)| v) {
                Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => {
                    let (bslot, sty) = self.agg_vars[&sym];
                    let eslots = self
                        .agg_var_slots
                        .get(&sym)
                        .copied()
                        .unwrap_or_else(|| self.agg_type_slots(sty))
                        .max(2);
                    let lsym = if !self.ref_agg_vars.contains(&sym) {
                        Some(sym)
                    } else {
                        None
                    };
                    (bslot, sty, eslots, lsym, false)
                }
                _ => {
                    let (ety, eslots) = self.infer_d5_or_base_agg_info(inner).unwrap_or((TypeId::I32, 2));
                    let s = self.alloc_agg(eslots.max(2));
                    let owned = self.expr_owns_temp_agg(inner);
                    let _ = self.lower_temp_agg_with_ownership(inner, s, ety, owned);
                    (s, ety, eslots.max(2), None, owned)
                }
            };

        let mut ok_pty = match enum_ty.classify() {
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .and_then(|ed| {
                    ed.variants
                        .iter()
                        .find(|v| {
                            matches!(self.table.symbols.resolve(v.name), "Ok" | "Some")
                                || v.discriminant == 1
                        })
                        .and_then(|v| v.payload_types.first().copied())
                        .map(|t| self.resolve_mir_ty(t))
                })
                .unwrap_or(TypeId::I32),
            _ => TypeId::I32,
        };
        if ok_pty == TypeId::I32 {
            if let Some((_, dty)) = dest_agg {
                ok_pty = dty;
            } else if let Some(inferred) = self.infer_init_enum_payload_ty(inner) {
                ok_pty = inferred;
            } else if let Some(lsym) = local_sym {
                if let Some(&lpty) = self.enum_payload_tys.get(&lsym) {
                    ok_pty = lpty;
                }
            }
        }
        let fallback_pty = if self.is_agg_ty(ok_pty) {
            Some(ok_pty)
        } else {
            None
        };
        let is_borrowed_copy = (self.infer_expr_is_borrowed_agg(inner)
            || (local_sym.is_none() && !temp_owned))
            && self.is_type_copy_mir(enum_ty);

        let tag_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: tag_r,
            base_slot: slot,
            index_reg: 0,
            has_index: false,
        });
        let err_lbl = self.alloc_label();
        let ok_lbl = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: tag_r,
            target_label: err_lbl,
        });

        let ok_r = if let Some((dbase, dty)) = dest_agg {
            if self.is_type_copy_mir(dty) {
                self.copy_agg_with_str_clone(slot + 1, dbase, dty, 0);
                if let Some(lsym) = local_sym {
                    if !self.is_type_copy_mir(ok_pty) {
                        self.mark_sym_moved_and_zero(lsym, slot, enum_ty);
                    }
                } else if temp_owned {
                    self.emit_drop_temp_enum_slot(slot, enum_ty, fallback_pty);
                }
            } else {
                let ok_slots = self.agg_type_slots(dty);
                self.copy_agg_slots(slot + 1, dbase, ok_slots);
                if let Some(lsym) = local_sym {
                    self.mark_sym_moved_and_zero(lsym, slot, enum_ty);
                }
            }
            0
        } else {
            let r = self.emit_scalar_stack_load(slot + 1, 0, false, ok_pty);
            if local_sym.is_none() && temp_owned {
                self.emit_drop_temp_enum_slot(slot, enum_ty, fallback_pty);
            }
            r
        };
        let snap_after_ok = self.drop_tracker.clone();
        self.insts.push(MirInst::Jump(ok_lbl));

        self.insts.push(MirInst::Label(err_lbl));
        if let Some(&inline_target) = self.inline_ret_stack.last() {
            if let Some((ret_base, ret_ty)) = inline_target.dest_agg {
                let ret_slots = self.agg_type_slots(ret_ty);
                self.copy_try_err_to_ret(
                    slot,
                    ret_base,
                    enum_ty,
                    enum_slots,
                    ret_ty,
                    ret_slots,
                    is_borrowed_copy,
                );
                self.emit_drops_from_excluding(0, local_sym);
            } else {
                if local_sym.is_none() && temp_owned {
                    self.emit_drop_temp_enum_slot(slot, enum_ty, fallback_pty);
                }
                self.emit_drops_from(0);
                self.insts.push(MirInst::LoadImm {
                    dst: inline_target.ret_reg,
                    imm: 0,
                });
            }
            self.insts.push(MirInst::Jump(inline_target.exit_label));
        } else if self.is_main_fn {
            let err_is_agg = match enum_ty.classify() {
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
                    base_slot: slot + 1,
                    index_reg: 0,
                    has_index: false,
                });
            }
            if local_sym.is_none() && temp_owned {
                self.emit_drop_temp_enum_slot(slot, enum_ty, fallback_pty);
            }
            self.emit_drops_from(0);
            self.emit_mut_ref_param_writebacks();
            let z = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
            let is_z = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: is_z,
                lhs: err_v,
                rhs: z,
            });
            let exit_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::BitOr,
                dst: exit_r,
                lhs: err_v,
                rhs: is_z,
            });
            self.insts.push(MirInst::Ret { src: exit_r });
        } else if self.emit_sret_try_err_return(
            slot,
            enum_ty,
            enum_slots,
            local_sym,
            is_borrowed_copy,
            tag_r,
        ) {
        } else {
            if local_sym.is_none() && temp_owned {
                self.emit_drop_temp_enum_slot(slot, enum_ty, fallback_pty);
            }
            self.emit_drops_from(0);
            self.emit_mut_ref_param_writebacks();
            self.insts.push(MirInst::Ret { src: tag_r });
        }

        self.drop_tracker = snap_after_ok;
        self.insts.push(MirInst::Label(ok_lbl));
        ok_r
    }
}
