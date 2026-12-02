//! Aggregate expression and inline-call MIR lowering methods for [super::fn_ctx::FnLowerer].

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    build_import_aliases, collect_promoted_dyn_str_vars, collect_pure_lit_slice_vars,
    expr_has_borrow_root, fn_uses_agg_sret, is_str_like_ty, map_callee_agg_type,
    resolve_nested_agg_slot, resolve_struct_field_layout,
};
use super::super::drop_lower::{
    collect_addr_taken_scalar_vars, collect_escaping_mut_params, collect_reassigned_vars,
    DropScopeTracker,
};
use super::super::fn_ctx::{ElemBorrowOrigin, FnLowerer, InlineBoundParam, InlineRetTarget, PtrOrigin};
use super::super::ir::{MirInst, MirPtrOp, MirVecOp};
use super::lvalue::strip_mut_ref_target;
use super::super::vec_str::{MirEmitView, StrSource};
use std::collections::{HashMap, HashSet};

impl<'a> FnLowerer<'a> {
    fn collect_arg_borrowed_fields_for_callee(
        &self,
        callee_table: &AstTable,
        arg_eid: ExprId,
    ) -> Vec<(u16, TypeId)> {
        let mut raw = HashSet::new();
        self.collect_borrowed_struct_fields(arg_eid, 0, SymbolId::NONE, &mut raw, 0);
        raw.into_iter()
            .map(|(_, foff, fty)| {
                let mapped_ty = map_callee_agg_type(callee_table, self.table, fty)
                    .map(|(t, _)| t)
                    .unwrap_or(fty);
                (foff, mapped_ty)
            })
            .collect()
    }
    pub(super) fn append_str_arg_with_arr(&mut self, dest_slot: u16, arg_expr: ExprId) -> bool {
        if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg_expr) {
            if is_str_like_ty(sty) {
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: lreg,
                    base_slot: src_slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
                MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_string_append(dest_slot, false, src_slot, lreg);
                return true;
            }
        }
        false
    }

    pub(super) fn try_lower_str_builtin_with_arr(
        &mut self,
        cname: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        let is_arr_str = |eid: ExprId| -> bool {
            matches!(
                self.table.pod.expr_node(eid).map(|(v, _)| v),
                Some(ExprView::ArrayIndex { .. } | ExprView::SliceIndex { .. })
            )
        };
        match cname {
            "__rux_str_trim" if !args.is_empty() && is_arr_str(args[0]) => {
                let (slot, ty) = self.eval_temp_agg_borrowed_slot_arr(args[0])?;
                if !is_str_like_ty(ty) {
                    return None;
                }
                let db = dest_base?;
                MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_str_trim_to_dyn(StrSource::DynStringSlot(slot), db);
                Some(0)
            }
            "__rux_str_starts_with"
                if args.len() >= 2 && (is_arr_str(args[0]) || is_arr_str(args[1])) =>
            {
                let (s_src, s_tmp) = if let Some((slot, ty)) =
                    self.eval_temp_agg_borrowed_slot_arr(args[0])
                {
                    if is_str_like_ty(ty) {
                        (StrSource::DynStringSlot(slot), None)
                    } else {
                        self.prepare_str_input(args[0])
                    }
                } else {
                    self.prepare_str_input(args[0])
                };
                let (p_src, p_tmp) = if let Some((slot, ty)) =
                    self.eval_temp_agg_borrowed_slot_arr(args[1])
                {
                    if is_str_like_ty(ty) {
                        (StrSource::DynStringSlot(slot), None)
                    } else {
                        self.prepare_str_input(args[1])
                    }
                } else {
                    self.prepare_str_input(args[1])
                };
                let res = MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_str_starts_with(s_src, p_src);
                self.free_temp_str(s_tmp);
                self.free_temp_str(p_tmp);
                Some(res)
            }
            "__rux_str_parse_i32" if !args.is_empty() && is_arr_str(args[0]) => {
                let (slot, ty) = self.eval_temp_agg_borrowed_slot_arr(args[0])?;
                if !is_str_like_ty(ty) {
                    return None;
                }
                let dst_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
                let tag = MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_str_parse_i32(StrSource::DynStringSlot(slot), dst_slot);
                Some(if dest_base.is_some() { 0 } else { tag })
            }
            _ => None,
        }
    }

    pub(super) fn lower_agg_into_slots(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        let is_mut_branch = matches!(
            view,
            ExprView::If { .. }
                | ExprView::Match { .. }
                | ExprView::Block { .. }
                | ExprView::Try(_)
                | ExprView::Call { .. }
        );
        if dest_ty.borrow_kind() == Some(BorrowKind::Mutable) && !is_mut_branch {
            self.emit_store_mut_ptr(expr_id, dest_base);
            return 0;
        }
        if dest_ty.borrow_kind() != Some(BorrowKind::Mutable)
            && !matches!(
                view,
                ExprView::StructInit { .. }
                    | ExprView::ArrayLit { .. }
                    | ExprView::EnumInit { .. }
                    | ExprView::Block { .. }
                    | ExprView::If { .. }
                    | ExprView::Match { .. }
                    | ExprView::Try(_)
            )
            && self.expr_yields_mut_ptr(expr_id, 0).is_none()
        {
            if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(expr_id) {
                let copy_ty = if dest_ty != TypeId::UNKNOWN && self.is_agg_ty(dest_ty) {
                    dest_ty
                } else {
                    bare_ty
                };
                let slots = self.agg_type_slots(copy_ty);
                if self.own_agg_dest
                    && !dest_ty.is_explicit_ref()
                    && !bare_ty.is_explicit_ref()
                    && (is_str_like_ty(bare_ty) || self.is_type_copy_mir(bare_ty))
                {
                    let tmp = self.alloc_agg(slots);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: tmp,
                        ptr_slot,
                        slot_count: slots,
                    }));
                    if is_str_like_ty(bare_ty) && is_str_like_ty(dest_ty) {
                        return self.clone_borrowed_str_slot(
                            tmp,
                            dest_base,
                            matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                        );
                    }
                    self.copy_agg_with_str_clone(tmp, dest_base, copy_ty, 0);
                    return 0;
                }
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: dest_base,
                    ptr_slot,
                    slot_count: slots,
                }));
                return 0;
            }
        }
        match view {
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let sdef_entry = self.find_struct_by_name(struct_name);
                let sidx_opt = sdef_entry.as_ref().map(|&(idx, _)| idx);
                let sdef_opt = sdef_entry.map(|(_, d)| d);
                let dest_sdef_entry = match dest_ty.classify() {
                    TypeKind::Struct(dsidx) => self.table.structs.get(dsidx).map(|d| (dsidx, d)),
                    _ => None,
                };
                let use_dest_layout = dest_sdef_entry
                    .as_ref()
                    .zip(sdef_opt.as_ref())
                    .is_some_and(|((_, dd), sd)| dd.fields.len() == sd.fields.len());
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                let mut last_r = 0u16;
                for (fi, eid) in items.into_iter().enumerate() {
                    let (off, fty, field_sidx_opt) = if use_dest_layout {
                        let (dsidx, dsdef) = dest_sdef_entry.unwrap();
                        let f = &dsdef.fields[fi];
                        (f.slot_index as u16, f.ty, Some(dsidx))
                    } else {
                        let (off, fty) = sdef_opt
                            .as_ref()
                            .and_then(|sdef| sdef.fields.get(fi))
                            .map(|f| (f.slot_index as u16, f.ty))
                            .unwrap_or((fi as u16, TypeId::I32));
                        (off, fty, sidx_opt)
                    };
                    let is_mut_field = fty.borrow_kind() == Some(BorrowKind::Mutable)
                        || field_sidx_opt.is_some_and(|sidx| {
                            self.table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable)
                        });
                    if is_mut_field {
                        self.emit_store_mut_ptr(eid, dest_base + off);
                        last_r = 0;
                    } else if self.is_agg_ty(fty) {
                        if fty.is_explicit_ref()
                            || (!self.is_type_copy_mir(fty) && self.infer_expr_is_borrowed_agg(eid))
                        {
                            last_r = self.lower_temp_agg_with_ownership(eid, dest_base + off, fty, false);
                        } else {
                            last_r = self.lower_owned_agg_into_slots(eid, dest_base + off, fty);
                        }
                    } else {
                        let vr = (self.eval_expr_cb)(self, eid);
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + off,
                            index_reg: 0,
                            has_index: false,
                            src: vr,
                        });
                        last_r = vr;
                    }
                }
                last_r
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let elem_ty = match dest_ty.classify() {
                    TypeKind::Array(e, _) => e,
                    TypeKind::ArrayI32(_) => TypeId::I32,
                    _ => self
                        .infer_expr_agg_info(expr_id)
                        .and_then(|(aty, _)| match aty.classify() {
                            TypeKind::Array(e, _) => Some(e),
                            _ => None,
                        })
                        .unwrap_or(TypeId::I32),
                };
                let stride = self.vec_elem_stride(elem_ty);
                let elem_is_agg = self.is_agg_ty(elem_ty) || stride > 1;
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                let mut last_r = 0u16;
                for (i, eid) in items.into_iter().enumerate() {
                    let elem_dest = dest_base.saturating_add((i as u16).saturating_mul(stride));
                    if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                        self.emit_store_mut_ptr(eid, elem_dest);
                        last_r = 0;
                    } else if elem_is_agg {
                        let is_borrowed_elem = elem_ty.is_explicit_ref()
                            || (!self.is_type_copy_mir(elem_ty)
                                && self.infer_expr_is_borrowed_agg(eid));
                        last_r = self.lower_temp_agg_with_ownership(
                            eid,
                            elem_dest,
                            elem_ty,
                            !is_borrowed_elem,
                        );
                    } else {
                        let vr = (self.eval_expr_cb)(self, eid);
                        self.insts.push(MirInst::StackStore {
                            base_slot: elem_dest,
                            index_reg: 0,
                            has_index: false,
                            src: vr,
                        });
                        last_r = vr;
                    }
                }
                last_r
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let tr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: tr,
                    imm: discr,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base,
                    index_reg: 0,
                    has_index: false,
                    src: tr,
                });
                let v_payload_types: Option<Vec<TypeId>> = {
                    let src_is_ph = matches!(
                        self.table.symbols.resolve(enum_name),
                        "Option" | "Result"
                    );
                    let dest_pts = if src_is_ph {
                        if let TypeKind::Enum(deidx) = dest_ty.classify() {
                            self.table.enums.get(deidx).and_then(|edef| {
                                edef.variants
                                    .iter()
                                    .find(|v| v.name == variant || v.discriminant == discr)
                                    .map(|v| v.payload_types.clone())
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    dest_pts.or_else(|| {
                        self.find_enum_by_name(enum_name).and_then(|(_, edef)| {
                            edef.variants
                                .iter()
                                .find(|v| v.name == variant || v.discriminant == discr)
                                .map(|v| v.payload_types.clone())
                        })
                    })
                };
                let items = self
                    .table
                    .pod
                    .expr_list(list_start, payload_len as u16)
                    .to_vec();
                if items.is_empty() {
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + 1,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                } else {
                    let mut slot_off = 1u16;
                    for (pi, eid) in items.into_iter().enumerate() {
                        let raw_decl_pty = v_payload_types
                            .as_ref()
                            .and_then(|pts| pts.get(pi).copied());
                        if raw_decl_pty.is_some_and(|t| t.borrow_kind() == Some(BorrowKind::Mutable))
                        {
                            self.emit_store_mut_ptr(eid, dest_base + slot_off);
                            slot_off = slot_off.saturating_add(2);
                            continue;
                        }
                        let decl_pty = raw_decl_pty
                            .filter(|&t| self.is_agg_ty(t))
                            .map(|t| (t, self.agg_type_slots(t)));
                        if let Some((pty, pslots)) = decl_pty.or_else(|| self.infer_expr_agg_info(eid)) {
                            if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                                self.emit_store_mut_ptr(eid, dest_base + slot_off);
                                slot_off = slot_off.saturating_add(2);
                            } else {
                                let own_payload = !pty.is_explicit_ref();
                                let _ = self.lower_temp_agg_with_ownership(
                                    eid,
                                    dest_base + slot_off,
                                    pty,
                                    own_payload,
                                );
                                slot_off = slot_off.saturating_add(pslots);
                            }
                        } else if self.expr_yields_mut_ptr(eid, 0).is_some() {
                            self.emit_store_mut_ptr(eid, dest_base + slot_off);
                            slot_off = slot_off.saturating_add(2);
                        } else {
                            let pr = (self.eval_expr_cb)(self, eid);
                            self.insts.push(MirInst::StackStore {
                                base_slot: dest_base + slot_off,
                                index_reg: 0,
                                has_index: false,
                                src: pr,
                            });
                            slot_off = slot_off.saturating_add(1);
                        }
                    }
                }
                tr
            }
            ExprView::Var(sym) => {
                if let Some(&(src_base, sty)) = self.agg_vars.get(&sym) {
                    if dest_ty.is_explicit_ref() || sty.is_explicit_ref() {
                        let slots = self.agg_type_slots(sty).max(self.agg_type_slots(dest_ty));
                        return self.copy_agg_slots(src_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest
                        && (self.dyn_slice_vars.contains(&sym) || self.ref_agg_vars.contains(&sym))
                        && is_str_like_ty(sty)
                    {
                        return self.clone_borrowed_str_slot(src_base, dest_base, allow_alias);
                    }
                    let (slots, copy_ty, placeholder_pty, is_copy) =
                        self.resolve_var_effective_agg(sym, sty, dest_ty);
                    if self.own_agg_dest && is_copy {
                        if src_base != dest_base {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                slots
                            };
                            if dest_slots > slots {
                                let zr = self.alloc_reg();
                                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                                for off in slots..dest_slots {
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: dest_base + off,
                                        index_reg: 0,
                                        has_index: false,
                                        src: zr,
                                    });
                                }
                            }
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                        }
                        return 0;
                    }
                    let r = self.copy_agg_slots(src_base, dest_base, slots);
                    if src_base != dest_base && !is_copy {
                        self.mark_sym_moved_and_zero(sym, src_base, sty);
                    }
                    r
                } else if is_str_like_ty(dest_ty) && self.slice_vars.contains(&sym) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    self.lower_string_push_str(dest_base, expr_id);
                    0
                } else {
                    0
                }
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)
                if matches!(dest_ty, TypeId::STR | TypeId::BYTES) =>
            {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: dest_base,
                    str_idx: sidx,
                }));
                0
            }
            ExprView::StrLit(_) | ExprView::ByteStrLit(_) if dest_ty == TypeId::STRING => {
                self.insts
                    .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                self.lower_string_push_str(dest_base, expr_id);
                0
            }
            ExprView::SubSlice { base, start, end } => {
                let (src, tmp) = if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
                    if is_str_like_ty(ty) {
                        (StrSource::DynStringSlot(slot), None)
                    } else {
                        self.prepare_str_input(base)
                    }
                } else {
                    self.prepare_str_input(base)
                };
                let sr = (self.eval_expr_cb)(self, start);
                let er = (self.eval_expr_cb)(self, end);
                MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_copy_str_range_to_dyn(src, sr, er, dest_base);
                self.free_temp_str(tmp);
                0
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
                let prev_own = self.own_agg_dest;
                self.own_agg_dest = false;
                let mut last = self.lower_stmts_inner_tracked(
                    stmt_start as usize,
                    stmt_len as usize,
                    Some(&mut shadowed_syms),
                );
                self.own_agg_dest = prev_own;
                let moved_tail_sym = if tail != ExprId::NONE {
                    let tail_sym = match self.table.pod.expr_node(tail).map(|(v, _)| v) {
                        Some(ExprView::Var(s))
                            if !self.ref_agg_vars.contains(&s)
                                && !self.dyn_slice_vars.contains(&s)
                                && !(self.own_agg_dest
                                    && self
                                        .agg_vars
                                        .get(&s)
                                        .is_some_and(|&(_, sty)| self.is_expr_var_copy_mir(s, sty))) =>
                        {
                            Some(s)
                        }
                        _ => None,
                    };
                    last = self.lower_agg_into_slots(tail, dest_base, dest_ty);
                    tail_sym.filter(|s| self.agg_vars.contains_key(s))
                } else {
                    None
                };
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                let entries = self.drop_tracker.pop_frame_entries();
                for entry in entries {
                    if moved_tail_sym != Some(entry.sym) {
                        self.emit_drop_entry(entry);
                    }
                }
                self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
                last
            }
            ExprView::Borrow { .. } | ExprView::BorrowField { .. } => {
                if let Some((src_base, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
                {
                    if dest_ty.is_explicit_ref() || sty.is_explicit_ref() {
                        let slots = self.agg_type_slots(sty).max(self.agg_type_slots(dest_ty));
                        return self.copy_agg_slots(src_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest && is_str_like_ty(sty) && is_str_like_ty(dest_ty) {
                        self.clone_borrowed_str_slot(src_base, dest_base, allow_alias)
                    } else {
                        let placeholder_pty = if self.is_placeholder_enum_ty(sty) {
                            if !self.is_placeholder_enum_ty(dest_ty)
                                && matches!(dest_ty.classify(), TypeKind::Enum(_))
                            {
                                None
                            } else {
                                self.root_var_sym_with_borrow(expr_id)
                                    .and_then(|s| self.enum_payload_tys.get(&s).copied())
                                    .or_else(|| self.infer_init_enum_payload_ty(expr_id))
                            }
                        } else {
                            None
                        };
                        let copy_ty = if self.is_placeholder_enum_ty(sty)
                            && !self.is_placeholder_enum_ty(dest_ty)
                            && matches!(dest_ty.classify(), TypeKind::Enum(_))
                        {
                            dest_ty
                        } else {
                            sty
                        };
                        let is_copy = placeholder_pty
                            .map(|p| self.is_type_copy_mir(p))
                            .unwrap_or_else(|| self.is_type_copy_mir(copy_ty));
                        if self.own_agg_dest && is_copy {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                0
                            };
                            let payload_slots = placeholder_pty
                                .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
                                .unwrap_or(0);
                            let slots = self
                                .agg_type_slots(copy_ty)
                                .max(dest_slots)
                                .max(payload_slots);
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                            0
                        } else {
                            let slots = self.agg_type_slots(sty);
                            self.copy_agg_slots(src_base, dest_base, slots)
                        }
                    }
                } else if is_str_like_ty(dest_ty) && self.is_slice_handle_expr(expr_id) {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    self.lower_string_push_str(dest_base, expr_id);
                    0
                } else {
                    0
                }
            }
            ExprView::Deref(inner) => {
                if let Some((src_base, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, inner)
                {
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.own_agg_dest && is_str_like_ty(sty) && is_str_like_ty(dest_ty) {
                        self.clone_borrowed_str_slot(src_base, dest_base, allow_alias)
                    } else {
                        let placeholder_pty = if self.is_placeholder_enum_ty(sty) {
                            if !self.is_placeholder_enum_ty(dest_ty)
                                && matches!(dest_ty.classify(), TypeKind::Enum(_))
                            {
                                None
                            } else {
                                self.root_var_sym_with_borrow(inner)
                                    .and_then(|s| self.enum_payload_tys.get(&s).copied())
                                    .or_else(|| self.infer_init_enum_payload_ty(inner))
                            }
                        } else {
                            None
                        };
                        let copy_ty = if self.is_placeholder_enum_ty(sty)
                            && !self.is_placeholder_enum_ty(dest_ty)
                            && matches!(dest_ty.classify(), TypeKind::Enum(_))
                        {
                            dest_ty
                        } else {
                            sty
                        };
                        let is_copy = placeholder_pty
                            .map(|p| self.is_type_copy_mir(p))
                            .unwrap_or_else(|| self.is_type_copy_mir(copy_ty));
                        if self.own_agg_dest && is_copy {
                            let dest_slots = if self.is_agg_ty(dest_ty) {
                                self.agg_type_slots(dest_ty)
                            } else {
                                0
                            };
                            let payload_slots = placeholder_pty
                                .map(|p| 1u16.saturating_add(self.vec_elem_stride(p)))
                                .unwrap_or(0);
                            let slots = self
                                .agg_type_slots(copy_ty)
                                .max(dest_slots)
                                .max(payload_slots);
                            self.copy_placeholder_or_agg_with_str_clone(
                                src_base,
                                dest_base,
                                slots,
                                copy_ty,
                                placeholder_pty,
                            );
                            0
                        } else {
                            let slots = self.agg_type_slots(sty);
                            self.copy_agg_slots(src_base, dest_base, slots)
                        }
                    }
                } else {
                    self.lower_agg_into_slots(inner, dest_base, dest_ty)
                }
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((bslot, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
                {
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, sty, field);
                    let src_field_base = bslot + fslot;
                    if dest_ty.is_explicit_ref() || fty.is_explicit_ref() {
                        let slots = self.agg_type_slots(fty);
                        return self.copy_agg_slots(src_field_base, dest_base, slots);
                    }
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    if self.infer_expr_is_borrowed_agg(expr_id)
                        || self.infer_expr_is_borrowed_agg(base)
                    {
                        if self.own_agg_dest && is_str_like_ty(fty) && is_str_like_ty(dest_ty) {
                            return self.clone_borrowed_str_slot(
                                src_field_base,
                                dest_base,
                                allow_alias,
                            );
                        }
                        if self.own_agg_dest && self.is_type_copy_mir(fty) {
                            self.copy_agg_with_str_clone(src_field_base, dest_base, fty, 0);
                            return 0;
                        }
                        let slots = self.agg_type_slots(fty);
                        return self.copy_agg_slots(src_field_base, dest_base, slots);
                    }
                    if self.own_agg_dest && is_str_like_ty(fty) && fty != TypeId::STRING {
                        return self.clone_borrowed_str_slot(
                            src_field_base,
                            dest_base,
                            allow_alias,
                        );
                    }
                    if self.own_agg_dest && self.is_type_copy_mir(fty) {
                        self.copy_agg_with_str_clone(src_field_base, dest_base, fty, 0);
                        return 0;
                    }
                    let slots = self.agg_type_slots(fty);
                    let r = self.copy_agg_slots(src_field_base, dest_base, slots);
                    if src_field_base != dest_base && !self.is_type_copy_mir(fty) {
                        if let Some(root_sym) = self.root_var_sym(base) {
                            self.mark_field_moved_and_zero(root_sym, src_field_base, fty);
                        }
                    }
                    return r;
                }
                if let Some((sty, bslots)) = self.infer_expr_agg_info(base) {
                    let tmp_base = self.alloc_agg(bslots);
                    let prev_own = self.own_agg_dest;
                    let base_owns = self.expr_owns_temp_agg(base);
                    if !base_owns {
                        self.own_agg_dest = false;
                    }
                    let _ = self.lower_agg_into_slots(base, tmp_base, sty);
                    self.own_agg_dest = prev_own;
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, sty, field);
                    let allow_alias = matches!(dest_ty, TypeId::STR | TypeId::BYTES);
                    let need_clone_for_drop_owner = base_owns
                        && match sty.classify() {
                            TypeKind::Struct(sidx) => self.struct_has_direct_drop(sidx),
                            _ => false,
                        }
                        && self.is_type_copy_mir(fty);
                    let r = if dest_ty.is_explicit_ref() || fty.is_explicit_ref() {
                        let slots = self.agg_type_slots(fty);
                        self.copy_agg_slots(tmp_base + fslot, dest_base, slots)
                    } else if (!base_owns || need_clone_for_drop_owner)
                        && prev_own
                        && is_str_like_ty(fty)
                        && is_str_like_ty(dest_ty)
                    {
                        self.clone_borrowed_str_slot(tmp_base + fslot, dest_base, allow_alias)
                    } else if (!base_owns || need_clone_for_drop_owner)
                        && prev_own
                        && self.is_type_copy_mir(fty)
                    {
                        self.copy_agg_with_str_clone(tmp_base + fslot, dest_base, fty, 0);
                        0
                    } else {
                        let slots = self.agg_type_slots(fty);
                        self.copy_agg_slots(tmp_base + fslot, dest_base, slots)
                    };
                    if base_owns {
                        if need_clone_for_drop_owner {
                            if let Some(res) = self.drop_resource_for_ty(tmp_base, sty) {
                                self.emit_drop_resource(res, 0);
                            }
                        } else if let TypeKind::Struct(sidx) = sty.classify() {
                            if !self.struct_has_direct_drop(sidx) {
                                let fields: Vec<(u16, TypeId)> = self
                                    .table
                                    .structs
                                    .get(sidx)
                                    .map(|s| {
                                        s.fields
                                            .iter()
                                            .rev()
                                            .map(|f| (f.slot_index as u16, f.ty))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                for (foff, other_ty) in fields {
                                    if foff != fslot {
                                        if let Some(fres) =
                                            self.drop_resource_for_ty(tmp_base + foff, other_ty)
                                        {
                                            self.emit_drop_resource(fres, 0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return r;
                }
                0
            }
            ExprView::ArrayIndex { base, index } => {
                let ir = (self.eval_expr_cb)(self, index);
                if let Some(&(bslot, ty)) = self.agg_vars.get(&base) {
                    let (elem, is_stack_arr) = match ty.classify() {
                        TypeKind::Vec(e) => (e, false),
                        TypeKind::Array(e, _) => (e, true),
                        TypeKind::ArrayI32(_) => (TypeId::I32, true),
                        _ => (dest_ty, false),
                    };
                    let stride = self.vec_elem_stride(elem);
                    let skip_elem_clone = dest_ty.is_explicit_ref() || elem.is_explicit_ref();
                    if self.own_agg_dest
                        && !skip_elem_clone
                        && is_str_like_ty(dest_ty)
                        && is_str_like_ty(elem)
                    {
                        let tmp_elem = self.alloc_agg(4);
                        if is_stack_arr {
                            self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp_elem,
                                base_slot: bslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                        }
                        return self.clone_borrowed_str_slot(
                            tmp_elem,
                            dest_base,
                            matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                        );
                    }
                    if self.own_agg_dest
                        && !skip_elem_clone
                        && self.is_type_copy_mir(elem)
                        && self.agg_contains_str_like(elem, 0)
                    {
                        let tmp_elem = self.alloc_agg(stride);
                        if is_stack_arr {
                            self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp_elem,
                                base_slot: bslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                        }
                        self.copy_agg_with_str_clone(tmp_elem, dest_base, elem, 0);
                        return 0;
                    }
                    if is_stack_arr {
                        self.load_stack_array_elem(bslot, ir, stride, dest_base);
                    } else {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot: dest_base,
                            base_slot: bslot,
                            index_reg: ir,
                            stride_slots: stride,
                        }));
                    }
                }
                0
            }
            ExprView::SliceIndex { base, index } => {
                let ir = (self.eval_expr_cb)(self, index);
                let vec_src = self.eval_temp_agg_borrowed_slot_arr(base);
                if let Some((bslot, ty)) = vec_src {
                    let (elem, is_stack_arr) = match ty.classify() {
                        TypeKind::Vec(e) => (e, false),
                        TypeKind::Array(e, _) => (e, true),
                        TypeKind::ArrayI32(_) => (TypeId::I32, true),
                        _ => (dest_ty, false),
                    };
                    let stride = self.vec_elem_stride(elem);
                    let skip_elem_clone = dest_ty.is_explicit_ref() || elem.is_explicit_ref();
                    if self.own_agg_dest
                        && !skip_elem_clone
                        && is_str_like_ty(dest_ty)
                        && is_str_like_ty(elem)
                    {
                        let tmp_elem = self.alloc_agg(4);
                        if is_stack_arr {
                            self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp_elem,
                                base_slot: bslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                        }
                        return self.clone_borrowed_str_slot(
                            tmp_elem,
                            dest_base,
                            matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                        );
                    }
                    if self.own_agg_dest
                        && !skip_elem_clone
                        && self.is_type_copy_mir(elem)
                        && self.agg_contains_str_like(elem, 0)
                    {
                        let tmp_elem = self.alloc_agg(stride);
                        if is_stack_arr {
                            self.load_stack_array_elem(bslot, ir, stride, tmp_elem);
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp_elem,
                                base_slot: bslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                        }
                        self.copy_agg_with_str_clone(tmp_elem, dest_base, elem, 0);
                        return 0;
                    }
                    if is_stack_arr {
                        self.load_stack_array_elem(bslot, ir, stride, dest_base);
                    } else {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot: dest_base,
                            base_slot: bslot,
                            index_reg: ir,
                            stride_slots: stride,
                        }));
                    }
                }
                0
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match_impl(scrutinee, arm_start, arm_count, Some((dest_base, dest_ty))),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" {
                    if let Some(&last_arg) = exprs.last() {
                        self.elem_borrow_depth = self.elem_borrow_depth.saturating_add(1);
                        let r = self.lower_agg_into_slots(last_arg, dest_base, dest_ty);
                        self.elem_borrow_depth = self.elem_borrow_depth.saturating_sub(1);
                        return r;
                    }
                    return 0;
                }
                if matches!(cname, "Vec::new" | "String::new") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname.starts_with("HashMap::") {
                    if cname == "HashMap::index"
                        && self.own_agg_dest
                        && !dest_ty.is_explicit_ref()
                        && is_str_like_ty(dest_ty)
                    {
                        let tmp_val = self.alloc_agg(4);
                        if self.lower_hashmap_call(cname, &exprs, Some(tmp_val)).is_some() {
                            return self.clone_borrowed_str_slot(
                                tmp_val,
                                dest_base,
                                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                            );
                        }
                    }
                    if cname == "HashMap::index"
                        && self.own_agg_dest
                        && !dest_ty.is_explicit_ref()
                        && self.is_type_copy_mir(dest_ty)
                        && self.agg_contains_str_like(dest_ty, 0)
                    {
                        let slots = self.agg_type_slots(dest_ty);
                        let tmp_val = self.alloc_agg(slots);
                        if self.lower_hashmap_call(cname, &exprs, Some(tmp_val)).is_some() {
                            self.copy_agg_with_str_clone(tmp_val, dest_base, dest_ty, 0);
                            return 0;
                        }
                    }
                    if cname == "HashMap::get" && self.own_agg_dest {
                        if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e))
                        {
                            if !layout.val_ty.is_explicit_ref()
                                && self.is_type_copy_mir(layout.val_ty)
                                && self.agg_contains_str_like(layout.val_ty, 0)
                            {
                                let tmp_opt = self.alloc_agg(1 + layout.val_stride);
                                if self.lower_hashmap_call(cname, &exprs, Some(tmp_opt)).is_some() {
                                    let tag_r = self.alloc_reg();
                                    self.insts.push(MirInst::StackLoad {
                                        dst: tag_r,
                                        base_slot: tmp_opt,
                                        index_reg: 0,
                                        has_index: false,
                                    });
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: dest_base,
                                        index_reg: 0,
                                        has_index: false,
                                        src: tag_r,
                                    });
                                    let l_none = self.alloc_label();
                                    let l_done = self.alloc_label();
                                    self.insts.push(MirInst::JumpIfZero {
                                        cond_reg: tag_r,
                                        target_label: l_none,
                                    });
                                    self.copy_agg_with_str_clone(
                                        tmp_opt + 1,
                                        dest_base + 1,
                                        layout.val_ty,
                                        0,
                                    );
                                    self.insts.push(MirInst::Jump(l_done));
                                    self.insts.push(MirInst::Label(l_none));
                                    let zr = self.alloc_reg();
                                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                                    for off in 1..(1 + layout.val_stride) {
                                        self.insts.push(MirInst::StackStore {
                                            base_slot: dest_base + off,
                                            index_reg: 0,
                                            has_index: false,
                                            src: zr,
                                        });
                                    }
                                    self.insts.push(MirInst::Label(l_done));
                                    return 0;
                                }
                            }
                        }
                    }
                    if self.lower_hashmap_call(cname, &exprs, Some(dest_base)).is_some() {
                        return 0;
                    }
                }
                if matches!(cname, "String::from" | "to_string") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    if let Some(&arg0) = exprs.first() {
                        if !self.append_str_arg_with_arr(dest_base, arg0) {
                            self.lower_string_push_str(dest_base, arg0);
                        }
                    }
                    return 0;
                }
                if matches!(cname, "String::as_str" | "String::as_bytes") {
                    if let Some(&arg0) = exprs.first() {
                        if self.own_agg_dest {
                            if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg0) {
                                if is_str_like_ty(sty) {
                                    return self.clone_borrowed_str_slot(
                                        src_slot,
                                        dest_base,
                                        matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                                    );
                                }
                            }
                        } else if let Some((src_slot, sty)) =
                            self.eval_temp_agg_borrowed_slot_arr(arg0)
                        {
                            if is_str_like_ty(sty) {
                                return self.copy_agg_slots(src_slot, dest_base, 4);
                            }
                        }
                    }
                    return 0;
                }
                if cname == "Vec::with_capacity" {
                    for &arg in &exprs {
                        let _ = (self.eval_expr_cb)(self, arg);
                    }
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname == "Vec::pop" {
                    let (vslot, elem_ty) = exprs
                        .first()
                        .map(|&e| self.resolve_vec_slot_and_elem(e))
                        .unwrap_or((0, TypeId::I32));
                    let stride = self.vec_elem_stride(elem_ty);
                    self.lower_dyn_pop(vslot, dest_base, stride);
                    return 0;
                }
                if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val")
                    && self.own_agg_dest
                    && !dest_ty.is_explicit_ref()
                {
                    if is_str_like_ty(dest_ty) {
                        let tmp = self.alloc_agg(4);
                        if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                            return self.clone_borrowed_str_slot(
                                tmp,
                                dest_base,
                                matches!(dest_ty, TypeId::STR | TypeId::BYTES),
                            );
                        }
                    } else if self.is_type_copy_mir(dest_ty)
                        && self.agg_contains_str_like(dest_ty, 0)
                    {
                        let slots = self.agg_type_slots(dest_ty);
                        let tmp = self.alloc_agg(slots);
                        if self.try_lower_builtin_call(cname, &exprs, Some(tmp)).is_some() {
                            self.copy_agg_with_str_clone(tmp, dest_base, dest_ty, 0);
                            return 0;
                        }
                    }
                }
                if let Some(r) = self.try_lower_str_builtin_with_arr(cname, &exprs, Some(dest_base))
                {
                    return r;
                }
                if let Some(r) = self.try_lower_builtin_call(cname, &exprs, Some(dest_base)) {
                    return r;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, func)) = self.resolve_ast_callee(callee) {
                        return self.lower_inline_fn_call(
                            ctable,
                            cprefix,
                            func,
                            &exprs,
                            Some((dest_base, dest_ty)),
                        );
                    }
                }
                if let Some((ctable, _, func)) = self.resolve_ast_callee(callee) {
                    if fn_uses_agg_sret(ctable, self.all_modules, func).is_some() {
                        return self.lower_noninline_call(
                            cname,
                            callee,
                            &exprs,
                            Some(dest_base),
                        );
                    }
                    if is_str_like_ty(dest_ty) {
                        let sreg = self.lower_noninline_call(cname, callee, &exprs, None);
                        let lreg = self.alloc_reg();
                        self.insts
                            .push(MirInst::SliceLen { dst: lreg, src: sreg });
                        self.insts
                            .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                        MirEmitView {
                            insts: &mut self.insts,
                            next_reg: &mut self.next_reg,
                            next_lbl: &mut self.next_lbl,
                        }
                        .emit_string_append(dest_base, true, sreg, lreg);
                        return sreg;
                    }
                }
                0
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let le = self.alloc_label();
                let ld = self.alloc_label();
                self.stmt_temp_drop_frames.push(Vec::new());
                let cr = (self.eval_expr_cb)(self, cond);
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let snap_before = self.drop_tracker.clone();
                let last_r = self.lower_agg_into_slots(then_expr, dest_base, dest_ty);
                let snap_after_then = self.drop_tracker.clone();
                let snap_after_else = if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.drop_tracker = snap_before.clone();
                    self.lower_agg_into_slots(else_expr, dest_base, dest_ty);
                    self.drop_tracker.clone()
                } else {
                    snap_before.clone()
                };
                self.drop_tracker =
                    DropScopeTracker::reconcile_branch(snap_before, snap_after_then, snap_after_else);
                self.insts.push(MirInst::Label(ld));
                last_r
            }
            ExprView::Try(inner) => self.lower_try_expr_impl(inner, Some((dest_base, dest_ty))),
            _ if is_str_like_ty(dest_ty) && self.is_slice_handle_expr(expr_id) => {
                self.insts
                    .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                self.lower_string_push_str(dest_base, expr_id);
                0
            }
            _ => (self.eval_expr_cb)(self, expr_id),
        }
    }

    pub(super) fn lower_inline_fn_call(
        &mut self,
        callee_table: &'a AstTable,
        callee_prefix: Option<&'a str>,
        func: &'a FunctionDef,
        call_exprs: &[ExprId],
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let callee_fn_idx = callee_table
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                callee_table
                    .functions
                    .iter()
                    .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
            });
        let callee_escaping_muts = collect_escaping_mut_params(callee_table, func);
        let mut bound_params = Vec::with_capacity(func.params.len());
        let mut inline_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let is_drop_fn = callee_table.symbols.resolve(func.name).ends_with("::drop");
        for (i, &(psym, pty)) in func.params.iter().enumerate() {
            let Some(&arg_eid) = call_exprs.get(i) else {
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                bound_params.push(InlineBoundParam::Scalar(zr, None));
                continue;
            };
            let arg_view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
            let param_borrow = callee_fn_idx.and_then(|idx| callee_table.param_borrow(idx, i));
            let param_is_mut_borrow = param_borrow == Some(BorrowKind::Mutable)
                || pty.borrow_kind() == Some(BorrowKind::Mutable)
                || (i == 0 && func.receiver_borrow == Some(BorrowKind::Mutable));
            let param_is_borrowed = param_borrow.is_some()
                || pty.is_explicit_ref()
                || matches!(pty, TypeId::STR | TypeId::BYTES)
                || (i == 0
                    && func.receiver_struct.is_some()
                    && (func.receiver_borrow.is_some() || is_drop_fn));
            if param_is_mut_borrow
                && (callee_escaping_muts.contains(&psym)
                    || self.resolve_indirect_target(arg_eid).is_some())
            {
                let ptr_slot = self.alloc_agg(2);
                self.emit_store_mut_ptr(arg_eid, ptr_slot);
                let bare_ty = if pty.borrow_kind() == Some(BorrowKind::Mutable) {
                    strip_mut_ref_target(pty)
                } else {
                    pty
                };
                bound_params.push(InlineBoundParam::MutPtr(ptr_slot, bare_ty));
                continue;
            }

            if let Some((src_slot, src_ty)) =
                resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, arg_eid)
            {
                if self.is_agg_ty(src_ty) {
                    let bound_ty = if matches!(pty, TypeId::STR | TypeId::BYTES)
                        && (src_ty == TypeId::STRING
                            || matches!(src_ty.classify(), TypeKind::ArrayI32(_) | TypeKind::Array(_, _)))
                    {
                        src_ty
                    } else if matches!(pty.classify(), TypeKind::ArrayI32(_))
                        || matches!(src_ty.classify(), TypeKind::ArrayI32(_))
                    {
                        src_ty
                    } else if matches!(
                        pty.classify(),
                        TypeKind::Struct(_)
                            | TypeKind::Enum(_)
                            | TypeKind::Vec(_)
                            | TypeKind::Map(_, _)
                            | TypeKind::Array(_, _)
                    ) {
                        pty
                    } else {
                        src_ty
                    };
                    let is_ref = param_is_borrowed || self.infer_expr_is_borrowed_agg(arg_eid);
                    let mut opt_hint: Option<(TypeId, u16)> = None;
                    let (slots, copy_ty, placeholder_pty, is_copy) = match arg_view {
                        Some(ExprView::Var(sym)) => {
                            let info = self.resolve_var_effective_agg(sym, src_ty, bound_ty);
                            if self.is_placeholder_enum_ty(bound_ty) {
                                if let Some(pty_h) = self.enum_payload_tys.get(&sym).copied() {
                                    opt_hint = Some((pty_h, info.0));
                                }
                            }
                            info
                        }
                        _ => {
                            let eff = if self.is_placeholder_enum_ty(src_ty)
                                && !self.is_placeholder_enum_ty(bound_ty)
                                && matches!(bound_ty.classify(), TypeKind::Enum(_))
                            {
                                bound_ty
                            } else {
                                src_ty
                            };
                            let sl = self
                                .agg_type_slots(src_ty)
                                .max(self.agg_type_slots(bound_ty));
                            (sl, eff, None, self.is_type_copy_mir(eff))
                        }
                    };
                    let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                    if is_ref {
                        if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                            if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                                if orig.is_mutable || param_is_mut_borrow {
                                    inline_writebacks.push(orig.clone());
                                }
                            }
                        }
                        bound_params.push(InlineBoundParam::Agg(src_slot, bound_ty, true, opt_hint, arg_bf));
                    } else if is_copy {
                        let copy_slot = self.alloc_agg(slots);
                        self.copy_placeholder_or_agg_with_str_clone(
                            src_slot,
                            copy_slot,
                            slots,
                            copy_ty,
                            placeholder_pty,
                        );
                        bound_params.push(InlineBoundParam::Agg(copy_slot, bound_ty, false, opt_hint, arg_bf));
                    } else {
                        let copy_slot = self.alloc_agg(slots);
                        self.copy_agg_slots(src_slot, copy_slot, slots);
                        match arg_view {
                            Some(ExprView::Var(sym)) => {
                                self.mark_sym_moved_and_zero(sym, src_slot, src_ty);
                            }
                            Some(ExprView::FieldAccess { base, .. })
                                if !self.infer_expr_is_borrowed_agg(base) =>
                            {
                                if let Some(root_sym) = self.root_var_sym(base) {
                                    self.mark_field_moved_and_zero(root_sym, src_slot, src_ty);
                                }
                            }
                            _ => {}
                        }
                        bound_params.push(InlineBoundParam::Agg(copy_slot, bound_ty, false, opt_hint, arg_bf));
                    }
                    continue;
                }
            }

            if param_is_borrowed || expr_has_borrow_root(self.table, arg_eid) {
                if let Some(orig) = self.resolve_elem_borrow_path(arg_eid) {
                    if self.is_agg_ty(orig.target_ty) {
                        let bound_ty = if matches!(pty, TypeId::STR | TypeId::BYTES)
                            && (orig.target_ty == TypeId::STRING
                                || matches!(
                                    orig.target_ty.classify(),
                                    TypeKind::ArrayI32(_) | TypeKind::Array(_, _)
                                ))
                        {
                            orig.target_ty
                        } else if matches!(
                            pty.classify(),
                            TypeKind::Struct(_)
                                | TypeKind::Enum(_)
                                | TypeKind::Vec(_)
                                | TypeKind::Map(_, _)
                                | TypeKind::Array(_, _)
                        ) {
                            pty
                        } else {
                            orig.target_ty
                        };
                        let slot = orig.target_slot;
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig);
                        }
                        let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                        bound_params.push(InlineBoundParam::Agg(slot, bound_ty, true, None, arg_bf));
                        continue;
                    }
                    let slot = orig.target_slot;
                    if orig.is_mutable || param_is_mut_borrow {
                        inline_writebacks.push(orig);
                    }
                    let areg = (self.eval_expr_cb)(self, arg_eid);
                    bound_params.push(InlineBoundParam::Scalar(areg, Some(PtrOrigin::AggSlot(slot))));
                    continue;
                }
            }

            if param_is_borrowed {
                if let Some((slot, agg_ty)) = self.eval_temp_agg_borrowed_slot_arr(arg_eid) {
                    let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                    bound_params.push(InlineBoundParam::Agg(slot, agg_ty, true, None, arg_bf));
                    continue;
                }
            }
            let temp_agg_spec = self.map_callee_agg_type(callee_table, pty).or_else(|| {
                if matches!(pty, TypeId::STR | TypeId::BYTES) {
                    self.infer_expr_agg_info(arg_eid)
                } else {
                    None
                }
            });
            if let Some((agg_ty, mut slots)) = temp_agg_spec {
                let mut temp_hint = None;
                if self.is_placeholder_enum_ty(agg_ty) {
                    if let Some((_, inf_slots)) = self.infer_expr_agg_info(arg_eid) {
                        slots = slots.max(inf_slots);
                    }
                    if let Some(pty_h) = self.infer_init_enum_payload_ty(arg_eid) {
                        slots = slots.max(1u16.saturating_add(self.vec_elem_stride(pty_h)));
                        temp_hint = Some((pty_h, slots));
                    }
                }
                let arg_bf = self.collect_arg_borrowed_fields_for_callee(callee_table, arg_eid);
                let copy_slot = self.alloc_agg(slots);
                let owned_arg = self.expr_owns_temp_agg(arg_eid) || !param_is_borrowed;
                let _ = self.lower_temp_agg_with_ownership(arg_eid, copy_slot, agg_ty, owned_arg);
                let is_ref = if param_is_borrowed {
                    if owned_arg {
                        self.push_stmt_temp_drop(copy_slot, agg_ty, Some(arg_eid));
                    }
                    true
                } else {
                    self.infer_expr_is_borrowed_agg(arg_eid) && !self.expr_owns_temp_agg(arg_eid)
                };
                bound_params.push(InlineBoundParam::Agg(copy_slot, agg_ty, is_ref, temp_hint, arg_bf));
                continue;
            }
            let ptr_orig = match arg_view {
                Some(ExprView::Borrow { target, .. }) => {
                    if let Some(orig) = self.elem_borrow_origins.get(&target) {
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig.clone());
                        }
                    }
                    self.scalar_addr_slots
                        .get(&target)
                        .copied()
                        .map(PtrOrigin::AggSlot)
                        .or_else(|| self.ptr_origins.get(&target).copied())
                        .or_else(|| self.var_regs.get(&target).copied().map(PtrOrigin::VReg))
                }
                Some(ExprView::Var(target))
                    if pty == TypeId::MUT_REF_I32 || param_is_mut_borrow =>
                {
                    if let Some(orig) = self.elem_borrow_origins.get(&target) {
                        if orig.is_mutable || param_is_mut_borrow {
                            inline_writebacks.push(orig.clone());
                        }
                    }
                    self.scalar_addr_slots
                        .get(&target)
                        .copied()
                        .map(PtrOrigin::AggSlot)
                        .or_else(|| self.ptr_origins.get(&target).copied())
                        .or_else(|| self.var_regs.get(&target).copied().map(PtrOrigin::VReg))
                }
                Some(ExprView::BorrowField { .. }) | Some(ExprView::FieldAccess { .. }) => {
                    if expr_has_borrow_root(self.table, arg_eid) {
                        if let Some(root_sym) = self.root_var_sym_with_borrow(arg_eid) {
                            if let Some(orig) = self.elem_borrow_origins.get(&root_sym) {
                                if orig.is_mutable || param_is_mut_borrow {
                                    inline_writebacks.push(orig.clone());
                                }
                            }
                        }
                        resolve_nested_agg_slot(
                            self.table,
                            self.all_modules,
                            &self.agg_vars,
                            arg_eid,
                        )
                        .map(|(slot, _)| PtrOrigin::AggSlot(slot))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let areg = (self.eval_expr_cb)(self, arg_eid);
            bound_params.push(InlineBoundParam::Scalar(areg, ptr_orig));
        }
        let ret = self.lower_inline_with_bound_params(
            callee_table,
            callee_prefix,
            func,
            bound_params,
            dest_agg,
        );
        for wb in &inline_writebacks {
            self.emit_indirect_or_elem_writeback(wb);
        }
        ret
    }

    pub(super) fn lower_inline_with_bound_params(
        &mut self,
        callee_table: &'a AstTable,
        callee_prefix: Option<&'a str>,
        func: &'a FunctionDef,
        bound_params: Vec<InlineBoundParam>,
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let ret_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: ret_reg,
            imm: 0,
        });
        let reg_watermark = self.next_reg;
        let agg_watermark = self.next_agg;
        let old_floor = std::mem::replace(&mut self.reg_floor, reg_watermark);

        let old_table = std::mem::replace(&mut self.table, callee_table);
        let old_prefix = std::mem::replace(&mut self.module_prefix, callee_prefix);
        let old_aliases = std::mem::replace(
            &mut self.import_aliases,
            build_import_aliases(callee_table),
        );
        let saved_vars = std::mem::take(&mut self.var_regs);
        let saved_aggs = std::mem::take(&mut self.agg_vars);
        let saved_agg_slots = std::mem::take(&mut self.agg_var_slots);
        let saved_enum_payloads = std::mem::take(&mut self.enum_payload_tys);
        let saved_ref_aggs = std::mem::take(&mut self.ref_agg_vars);
        let saved_borrowed_struct_fields = std::mem::take(&mut self.borrowed_struct_fields);
        let saved_borrow_depth = std::mem::take(&mut self.elem_borrow_depth);
        let saved_elem_borrows = std::mem::take(&mut self.elem_borrow_origins);
        let saved_mut_ptr_vars = std::mem::take(&mut self.mut_ptr_vars);
        let callee_addr_taken = collect_addr_taken_scalar_vars(
            callee_table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let callee_escaping_muts = collect_escaping_mut_params(callee_table, func);
        let callee_reassigned = collect_reassigned_vars(
            callee_table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let saved_addr_taken_scalars =
            std::mem::replace(&mut self.addr_taken_scalars, callee_addr_taken);
        let saved_scalar_addr_slots = std::mem::take(&mut self.scalar_addr_slots);
        let saved_escaping_mut_params =
            std::mem::replace(&mut self.escaping_mut_params, callee_escaping_muts);
        let saved_reassigned_vars =
            std::mem::replace(&mut self.reassigned_vars, callee_reassigned);
        let saved_slice_vars = std::mem::take(&mut self.slice_vars);
        let saved_pure_lit_slice_vars = std::mem::take(&mut self.pure_lit_slice_vars);
        let saved_static_only_slice_vars = std::mem::take(&mut self.static_only_slice_vars);
        let saved_dyn_slice_vars = std::mem::take(&mut self.dyn_slice_vars);
        let saved_promoted_dyn_str_vars = std::mem::take(&mut self.promoted_dyn_str_vars);
        let saved_own = std::mem::take(&mut self.own_agg_dest);
        let saved_sret = std::mem::take(&mut self.sret_target);
        let saved_ptrs = std::mem::take(&mut self.ptr_origins);
        let saved_mut_ref_writebacks = std::mem::take(&mut self.mut_ref_param_writebacks);
        let saved_shadowed_regs = std::mem::take(&mut self.shadowed_regs);
        let saved_loops = std::mem::take(&mut self.loop_stack);
        let saved_drops = std::mem::take(&mut self.drop_tracker);
        let saved_scope_depths = std::mem::take(&mut self.var_scope_depths);
        let saved_flags = std::mem::take(&mut self.var_drop_flags);
        let saved_stmt_temp_drops =
            std::mem::replace(&mut self.stmt_temp_drop_frames, vec![Vec::new()]);
        self.drop_tracker.push_frame();

        let is_drop_method = callee_table.symbols.resolve(func.name).ends_with("::drop");
        for (i, &(psym, pty)) in func.params.iter().enumerate() {
            if let Some(bp) = bound_params.get(i) {
                match bp {
                    &InlineBoundParam::Agg(bslot, bty, is_ref, opt_hint, ref borrowed_fields) => {
                        self.agg_vars.insert(psym, (bslot, bty));
                        let mut bslots = self.agg_type_slots(bty);
                        if let Some((pty_h, pslots)) = opt_hint {
                            bslots = bslots.max(pslots);
                            if self.drop_resource_for_ty(bslot, bty).is_none() {
                                self.enum_payload_tys.insert(psym, pty_h);
                            }
                        }
                        self.agg_var_slots.insert(psym, bslots);
                        for &(foff, fty) in borrowed_fields {
                            self.borrowed_struct_fields.insert((psym, foff, fty));
                        }
                        if is_ref || (i == 0 && is_drop_method) {
                            self.ref_agg_vars.insert(psym);
                        } else {
                            self.var_scope_depths.insert(psym, 0);
                            self.register_var_drops_with_flags(psym, bslot, bty);
                        }
                        if is_str_like_ty(bty) || matches!(pty.strip_ref(), TypeId::STR | TypeId::BYTES) {
                            self.dyn_slice_vars.insert(psym);
                        }
                    }
                    &InlineBoundParam::Scalar(areg, orig) => {
                        if self.addr_taken_scalars.contains(&psym) {
                            let sslot = self.alloc_agg(1);
                            self.insts.push(MirInst::StackStore {
                                base_slot: sslot,
                                index_reg: 0,
                                has_index: false,
                                src: areg,
                            });
                            self.scalar_addr_slots.insert(psym, sslot);
                        } else {
                            let pr = self.alloc_reg();
                            self.insts.push(MirInst::MoveReg { dst: pr, src: areg });
                            self.var_regs.insert(psym, pr);
                            if pty == TypeId::STR || pty == TypeId::BYTES {
                                self.slice_vars.insert(psym);
                            }
                            if let Some(po) = orig {
                                self.ptr_origins.insert(psym, po);
                            }
                        }
                    }
                    &InlineBoundParam::MutPtr(pslot, bare_ty) => {
                        self.mut_ptr_vars.insert(psym, (pslot, bare_ty));
                    }
                }
            }
        }

        self.promoted_dyn_str_vars = collect_promoted_dyn_str_vars(
            callee_table,
            self.all_modules,
            &func.params,
            &self.dyn_slice_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let inline_pure_lit = collect_pure_lit_slice_vars(
            callee_table,
            &self.promoted_dyn_str_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        if self.allow_byte_slice_handle {
            self.pure_lit_slice_vars = inline_pure_lit;
            self.static_only_slice_vars.clear();
        } else {
            self.pure_lit_slice_vars.clear();
            self.static_only_slice_vars = inline_pure_lit;
        }

        let exit_label = self.alloc_label();
        self.inline_ret_stack.push(InlineRetTarget {
            ret_reg,
            exit_label,
            dest_agg,
        });

        let tail_agg_expr_opt = if dest_agg.is_some() && func.stmt_len > 0 {
            match callee_table
                .pod
                .stmt_node(StmtId(func.stmt_start + func.stmt_len as u32 - 1))
            {
                Some((StmtView::Expr(tail_e), _)) => Some(tail_e),
                _ => None,
            }
        } else {
            None
        };
        let tail_r = if let Some(tail_e) = tail_agg_expr_opt {
            let _ = (self.eval_stmts_cb)(
                self,
                func.stmt_start as usize,
                (func.stmt_len as usize).saturating_sub(1),
                false,
            );
            if let Some((dest_base, dest_ty)) = dest_agg {
                if !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label) {
                    self.lower_owned_agg_into_slots(tail_e, dest_base, dest_ty)
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            (self.eval_stmts_cb)(self, func.stmt_start as usize, func.stmt_len as usize, false)
        };
        if dest_agg.is_none()
            && func.return_ty != TypeId::UNIT
            && !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label)
        {
            self.insts.push(MirInst::MoveReg {
                dst: ret_reg,
                src: tail_r,
            });
        }
        self.inline_ret_stack.pop();
        if matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label) {
            let _ = self.drop_tracker.pop_frame_entries();
        } else {
            self.flush_top_stmt_temp_drops();
            self.pop_drops();
        }
        self.insts.push(MirInst::Label(exit_label));

        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        self.next_agg = agg_watermark;
        self.next_reg = reg_watermark;
        self.reg_floor = old_floor;
        self.table = old_table;
        self.module_prefix = old_prefix;
        self.import_aliases = old_aliases;
        self.var_regs = saved_vars;
        self.agg_vars = saved_aggs;
        self.agg_var_slots = saved_agg_slots;
        self.enum_payload_tys = saved_enum_payloads;
        self.ref_agg_vars = saved_ref_aggs;
        self.borrowed_struct_fields = saved_borrowed_struct_fields;
        self.elem_borrow_depth = saved_borrow_depth;
        self.elem_borrow_origins = saved_elem_borrows;
        self.mut_ptr_vars = saved_mut_ptr_vars;
        self.addr_taken_scalars = saved_addr_taken_scalars;
        self.scalar_addr_slots = saved_scalar_addr_slots;
        self.escaping_mut_params = saved_escaping_mut_params;
        self.reassigned_vars = saved_reassigned_vars;
        self.slice_vars = saved_slice_vars;
        self.pure_lit_slice_vars = saved_pure_lit_slice_vars;
        self.static_only_slice_vars = saved_static_only_slice_vars;
        self.dyn_slice_vars = saved_dyn_slice_vars;
        self.promoted_dyn_str_vars = saved_promoted_dyn_str_vars;
        self.own_agg_dest = saved_own;
        self.sret_target = saved_sret;
        self.ptr_origins = saved_ptrs;
        self.mut_ref_param_writebacks = saved_mut_ref_writebacks;
        self.shadowed_regs = saved_shadowed_regs;
        self.loop_stack = saved_loops;
        self.drop_tracker = saved_drops;
        self.var_scope_depths = saved_scope_depths;
        self.var_drop_flags = saved_flags;
        self.stmt_temp_drop_frames = saved_stmt_temp_drops;

        ret_reg
    }
}
