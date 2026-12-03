//! HashMap and bucket-iterator MIR lowering methods for [crate::mir::fn_ctx::FnLowerer].

use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId};
use crate::mir::agg_help::{is_str_like_ty, resolve_nested_agg_slot};
use crate::mir::drop_lower::DropResource;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirInst, MirVecOp};
use crate::mir::rt::{map_layout_from_slot_and_ty, MapEmitOp, MapKeyInput, MapLayout};

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn prepare_map_key(
        &mut self,
        layout: MapLayout,
        arg_eid: ExprId,
        consume_var: bool,
    ) -> (MapKeyInput, Option<(SymbolId, u16)>) {
        let view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
        if layout.key_is_string {
            match view {
                Some(ExprView::Var(sym)) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if is_str_like_ty(ty) {
                            if consume_var
                                && layout.key_owned_free
                                && ty == TypeId::STRING
                                && !self.ref_agg_vars.contains(&sym)
                                && !self.dyn_slice_vars.contains(&sym)
                            {
                                self.drop_tracker.move_out_slot_range(
                                    sym,
                                    slot,
                                    slot.saturating_add(4),
                                );
                                return (
                                    MapKeyInput::DynString {
                                        slot,
                                        owned_temp: false,
                                    },
                                    Some((sym, slot)),
                                );
                            }
                            if consume_var && layout.key_owned_free {
                                let tmp = self.alloc_agg(4);
                                let _ = self.clone_borrowed_str_slot(slot, tmp, true);
                                return (
                                    MapKeyInput::DynString {
                                        slot: tmp,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                            return (
                                MapKeyInput::DynString {
                                    slot,
                                    owned_temp: false,
                                },
                                None,
                            );
                        }
                    }
                }
                Some(ExprView::Borrow { target: sym, .. }) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if is_str_like_ty(ty) {
                            if consume_var && layout.key_owned_free {
                                let tmp = self.alloc_agg(4);
                                let _ = self.clone_borrowed_str_slot(slot, tmp, true);
                                return (
                                    MapKeyInput::DynString {
                                        slot: tmp,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                            return (
                                MapKeyInput::DynString {
                                    slot,
                                    owned_temp: false,
                                },
                                None,
                            );
                        }
                    }
                }
                Some(ExprView::FieldAccess { .. } | ExprView::BorrowField { .. }) => {
                    if !consume_var && !self.expr_touches_mut_ptr(arg_eid) {
                        if let Some((slot, ty)) = resolve_nested_agg_slot(
                            self.table,
                            self.all_modules,
                            &self.agg_vars,
                            arg_eid,
                        ) {
                            if is_str_like_ty(ty) {
                                return (
                                    MapKeyInput::DynString {
                                        slot,
                                        owned_temp: false,
                                    },
                                    None,
                                );
                            }
                        }
                    }
                }
                Some(ExprView::Deref(inner)) => {
                    return self.prepare_map_key(layout, inner, consume_var);
                }
                _ => {}
            }
            if !consume_var || !layout.key_owned_free {
                if let Some((slot, ty)) = self.eval_temp_agg_borrowed_slot(arg_eid) {
                    if is_str_like_ty(ty.strip_ref()) {
                        return (
                            MapKeyInput::DynString {
                                slot,
                                owned_temp: false,
                            },
                            None,
                        );
                    }
                }
            } else if matches!(self.infer_expr_agg_info(arg_eid), Some((t, _)) if is_str_like_ty(t))
                || (!self.allow_byte_slice_handle && self.is_slice_handle_expr(arg_eid))
            {
                let tmp = self.alloc_agg(4);
                let _ = self.lower_owned_agg_into_slots(arg_eid, tmp, TypeId::STR);
                return (
                    MapKeyInput::DynString {
                        slot: tmp,
                        owned_temp: false,
                    },
                    None,
                );
            }
            let slice_r = (self.eval_expr_cb)(self, arg_eid);
            return (MapKeyInput::SliceLit(slice_r), None);
        }
        if let Some(ExprView::BorrowField { base, field, .. }) = view {
            if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                let fslot = self.resolve_field_slot(sty, field);
                let r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: r,
                    base_slot: bslot + fslot,
                    index_reg: 0,
                    has_index: false,
                });
                return (MapKeyInput::ScalarReg(r), None);
            }
        }
        (MapKeyInput::ScalarReg((self.eval_expr_cb)(self, arg_eid)), None)
    }

    pub(in crate::mir::lower) fn prepare_map_val_slot(&mut self, layout: MapLayout, arg_eid: ExprId) -> u16 {
        let is_agg = layout.val_stride > 1 || self.is_agg_ty(layout.val_ty);
        if is_agg {
            if layout.val_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                let tmp = self.alloc_agg(2);
                self.emit_store_mut_ptr(arg_eid, tmp);
                tmp
            } else {
                let tmp = self.alloc_agg(layout.val_stride);
                let own_val = !layout.val_ty.is_explicit_ref();
                let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, layout.val_ty, own_val);
                tmp
            }
        } else {
            let vr = (self.eval_expr_cb)(self, arg_eid);
            let tmp = self.alloc_agg(1);
            self.insts.push(MirInst::StackStore {
                base_slot: tmp,
                index_reg: 0,
                has_index: false,
                src: vr,
            });
            tmp
        }
    }

    pub(in crate::mir::lower) fn lower_hashmap_call(
        &mut self,
        cname: &str,
        exprs: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
            for &arg in exprs {
                let _ = (self.eval_expr_cb)(self, arg);
            }
            if let Some(db) = dest_base {
                self.emit_map(MapEmitOp::Init { base_slot: db });
            }
            return Some(0);
        }
        let recv = *exprs.first()?;
        let is_mut_op = matches!(cname, "HashMap::clear" | "HashMap::insert" | "HashMap::remove");
        let (layout, writeback) = if let Some((slot, ty, wb)) = self.resolve_mut_agg_target(recv) {
            if let Some(l) = map_layout_from_slot_and_ty(self.table, slot, ty) {
                (l, if is_mut_op { wb } else { None })
            } else {
                (self.resolve_map_layout(recv)?, None)
            }
        } else {
            (self.resolve_map_layout(recv)?, None)
        };
        let res = match cname {
            "HashMap::len" => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: layout.base_slot + 4,
                    index_reg: 0,
                    has_index: false,
                });
                Some(d)
            }
            "HashMap::clear" => {
                (self.emit_drop_cb)(
                    self,
                    DropResource::HashMap {
                        base_slot: layout.base_slot,
                        key_is_string: layout.key_is_string,
                        key_owned_free: layout.key_owned_free,
                        val_ty: layout.val_ty,
                        val_stride: layout.val_stride,
                        bucket_stride: layout.bucket_stride,
                    },
                    0,
                );
                Some(0)
            }
            "HashMap::contains_key" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                Some(self.emit_map(MapEmitOp::ContainsKey { layout, key }))
            }
            "HashMap::insert" if exprs.len() >= 3 => {
                let (key, consumed) = self.prepare_map_key(layout, exprs[1], true);
                let val_slot = self.prepare_map_val_slot(layout, exprs[2]);
                let drop_tmp = if dest_base.is_none()
                    && self.drop_resource_for_ty(0, layout.val_ty).is_some()
                {
                    Some(self.alloc_agg(1 + layout.val_stride))
                } else {
                    None
                };
                self.emit_map(MapEmitOp::InsertOption {
                    layout,
                    key,
                    val_src_slot: val_slot,
                    dst_opt_slot: dest_base.or(drop_tmp),
                });
                if let Some(old_opt) = drop_tmp {
                    if let Some(vres) = self.drop_resource_for_ty(old_opt + 1, layout.val_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: old_opt,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        (self.emit_drop_cb)(self, vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                }
                if let Some((_, kslot)) = consumed {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: kslot }));
                }
                Some(0)
            }
            "HashMap::get" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.emit_map(MapEmitOp::GetOption {
                    layout,
                    key,
                    dst_opt_slot: opt_slot,
                });
                Some(0)
            }
            "HashMap::remove" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.emit_map(MapEmitOp::RemoveOption {
                    layout,
                    key,
                    dst_opt_slot: opt_slot,
                });
                if dest_base.is_none() {
                    if let Some(vres) = self.drop_resource_for_ty(opt_slot + 1, layout.val_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: opt_slot,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        (self.emit_drop_cb)(self, vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                }
                Some(0)
            }
            "HashMap::index" if exprs.len() >= 2 => {
                let (key, _) = self.prepare_map_key(layout, exprs[1], false);
                Some(self.emit_map(MapEmitOp::IndexVal {
                    layout,
                    key,
                    dest_slot_opt: dest_base,
                }))
            }
            _ => None,
        };
        if res.is_some() {
            if let Some(wb) = writeback {
                self.emit_indirect_or_elem_writeback(&wb);
            }
        }
        res
    }

}
