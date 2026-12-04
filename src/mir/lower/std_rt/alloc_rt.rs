//! Wave C2 heap allocation, `Box<T>`, `Arc<T>`, and `Rc<T>` MIR lowering into `MirInst::StdRt`.

use super::strip_std_path;
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::resolve_nested_agg_slot;
use crate::mir::drop_lower::StdSmartPtrKind;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirInst, MirPtrOp, StdRtOp,
};

impl<'a> FnLowerer<'a> {
    /// Converts an expression representing a pointer or `usize` into a 64-bit GP vreg.
    pub(super) fn lower_ptr_or_usize_vreg(&mut self, eid: ExprId) -> u16 {
        let is_raw = self
            .infer_expr_agg_info(eid)
            .is_some_and(|(t, _)| t.is_raw_ptr() && !t.is_dyn_fat_ptr())
            || matches!(
                self.table.pod.expr_node(eid).map(|(v, _)| v),
                Some(ExprView::RawAddrOf { .. } | ExprView::Borrow { .. })
            );
        if is_raw {
            let ptr_slot = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(eid, ptr_slot);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst,
                ptr_slot,
            }));
            return dst;
        }
        let is_fn_ptr = self
            .infer_expr_agg_info(eid)
            .is_some_and(|(t, _)| t.strip_ref().is_fn_ptr());
        if is_fn_ptr {
            let fn_slot = self.alloc_agg(2);
            let fty = self
                .infer_expr_agg_info(eid)
                .map(|(t, _)| t)
                .unwrap_or(TypeId::UNKNOWN);
            let _ = (self.eval_agg_cb)(self, eid, fn_slot, fty);
            let dst = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst,
                ptr_slot: fn_slot,
            }));
            return dst;
        }
        if let Some((ExprView::Cast { expr: inner, .. }, _)) = self.table.pod.expr_node(eid) {
            if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(inner) {
                if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(sym) {
                    let raw = ctable.symbols.resolve(f.name);
                    let qname = match cprefix {
                        Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                        _ => raw.to_string(),
                    };
                    let fn_idx = self.intern_callee(&qname) as u32;
                    let fn_slot = self.alloc_agg(2);
                    self.insts.push(MirInst::FnAddr {
                        dst_slot: fn_slot,
                        fn_idx,
                    });
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                        dst,
                        ptr_slot: fn_slot,
                    }));
                    return dst;
                }
            }
        }
        (self.eval_expr_cb)(self, eid)
    }

    pub(super) fn try_lower_std_alloc_call(
        &mut self,
        short: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        let canon = strip_std_path(short);
        match canon {
            "__rux_rt_alloc" | "alloc::alloc" if args.len() >= 2 => {
                let sz = (self.eval_expr_cb)(self, args[0]);
                let al = (self.eval_expr_cb)(self, args[1]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::Alloc,
                    dst,
                    a: sz,
                    b: al,
                    c: u16::MAX,
                });
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: db,
                        addr_reg: dst,
                    }));
                }
                Some(dst)
            }
            "__rux_rt_alloc_zeroed" | "alloc::alloc_zeroed" if args.len() >= 2 => {
                let sz = (self.eval_expr_cb)(self, args[0]);
                let al = (self.eval_expr_cb)(self, args[1]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::AllocZeroed,
                    dst,
                    a: sz,
                    b: al,
                    c: u16::MAX,
                });
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: db,
                        addr_reg: dst,
                    }));
                }
                Some(dst)
            }
            "__rux_rt_realloc" | "alloc::realloc" if args.len() >= 3 => {
                let ptr_r = self.lower_ptr_or_usize_vreg(args[0]);
                let new_sz = (self.eval_expr_cb)(self, args[1]);
                let al = (self.eval_expr_cb)(self, args[2]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::Realloc,
                    dst,
                    a: ptr_r,
                    b: new_sz,
                    c: al,
                });
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: db,
                        addr_reg: dst,
                    }));
                }
                Some(dst)
            }
            "__rux_rt_dealloc" | "alloc::dealloc" if args.len() >= 3 => {
                let ptr_r = self.lower_ptr_or_usize_vreg(args[0]);
                let sz = (self.eval_expr_cb)(self, args[1]);
                let al = (self.eval_expr_cb)(self, args[2]);
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::Dealloc,
                    dst: u16::MAX,
                    a: ptr_r,
                    b: sz,
                    c: al,
                });
                Some(0)
            }
            "Box::new" | "boxed::Box::new" if !args.is_empty() => {
                Some(self.lower_box_new(args[0], dest_base))
            }
            "Box::into_raw" | "boxed::Box::into_raw" if !args.is_empty() => {
                Some(self.lower_box_into_raw(args[0], dest_base))
            }
            "Box::from_raw" | "boxed::Box::from_raw" if !args.is_empty() => {
                let ptr_r = self.lower_ptr_or_usize_vreg(args[0]);
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: db,
                        addr_reg: ptr_r,
                    }));
                }
                Some(ptr_r)
            }
            "Box::as_ptr" | "Box::as_mut_ptr" | "boxed::Box::as_ptr" | "boxed::Box::as_mut_ptr"
                if !args.is_empty() =>
            {
                let (src_slot, _) = self
                    .resolve_smart_ptr_slot(args[0])
                    .unwrap_or((0, TypeId::UNKNOWN));
                let ptr_r = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: ptr_r,
                    ptr_slot: src_slot,
                }));
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                        dst_ptr_slot: db,
                        src_ptr_slot: src_slot,
                    }));
                }
                Some(ptr_r)
            }
            "Box::drop" | "boxed::Box::drop" if !args.is_empty() => {
                self.lower_explicit_smart_ptr_drop(args[0], StdSmartPtrKind::Box);
                Some(0)
            }
            "Arc::new" | "sync::Arc::new" if !args.is_empty() => {
                Some(self.lower_rc_arc_new(args[0], dest_base, true))
            }
            "Rc::new" | "rc::Rc::new" if !args.is_empty() => {
                Some(self.lower_rc_arc_new(args[0], dest_base, false))
            }
            "Arc::clone" | "sync::Arc::clone" if !args.is_empty() => {
                Some(self.lower_rc_arc_clone(args[0], dest_base, true))
            }
            "Rc::clone" | "rc::Rc::clone" if !args.is_empty() => {
                Some(self.lower_rc_arc_clone(args[0], dest_base, false))
            }
            "Arc::strong_count" | "sync::Arc::strong_count" if !args.is_empty() => {
                Some(self.lower_rc_arc_strong_count(args[0], true))
            }
            "Rc::strong_count" | "rc::Rc::strong_count" if !args.is_empty() => {
                Some(self.lower_rc_arc_strong_count(args[0], false))
            }
            "Arc::drop" | "sync::Arc::drop" if !args.is_empty() => {
                self.lower_explicit_smart_ptr_drop(args[0], StdSmartPtrKind::Arc);
                Some(0)
            }
            "Rc::drop" | "rc::Rc::drop" if !args.is_empty() => {
                self.lower_explicit_smart_ptr_drop(args[0], StdSmartPtrKind::Rc);
                Some(0)
            }
            "Vec::is_empty" | "String::is_empty" | "Vec::capacity" | "String::capacity"
                if !args.is_empty() =>
            {
                Some(self.lower_vec_is_empty_or_capacity(args[0], canon.ends_with("is_empty")))
            }
            "Vec::as_ptr"
            | "Vec::as_mut_ptr"
            | "vec::Vec::as_ptr"
            | "vec::Vec::as_mut_ptr"
            | "Array::as_ptr"
            | "Array::as_mut_ptr"
            | "String::as_ptr"
            | "string::String::as_ptr"
            | "str::as_ptr"
            | "str::as_mut_ptr"
                if !args.is_empty() =>
            {
                Some(self.lower_vec_or_array_as_ptr(args[0], dest_base))
            }
            _ => None,
        }
    }

    fn lower_vec_or_array_as_ptr(&mut self, receiver: ExprId, dest_base: Option<u16>) -> u16 {
        let ptr_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
        let (bslot, bty) = if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, receiver)
        {
            (slot, ty.strip_ref())
        } else if let Some((ind_ptr, bare_ty)) = self.resolve_indirect_target(receiver) {
            let clean_ty = bare_ty.strip_ref();
            if matches!(clean_ty.classify(), TypeKind::Array(_, _) | TypeKind::ArrayI32(_)) {
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot: ptr_slot,
                    src_ptr_slot: ind_ptr,
                }));
                let dst = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst,
                    ptr_slot,
                }));
                return dst;
            }
            let slots = self.agg_type_slots(clean_ty).max(4);
            let tmp = self.alloc_agg(slots);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: tmp,
                ptr_slot: ind_ptr,
                slot_count: slots,
            }));
            (tmp, clean_ty)
        } else {
            let raw_ty = self.resolve_val_ty(receiver);
            let ety = if matches!(raw_ty, TypeId::STR | TypeId::BYTES) {
                raw_ty
            } else {
                raw_ty.strip_ref()
            };
            let slots = self.agg_type_slots(ety).max(4);
            let tmp = self.alloc_agg(slots);
            let _ = (self.eval_agg_cb)(self, receiver, tmp, ety);
            (tmp, ety)
        };
        if matches!(
            bty.classify(),
            TypeKind::Array(_, _) | TypeKind::ArrayI32(_)
        ) {
            self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot,
                base_slot: bslot,
                index_reg: 0,
                has_index: false,
            }));
        } else {
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfVecElem {
                ptr_slot,
                vec_slot: bslot,
                index_reg: zr,
                stride_slots: 1,
            }));
        }
        let dst = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst,
            ptr_slot,
        }));
        dst
    }

    fn lower_vec_is_empty_or_capacity(&mut self, receiver: ExprId, is_empty: bool) -> u16 {
        let mut tmp_drop: Option<(TypeId, u16)> = None;
        let bslot = if let Some((slot, bty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, receiver)
        {
            if let TypeKind::ArrayI32(n) | TypeKind::Array(_, n) = bty.classify() {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: if is_empty { (n == 0) as i32 } else { n as i32 },
                });
                return d;
            }
            slot
        } else {
            let ety = self.resolve_val_ty(receiver).strip_ref();
            let slots = self.agg_type_slots(ety).max(4);
            let tmp = self.alloc_agg(slots);
            let _ = (self.eval_agg_cb)(self, receiver, tmp, ety);
            tmp_drop = Some((ety, tmp));
            tmp
        };
        let v = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: v,
            base_slot: bslot + if is_empty { 2 } else { 3 },
            index_reg: 0,
            has_index: false,
        });
        if let Some((tmp_ty, tmp_slot)) = tmp_drop {
            if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                (self.emit_drop_cb)(self, res, 0);
            }
        }
        if is_empty {
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            let out = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: out,
                lhs: v,
                rhs: zr,
            });
            out
        } else {
            v
        }
    }

    fn resolve_val_ty(&self, eid: ExprId) -> TypeId {
        self.infer_expr_agg_info(eid)
            .map(|(t, _)| t)
            .or_else(|| self.infer_expr_scalar_ty(eid, 0))
            .unwrap_or_else(|| match self.table.pod.expr_node(eid).map(|(v, _)| v) {
                Some(ExprView::StrLit(_)) => TypeId::STR,
                Some(ExprView::ByteStrLit(_)) => TypeId::BYTES,
                Some(ExprView::BoolLit(_)) => TypeId::BOOL,
                _ => TypeId::I32,
            })
    }

    fn store_value_at_ptr(&mut self, ptr_slot: u16, byte_off: u32, eid: ExprId, val_ty: TypeId) {
        let bare = val_ty.strip_ref();
        if self.is_agg_ty(bare) {
            let slots = self.agg_type_slots(bare).max(1);
            let tmp = self.alloc_agg(slots);
            let _ = (self.eval_agg_cb)(self, eid, tmp, bare);
            let dst_p = if byte_off == 0 {
                ptr_slot
            } else {
                let p = self.alloc_agg(2);
                self.emit_offset_bytes(p, ptr_slot, byte_off as i32, 0, 1, false);
                p
            };
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: dst_p,
                src_slot: tmp,
                slot_count: slots,
            }));
        } else if bare.is_float() {
            let vr = (self.eval_expr_cb)(self, eid);
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot,
                byte_offset: byte_off,
                src: vr,
                is_f64: bare == TypeId::F64,
            }));
        } else {
            let vr = (self.eval_expr_cb)(self, eid);
            let w = self.resolve_type_layout(bare).0.clamp(1, 8) as u8;
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot,
                byte_offset: byte_off,
                src: vr,
                width_bytes: w,
            }));
        }
    }

    fn lower_box_new(&mut self, val_expr: ExprId, dest_base: Option<u16>) -> u16 {
        let val_ty = self.resolve_val_ty(val_expr);
        let (raw_sz, raw_al) = self.resolve_type_layout(val_ty);
        let eff_sz = raw_sz.max(1) as u64;
        let eff_al = raw_al.max(1) as u64;
        let sz_r = self.emit_imm64(eff_sz);
        let al_r = self.emit_imm64(eff_al);
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Alloc,
            dst: ptr_reg,
            a: sz_r,
            b: al_r,
            c: u16::MAX,
        });
        let ptr_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: ptr_slot,
            addr_reg: ptr_reg,
        }));
        self.store_value_at_ptr(ptr_slot, 0, val_expr, val_ty);
        ptr_reg
    }

    fn resolve_smart_ptr_slot(&mut self, arg: ExprId) -> Option<(u16, TypeId)> {
        if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, arg)
        {
            return Some((slot, ty));
        }
        let slot = self.alloc_agg(2);
        let ty = self.lower_raw_ptr_into_slot(arg, slot)?;
        Some((slot, ty))
    }

    fn lower_box_into_raw(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let (src_slot, ty) = self.resolve_smart_ptr_slot(arg).unwrap_or((0, TypeId::UNKNOWN));
        let dst = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst,
            ptr_slot: src_slot,
        }));
        if let Some(db) = dest_base {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot: db,
                src_ptr_slot: src_slot,
            }));
        }
        if let Some(sym) = self.root_var_sym(arg) {
            self.mark_sym_moved_and_zero(sym, src_slot, ty);
        }
        dst
    }

    fn lower_rc_arc_new(&mut self, val_expr: ExprId, dest_base: Option<u16>, is_atomic: bool) -> u16 {
        let _ = is_atomic;
        let val_ty = self.resolve_val_ty(val_expr);
        let (total_sz, eff_al, val_off) = self.rc_arc_layout(val_ty);
        let sz_r = self.emit_imm64(total_sz as u64);
        let al_r = self.emit_imm64(eff_al as u64);
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Alloc,
            dst: ptr_reg,
            a: sz_r,
            b: al_r,
            c: u16::MAX,
        });
        let ptr_slot = dest_base.unwrap_or_else(|| self.alloc_agg(2));
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: ptr_slot,
            addr_reg: ptr_reg,
        }));
        let one = self.emit_imm64(1);
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset: 0,
            src: one,
            width_bytes: 8,
        }));
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset: 8,
            src: one,
            width_bytes: 8,
        }));
        self.store_value_at_ptr(ptr_slot, val_off, val_expr, val_ty);
        ptr_reg
    }

    fn lower_rc_arc_clone(&mut self, arg: ExprId, dest_base: Option<u16>, is_atomic: bool) -> u16 {
        let (src_slot, _) = self.resolve_smart_ptr_slot(arg).unwrap_or((0, TypeId::UNKNOWN));
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: ptr_reg,
            ptr_slot: src_slot,
        }));
        let l_skip = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ptr_reg,
            target_label: l_skip,
        });
        let one = self.emit_imm64(1);
        if is_atomic {
            let old_r = self.alloc_reg();
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Rmw {
                op: AtomicRmwOp::Add,
                dst_old: old_r,
                ptr_slot: src_slot,
                val_reg: one,
                width_bytes: 8,
                ordering: AtomicOrdering::Relaxed,
            }));
        } else {
            let cur = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: cur,
                ptr_slot: src_slot,
                byte_offset: 0,
                width_bytes: 8,
                signed: false,
            }));
            let next = self.alloc_reg();
            self.insts.push(MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: next,
                lhs: cur,
                rhs: one,
            });
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: src_slot,
                byte_offset: 0,
                src: next,
                width_bytes: 8,
            }));
        }
        self.insts.push(MirInst::Label(l_skip));
        if let Some(db) = dest_base {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot: db,
                src_ptr_slot: src_slot,
            }));
        }
        ptr_reg
    }

    fn lower_rc_arc_strong_count(&mut self, arg: ExprId, is_atomic: bool) -> u16 {
        let (src_slot, _) = self.resolve_smart_ptr_slot(arg).unwrap_or((0, TypeId::UNKNOWN));
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: ptr_reg,
            ptr_slot: src_slot,
        }));
        let out_slot = self.alloc_agg(2);
        let zr = self.emit_imm64(0);
        self.insts.push(MirInst::StackStore64 {
            base_slot: out_slot,
            index_reg: 0,
            has_index: false,
            src: zr,
        });
        let l_skip = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ptr_reg,
            target_label: l_skip,
        });
        let cnt = self.alloc_reg();
        if is_atomic {
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Load {
                dst: cnt,
                ptr_slot: src_slot,
                width_bytes: 8,
                ordering: AtomicOrdering::Acquire,
            }));
        } else {
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: cnt,
                ptr_slot: src_slot,
                byte_offset: 0,
                width_bytes: 8,
                signed: false,
            }));
        }
        self.insts.push(MirInst::StackStore64 {
            base_slot: out_slot,
            index_reg: 0,
            has_index: false,
            src: cnt,
        });
        self.insts.push(MirInst::Label(l_skip));
        let res = self.alloc_reg();
        self.insts.push(MirInst::StackLoad64 {
            dst: res,
            base_slot: out_slot,
            index_reg: 0,
            has_index: false,
        });
        res
    }

    fn lower_explicit_smart_ptr_drop(&mut self, arg: ExprId, kind: StdSmartPtrKind) {
        let (src_slot, ty) = self.resolve_smart_ptr_slot(arg).unwrap_or((0, TypeId::UNKNOWN));
        let inner_ty = ty
            .strip_one_raw_ptr()
            .map(|(t, _)| t)
            .unwrap_or(TypeId::I32);
        self.emit_std_smart_ptr_drop(src_slot, kind, inner_ty);
    }
}
