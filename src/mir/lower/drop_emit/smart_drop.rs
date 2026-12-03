//! Smart-pointer (`Box`, `Arc`, `Rc`) drop-time cleanup emission
//! for [super::super::super::fn_ctx::FnLowerer].

use crate::core::{BinaryOp, TypeId};
use crate::mir::drop_lower::StdSmartPtrKind;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirInst, MirPtrOp, StdRtOp};

impl<'a> FnLowerer<'a> {
    /// Emits runtime deallocation (and atomic/non-atomic refcount decrement) for `Box`/`Arc`/`Rc`.
    pub(in crate::mir) fn emit_std_smart_ptr_drop(
        &mut self,
        base_slot: u16,
        kind: StdSmartPtrKind,
        inner_ty: TypeId,
    ) {
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: ptr_reg,
            ptr_slot: base_slot,
        }));
        let l_skip = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ptr_reg,
            target_label: l_skip,
        });

        let (eff_sz, eff_al, val_off) = match kind {
            StdSmartPtrKind::Box => {
                let (sz, al) = self.resolve_type_layout(inner_ty);
                (sz.max(1), al.max(1), 0u32)
            }
            StdSmartPtrKind::Arc | StdSmartPtrKind::Rc => self.rc_arc_layout(inner_ty),
        };

        let l_dealloc = self.alloc_label();
        match kind {
            StdSmartPtrKind::Box => {}
            StdSmartPtrKind::Arc => {
                let one = self.emit_imm64(1);
                let prev = self.alloc_reg();
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Rmw {
                    op: AtomicRmwOp::Sub,
                    dst_old: prev,
                    ptr_slot: base_slot,
                    val_reg: one,
                    width_bytes: 8,
                    ordering: AtomicOrdering::Release,
                }));
                let is_last = self.alloc_reg();
                self.insts.push(MirInst::BinOp64 {
                    op: BinaryOp::Eq,
                    dst: is_last,
                    lhs: prev,
                    rhs: one,
                });
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: is_last,
                    target_label: l_skip,
                });
                let _ = l_dealloc;
            }
            StdSmartPtrKind::Rc => {
                let cur = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                    dst: cur,
                    ptr_slot: base_slot,
                    byte_offset: 0,
                    width_bytes: 8,
                    signed: false,
                }));
                let one = self.emit_imm64(1);
                let more_than_one = self.alloc_reg();
                self.insts.push(MirInst::BinOp64 {
                    op: BinaryOp::UGt,
                    dst: more_than_one,
                    lhs: cur,
                    rhs: one,
                });
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: more_than_one,
                    target_label: l_dealloc,
                });
                let next = self.alloc_reg();
                self.insts.push(MirInst::BinOp64 {
                    op: BinaryOp::Sub,
                    dst: next,
                    lhs: cur,
                    rhs: one,
                });
                self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                    ptr_slot: base_slot,
                    byte_offset: 0,
                    src: next,
                    width_bytes: 8,
                }));
                self.insts.push(MirInst::Jump(l_skip));
                self.insts.push(MirInst::Label(l_dealloc));
            }
        }

        if let Some(inner_res) = self.drop_resource_for_ty_depth(0, inner_ty, 1) {
            let slots = self.agg_type_slots(inner_ty).max(1);
            let tmp_inner = self.alloc_agg(slots);
            let src_p = if val_off == 0 {
                base_slot
            } else {
                let p = self.alloc_agg(2);
                self.emit_offset_bytes(p, base_slot, val_off as i32, 0, 1, false);
                p
            };
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: tmp_inner,
                ptr_slot: src_p,
                slot_count: slots,
            }));
            if let Some(moved_res) = self.drop_resource_for_ty_depth(tmp_inner, inner_ty, 1) {
                (self.emit_drop_cb)(self, moved_res, 1);
            } else {
                let _ = inner_res;
            }
        }

        let sz_r = self.emit_imm64(eff_sz as u64);
        let al_r = self.emit_imm64(eff_al as u64);
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Dealloc,
            dst: u16::MAX,
            a: ptr_reg,
            b: sz_r,
            c: al_r,
        });

        self.insts.push(MirInst::Label(l_skip));
        let zr = self.emit_imm64(0);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: base_slot,
            addr_reg: zr,
        }));
    }
}
