//! Smart-pointer (`Box`, `Arc`, `Rc`) drop-time cleanup emission
//! for [super::super::super::fn_ctx::FnLowerer].

use crate::core::{BinaryOp, TypeId};
use crate::mir::drop_lower::StdSmartPtrKind;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    AtomicOrdering, AtomicRmwOp, CallArgEntry, MirAtomicOp, MirInst, MirPtrOp, StdRtOp,
};

const VM_VTABLE_TAG_I32: i32 = -0x4000_0000;

impl<'a> FnLowerer<'a> {
    /// Emits runtime deallocation (and atomic/non-atomic refcount decrement) for `Box`/`Arc`/`Rc`.
    pub(in crate::mir) fn emit_std_smart_ptr_drop(
        &mut self,
        base_slot: u16,
        kind: StdSmartPtrKind,
        inner_ty: TypeId,
    ) {
        if kind == StdSmartPtrKind::Box && inner_ty.is_dyn_trait() {
            self.emit_box_dyn_drop(base_slot);
            return;
        }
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

    /// Emits polymorphic `drop_fn` dispatch + heap deallocation for `Box<dyn Trait>`
    /// across both `MirVm` (`VM_VTABLE_TAG`) and native `.rodata` PIC vtables.
    pub(in crate::mir) fn emit_box_dyn_drop(&mut self, base_slot: u16) {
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

        let vt_slot = base_slot + 2;
        let vt_hi = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: vt_hi,
            base_slot: vt_slot + 1,
            index_reg: 0,
            has_index: false,
        });
        let vm_tag_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: vm_tag_r,
            imm: VM_VTABLE_TAG_I32,
        });
        let is_vm_r = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: is_vm_r,
            lhs: vt_hi,
            rhs: vm_tag_r,
        });
        let l_native = self.alloc_label();
        let l_zero = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_vm_r,
            target_label: l_native,
        });

        let drop_specs: Vec<(u32, String)> = self
            .table
            .cold
            .pools()
            .vtable_specs
            .iter()
            .enumerate()
            .filter_map(|(idx, vt)| {
                vt.drop_fn_name.map(|sym| {
                    let raw = self.table.symbols.resolve(sym);
                    let qname = if let Some(pfx) =
                        self.module_prefix.filter(|p| !p.is_empty() && !raw.contains("::"))
                    {
                        format!("{pfx}::{raw}")
                    } else {
                        raw.to_string()
                    };
                    (self.vtable_base_offset.saturating_add(idx as u32), qname)
                })
            })
            .collect();
        let l_vm_dealloc = self.alloc_label();
        if !drop_specs.is_empty() {
            let vt_lo = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: vt_lo,
                base_slot: vt_slot,
                index_reg: 0,
                has_index: false,
            });
            for (vt_idx, drop_name) in drop_specs {
                let l_next = self.alloc_label();
                let exp = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: exp,
                    imm: vt_idx as i32,
                });
                let eq = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst: eq,
                    lhs: vt_lo,
                    rhs: exp,
                });
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: eq,
                    target_label: l_next,
                });
                let callee_idx = self.intern_callee(&drop_name);
                let arg_start = self.call_args_pool.len() as u32;
                self.call_args_pool.push(CallArgEntry::new(
                    base_slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                ));
                let drop_ret = self.alloc_reg();
                self.insts.push(MirInst::Call {
                    dst: drop_ret,
                    callee_idx,
                    arg_start,
                    arg_count: 1,
                    ret_flags: 0,
                });
                self.insts.push(MirInst::Jump(l_vm_dealloc));
                self.insts.push(MirInst::Label(l_next));
            }
        }
        self.insts.push(MirInst::Label(l_vm_dealloc));
        let one_sz = self.emit_imm64(1);
        let one_al = self.emit_imm64(1);
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Dealloc,
            dst: u16::MAX,
            a: ptr_reg,
            b: one_sz,
            c: one_al,
        });
        self.insts.push(MirInst::Jump(l_zero));

        self.insts.push(MirInst::Label(l_native));
        let drop_rel = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: drop_rel,
            ptr_slot: vt_slot,
            byte_offset: 16,
            width_bytes: 8,
            signed: true,
        }));
        let l_native_dealloc = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: drop_rel,
            target_label: l_native_dealloc,
        });
        let vt_base_r = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: vt_base_r,
            ptr_slot: vt_slot,
        }));
        let drop_addr_r = self.alloc_reg();
        self.insts.push(MirInst::BinOp64 {
            op: BinaryOp::Add,
            dst: drop_addr_r,
            lhs: vt_base_r,
            rhs: drop_rel,
        });
        let drop_fn_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: drop_fn_slot,
            addr_reg: drop_addr_r,
        }));
        let n_arg_start = self.call_args_pool.len() as u32;
        self.call_args_pool.push(CallArgEntry::new(
            base_slot,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        ));
        let n_drop_ret = self.alloc_reg();
        self.insts.push(MirInst::CallIndirect {
            dst: n_drop_ret,
            fn_ptr_slot: drop_fn_slot,
            arg_start: n_arg_start,
            arg_count: 1,
            ret_flags: 0,
        });

        self.insts.push(MirInst::Label(l_native_dealloc));
        let sz_r = self.emit_vtable_clamped_u64(vt_slot, 0);
        let al_r = self.emit_vtable_clamped_u64(vt_slot, 8);
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Dealloc,
            dst: u16::MAX,
            a: ptr_reg,
            b: sz_r,
            c: al_r,
        });

        self.insts.push(MirInst::Label(l_zero));
        let z64 = self.emit_imm64(0);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: base_slot,
            addr_reg: z64,
        }));
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: vt_slot,
            addr_reg: z64,
        }));
        self.insts.push(MirInst::Label(l_skip));
    }

    fn emit_vtable_clamped_u64(&mut self, vt_slot: u16, byte_offset: u32) -> u16 {
        let raw = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: raw,
            ptr_slot: vt_slot,
            byte_offset,
            width_bytes: 8,
            signed: false,
        }));
        let one = self.emit_imm64(1);
        let zr = self.emit_imm64(0);
        let is_zero = self.alloc_reg();
        self.insts.push(MirInst::BinOp64 {
            op: BinaryOp::Eq,
            dst: is_zero,
            lhs: raw,
            rhs: zr,
        });
        let out = self.alloc_reg();
        self.insts.push(MirInst::Select {
            dst: out,
            cond_reg: is_zero,
            true_val: one,
            false_val: raw,
        });
        out
    }
}
