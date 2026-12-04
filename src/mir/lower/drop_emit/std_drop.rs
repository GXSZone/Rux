//! Wave C2 smart-pointer (`Box`, `Arc`, `Rc`) drop emission and `catch_unwind`
//! RAII unwind-chain registration helpers for [super::super::super::fn_ctx::FnLowerer].

use crate::core::ext_meta::StdTierMode;
use crate::core::{BinaryOp, SymbolId, TypeId};
use crate::mir::drop_lower::{DropEntry, DropResource, StdSmartPtrKind};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirFunction, MirInst, MirOptStats, MirPtrOp, StdRtOp,
};

#[inline]
fn align_up_usize(val: u32, align: u32) -> u32 {
    let a = align.max(1);
    val.div_ceil(a).saturating_mul(a)
}

impl<'a> FnLowerer<'a> {
    /// Returns `true` when `MirInst::StdRt` emission is enabled for this crate.
    #[inline]
    pub(in crate::mir) fn std_rt_enabled(&self) -> bool {
        let ext = self.table.cold.pools().ext.view();
        if ext.std_mode == Some(StdTierMode::NoStd) {
            return false;
        }
        if ext.std_mode == Some(StdTierMode::StdTiered) && ext.std_mask.is_empty() {
            return false;
        }
        true
    }

    /// Emits `LoadImm64` for a `usize` constant.
    pub(in crate::mir::lower) fn emit_imm64(&mut self, val: u64) -> u16 {
        let dst = self.alloc_reg();
        self.insts.push(MirInst::LoadImm64 {
            dst,
            lo: val as u32,
            hi: (val >> 32) as u32,
        });
        dst
    }

    /// Computes `(total_bytes, align, val_byte_offset)` for a refcounted `RcBox`/`ArcInner`.
    pub(in crate::mir::lower) fn rc_arc_layout(&self, val_ty: TypeId) -> (u32, u32, u32) {
        let (vsz, val) = self.resolve_type_layout(val_ty);
        let eff_al = val.max(8);
        let val_off = align_up_usize(16, eff_al);
        let total_sz = val_off.saturating_add(vsz.max(1)).max(16);
        (total_sz, eff_al, val_off)
    }

    /// Synthesizes a 1-arg drop thunk `fn(obj_ptr: *mut Self)` for `UnwindPush` on `Box`/`Arc`/`Rc`.
    pub(in crate::mir::lower) fn synthesize_smart_ptr_drop_thunk(
        &mut self,
        kind: StdSmartPtrKind,
        struct_idx: usize,
        inner_ty: TypeId,
    ) -> String {
        let tag = match kind {
            StdSmartPtrKind::Box => "box",
            StdSmartPtrKind::Arc => "arc",
            StdSmartPtrKind::Rc => "rc",
        };
        let sym_name = format!("__rux_unwind_drop_{tag}_{struct_idx}_{}", inner_ty.0);
        if self.extra_fns.iter().any(|f| f.symbol_name == sym_name) {
            return sym_name;
        }
        let (eff_sz, eff_al, _) = match kind {
            StdSmartPtrKind::Box => {
                let (sz, al) = self.resolve_type_layout(inner_ty);
                (sz.max(1), al.max(1), 0u32)
            }
            StdSmartPtrKind::Arc | StdSmartPtrKind::Rc => self.rc_arc_layout(inner_ty),
        };
        let mut insts = vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 2,
            }),
            MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst: 0,
                ptr_slot: 2,
            }),
            MirInst::JumpIfZero {
                cond_reg: 0,
                target_label: 1,
            },
        ];
        if matches!(kind, StdSmartPtrKind::Arc) {
            insts.push(MirInst::LoadImm64 { dst: 1, lo: 1, hi: 0 });
            insts.push(MirInst::AtomicOp(MirAtomicOp::Rmw {
                op: AtomicRmwOp::Sub,
                dst_old: 2,
                ptr_slot: 2,
                val_reg: 1,
                width_bytes: 8,
                ordering: AtomicOrdering::Release,
            }));
            insts.push(MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 3,
                lhs: 2,
                rhs: 1,
            });
            insts.push(MirInst::JumpIfZero {
                cond_reg: 3,
                target_label: 1,
            });
        } else if matches!(kind, StdSmartPtrKind::Rc) {
            insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 2,
                ptr_slot: 2,
                byte_offset: 0,
                width_bytes: 8,
                signed: false,
            }));
            insts.push(MirInst::LoadImm64 { dst: 1, lo: 1, hi: 0 });
            insts.push(MirInst::BinOp64 {
                op: BinaryOp::UGt,
                dst: 3,
                lhs: 2,
                rhs: 1,
            });
            insts.push(MirInst::JumpIfZero {
                cond_reg: 3,
                target_label: 0,
            });
            insts.push(MirInst::BinOp64 {
                op: BinaryOp::Sub,
                dst: 4,
                lhs: 2,
                rhs: 1,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: 2,
                byte_offset: 0,
                src: 4,
                width_bytes: 8,
            }));
            insts.push(MirInst::Jump(1));
            insts.push(MirInst::Label(0));
        }
        insts.extend([
            MirInst::LoadImm64 { dst: 5, lo: eff_sz, hi: 0 },
            MirInst::LoadImm64 { dst: 6, lo: eff_al, hi: 0 },
            MirInst::StdRt {
                op: StdRtOp::Dealloc,
                dst: u16::MAX,
                a: 0,
                b: 5,
                c: 6,
            },
            MirInst::Label(1),
            MirInst::LoadImm { dst: 7, imm: 0 },
            MirInst::Ret { src: 7 },
        ]);
        self.extra_fns.push(MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name: sym_name.clone(),
            agg_slots: 4,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(), debug_meta: None,
        });
        sym_name
    }

    /// Resolves `Drop` thunk function symbol name for `res` when `catch_unwind` is reachable.
    pub(in crate::mir) fn emit_unwind_push_for_drop(
        &mut self,
        res: DropResource,
    ) -> Option<u16> {
        if !self.catch_unwind_reachable || !self.std_rt_enabled() {
            return None;
        }
        let drop_fn_name = match res {
            DropResource::UserDrop { drop_fn_sym, .. } => {
                let (ct, cprefix, f) = self.resolve_ast_callee(drop_fn_sym)?;
                let raw = ct.symbols.resolve(f.name);
                match cprefix {
                    Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                    _ => raw.to_string(),
                }
            }
            DropResource::StdSmartPtr { kind, struct_idx, inner_ty, .. } => {
                self.synthesize_smart_ptr_drop_thunk(kind, struct_idx, inner_ty)
            }
            _ => return None,
        };

        let fn_idx = self.intern_callee(&drop_fn_name) as u32;
        let fn_slot = self.alloc_agg(2);
        self.insts.push(MirInst::FnAddr {
            dst_slot: fn_slot,
            fn_idx,
        });
        let drop_fn_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: drop_fn_reg,
            ptr_slot: fn_slot,
        }));

        let obj_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
            ptr_slot: obj_slot,
            base_slot: res.base_slot(),
            index_reg: 0,
            has_index: false,
        }));
        let obj_ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: obj_ptr_reg,
            ptr_slot: obj_slot,
        }));

        let tok_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::UnwindPush,
            dst: tok_reg,
            a: drop_fn_reg,
            b: obj_ptr_reg,
            c: u16::MAX,
        });
        let tok_slot = self.alloc_agg(2);
        self.insts.push(MirInst::StackStore64 {
            base_slot: tok_slot,
            index_reg: 0,
            has_index: false,
            src: tok_reg,
        });
        Some(tok_slot)
    }

    /// Emits `StdRtOp::UnwindPop` for `entry.unwind_token_slot` and zeroes the token slot.
    #[inline]
    pub(in crate::mir) fn emit_unwind_pop_entry(&mut self, entry: DropEntry) {
        if let Some(tok_slot) = entry.unwind_token_slot {
            self.emit_unwind_pop_token_slot(tok_slot);
        }
    }

    /// Emits `StdRtOp::UnwindPop` for `tok_slot` and zeroes it to prevent double-pop.
    pub(in crate::mir) fn emit_unwind_pop_token_slot(&mut self, tok_slot: u16) {
        let tok_reg = self.alloc_reg();
        self.insts.push(MirInst::StackLoad64 {
            dst: tok_reg,
            base_slot: tok_slot,
            index_reg: 0,
            has_index: false,
        });
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::UnwindPop,
            dst: u16::MAX,
            a: tok_reg,
            b: u16::MAX,
            c: u16::MAX,
        });
        let zr = self.emit_imm64(0);
        self.insts.push(MirInst::StackStore64 {
            base_slot: tok_slot,
            index_reg: 0,
            has_index: false,
            src: zr,
        });
    }

    /// Detects `Box<T>` / `Arc<T>` / `Rc<T>` structs when no monomorphized `UserDrop` fn exists.
    pub(in crate::mir) fn std_smart_ptr_drop_resource(
        &self,
        base_slot: u16,
        struct_idx: usize,
    ) -> Option<DropResource> {
        if !self.std_rt_enabled() {
            return None;
        }
        let sdef = self.table.structs.get(struct_idx)?;
        let raw = self.table.symbols.resolve(sdef.name);
        let short = raw.rsplit("::").next().unwrap_or(raw);
        let base = if let Some(rest) = short.strip_prefix("__") {
            rest.split('_').next().unwrap_or(short)
        } else {
            short
        };
        let kind = match base {
            "Box" => StdSmartPtrKind::Box,
            "Arc" => StdSmartPtrKind::Arc,
            "Rc" => StdSmartPtrKind::Rc,
            _ => return None,
        };
        let inner_ty = sdef
            .fields
            .first()
            .and_then(|f| f.ty.strip_one_raw_ptr())
            .map(|(pt, _)| pt)
            .filter(|&pt| !matches!(pt, TypeId::U8 | TypeId::UNIT | TypeId::UNKNOWN))
            .unwrap_or(TypeId::I32);
        Some(DropResource::StdSmartPtr {
            base_slot,
            kind,
            struct_idx,
            inner_ty,
        })
    }
}
