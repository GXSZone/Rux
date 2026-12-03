//! Callee-side x86-64 C ABI parameter & return unpacking for `extern "C" fn` definitions.

use super::super::enc::{
    emit_mov_rr32, emit_mov_rr64, store_vreg, PhysReg, EAX,
};
use super::super::fp::FrameLayout;
use super::{sysv64, win64};
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::AbiKind;
use crate::isa::CAbiEmitContext;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirFloatOp, MirFunction, MirInst, MirPtrOp};

enum CalleeLocs {
    Win64(Vec<win64::Win64ParamLoc>, Option<PhysReg>),
    SysV64(Vec<sysv64::SysVParamLoc>, Option<PhysReg>),
}

/// Precomputed C ABI parameter/return unpacking state for `extern "C" fn` definitions.
pub(in crate::isa::x86_64) struct CAbiCalleeState {
    sig: CAbiSignature,
    locs: CalleeLocs,
    param_staging: Vec<Option<u16>>,
    sret_ptr_slot: Option<u16>,
    ret_staging_slot: Option<u16>,
    extra_agg_slots: usize,
}

impl CAbiCalleeState {
    pub(in crate::isa::x86_64) fn new(
        mf: &MirFunction,
        abi: AbiKind,
        ctx: CAbiEmitContext<'_>,
        base_agg_slots: usize,
    ) -> Option<Self> {
        let sig_idx = mf.c_abi_sig_idx?;
        let sig = ctx.c_abi_sigs.get(sig_idx as usize)?.clone();
        if !sig.abi.is_c_abi() {
            return None;
        }
        let locs = match abi {
            AbiKind::Win64 => {
                let (l, sreg) = win64::compute_win64_param_locs(&sig);
                CalleeLocs::Win64(l, sreg)
            }
            _ => {
                let (l, sreg) = sysv64::compute_sysv64_param_locs(&sig);
                CalleeLocs::SysV64(l, sreg)
            }
        };

        let param_count = sig.params.len();
        let mut cur_slot = base_agg_slots;
        let mut param_staging = vec![None; param_count];
        let mut sret_ptr_slot = None;
        let mut ret_staging_slot = None;

        for &inst in &mf.insts {
            if let MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot,
                param_idx,
            }) = inst
            {
                let idx = param_idx as usize;
                if idx == param_count {
                    if sig.has_sret() {
                        sret_ptr_slot = Some(ptr_slot);
                    } else if ret_staging_slot.is_none() {
                        ret_staging_slot = Some(cur_slot as u16);
                        cur_slot += 4;
                    }
                } else if idx < param_count && param_staging[idx].is_none() {
                    let needs_staging = match sig.params[idx] {
                        CAbiArgClass::PairGp { .. }
                        | CAbiArgClass::MixedGpFp { .. }
                        | CAbiArgClass::DirectFp { .. } => true,
                        CAbiArgClass::DirectGp { bytes } if bytes < 8 => true,
                        _ => false,
                    };
                    if needs_staging {
                        param_staging[idx] = Some(cur_slot as u16);
                        cur_slot += 4;
                    }
                }
            }
        }

        Some(Self {
            sig,
            locs,
            param_staging,
            sret_ptr_slot,
            ret_staging_slot,
            extra_agg_slots: cur_slot - base_agg_slots,
        })
    }

    #[inline]
    pub(in crate::isa::x86_64) fn extra_agg_slots(&self) -> usize {
        self.extra_agg_slots
    }

    pub(in crate::isa::x86_64) fn has_stack_params(&self, mir: &[MirInst]) -> bool {
        match &self.locs {
            CalleeLocs::Win64(l, _) => win64::win64_has_stack_params(mir, l),
            CalleeLocs::SysV64(l, _) => sysv64::sysv64_has_stack_params(mir, l),
        }
    }

    /// Emits a contiguous run of `LoadParam*` instructions safely before `LEAF_POOL` reg overwrites.
    pub(in crate::isa::x86_64) fn try_emit_param_group(
        &self,
        code: &mut Vec<u8>,
        plan: &RegAllocPlan,
        pool: &[PhysReg],
        layout: &FrameLayout,
        insts: &[MirInst],
    ) -> usize {
        let mut count = 0usize;
        let mut ptr_items = Vec::new();
        let mut fp_items = Vec::new();
        let mut gp_items = Vec::new();

        for &inst in insts {
            match inst {
                MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx,
                }) => {
                    ptr_items.push((ptr_slot, param_idx));
                    count += 1;
                }
                MirInst::FloatOp(MirFloatOp::LoadParam {
                    dst,
                    param_idx,
                    is_f64,
                }) => {
                    fp_items.push((dst, param_idx, is_f64));
                    count += 1;
                }
                MirInst::LoadParam { dst, param_idx } => {
                    gp_items.push((dst, param_idx, false));
                    count += 1;
                }
                MirInst::LoadParam64 { dst, param_idx } => {
                    gp_items.push((dst, param_idx, true));
                    count += 1;
                }
                _ => break,
            }
        }
        if count == 0 {
            return 0;
        }

        // 1. Emit FP and aggregate/pointer param loads first (they do not overwrite LEAF_POOL GP regs).
        for (dst, param_idx, is_f64) in fp_items {
            self.emit_load_param_fp(code, plan, layout, dst, param_idx, is_f64);
        }
        for (ptr_slot, param_idx) in ptr_items {
            self.emit_load_param_ptr(code, layout, ptr_slot, param_idx);
        }

        // 2. Partition GP scalar params into parallel reg-to-reg moves vs stack/spill stores.
        let mut reg_moves: Vec<(u16, PhysReg, PhysReg, bool)> = Vec::new();
        let mut deferred: Vec<(u16, u8, bool)> = Vec::new();
        for (dst, param_idx, is_64) in gp_items {
            let src_reg = self.gp_reg_for_scalar_param(param_idx);
            match (src_reg, plan.loc_of(dst)) {
                (Some(src_phys), RegLocation::Phys(idx)) => {
                    let dst_phys = pool[idx as usize];
                    let zero_ext = !is_64 && plan.is_wide_vreg(dst);
                    if dst_phys.hw != src_phys.hw || dst_phys.ext != src_phys.ext || zero_ext {
                        reg_moves.push((dst, dst_phys, src_phys, is_64));
                    }
                }
                _ => deferred.push((dst, param_idx, is_64)),
            }
        }

        let mut stack_only = Vec::new();
        for (dst, param_idx, is_64) in deferred {
            if self.gp_reg_for_scalar_param(param_idx).is_some() {
                self.emit_load_scalar_param(code, plan, pool, layout, dst, param_idx, is_64);
            } else {
                stack_only.push((dst, param_idx, is_64));
            }
        }

        while !reg_moves.is_empty() {
            let ready = reg_moves.iter().enumerate().position(|(i, m)| {
                !reg_moves
                    .iter()
                    .enumerate()
                    .any(|(j, o)| j != i && o.2.hw == m.1.hw && o.2.ext == m.1.ext)
            });
            if let Some(idx) = ready {
                let (dst_vreg, dst_phys, src_phys, is_64) = reg_moves.swap_remove(idx);
                if is_64 {
                    emit_mov_rr64(code, dst_phys, src_phys);
                } else if dst_phys.hw == src_phys.hw && dst_phys.ext == src_phys.ext {
                    store_vreg(code, plan, pool, layout.cs_bytes, dst_vreg, src_phys);
                } else {
                    emit_mov_rr32(code, dst_phys, src_phys);
                }
            } else {
                let pivot = reg_moves[0].2;
                let any_64 = reg_moves
                    .iter()
                    .any(|m| m.2.hw == pivot.hw && m.2.ext == pivot.ext && m.3);
                if any_64 {
                    emit_mov_rr64(code, EAX, pivot);
                } else {
                    emit_mov_rr32(code, EAX, pivot);
                }
                for m in &mut reg_moves {
                    if m.2.hw == pivot.hw && m.2.ext == pivot.ext {
                        m.2 = EAX;
                    }
                }
            }
        }

        for (dst, param_idx, is_64) in stack_only {
            self.emit_load_scalar_param(code, plan, pool, layout, dst, param_idx, is_64);
        }

        count
    }

    fn gp_reg_for_scalar_param(&self, param_idx: u8) -> Option<PhysReg> {
        match &self.locs {
            CalleeLocs::Win64(l, _) => match l.get(param_idx as usize).copied() {
                Some(win64::Win64ParamLoc::GpReg(r, _))
                | Some(win64::Win64ParamLoc::ByValPtrReg(r)) => Some(r),
                _ => None,
            },
            CalleeLocs::SysV64(l, _) => match l.get(param_idx as usize).copied() {
                Some(sysv64::SysVParamLoc::GpReg(r, _)) => Some(r),
                _ => None,
            },
        }
    }

    pub(in crate::isa::x86_64) fn emit_load_scalar_param(
        &self,
        code: &mut Vec<u8>,
        plan: &RegAllocPlan,
        pool: &[PhysReg],
        layout: &FrameLayout,
        dst: u16,
        param_idx: u8,
        is_64: bool,
    ) {
        match &self.locs {
            CalleeLocs::Win64(l, _) => {
                win64::emit_win64_load_scalar(code, plan, pool, layout, l, dst, param_idx, is_64)
            }
            CalleeLocs::SysV64(l, _) => {
                sysv64::emit_sysv64_load_scalar(code, plan, pool, layout, l, dst, param_idx, is_64)
            }
        }
    }

    pub(in crate::isa::x86_64) fn emit_load_param_ptr(
        &self,
        code: &mut Vec<u8>,
        layout: &FrameLayout,
        ptr_slot: u16,
        param_idx: u8,
    ) {
        let staging = self
            .param_staging
            .get(param_idx as usize)
            .copied()
            .flatten()
            .or_else(|| {
                if param_idx as usize == self.sig.params.len() {
                    self.ret_staging_slot
                } else {
                    None
                }
            });
        match &self.locs {
            CalleeLocs::Win64(l, sreg) => win64::emit_win64_load_param_ptr(
                code,
                layout,
                l,
                *sreg,
                staging,
                ptr_slot,
                param_idx,
                self.sig.params.len(),
            ),
            CalleeLocs::SysV64(l, sreg) => sysv64::emit_sysv64_load_param_ptr(
                code,
                layout,
                l,
                *sreg,
                staging,
                ptr_slot,
                param_idx,
                self.sig.params.len(),
            ),
        }
    }

    pub(in crate::isa::x86_64) fn emit_load_param_fp(
        &self,
        code: &mut Vec<u8>,
        plan: &RegAllocPlan,
        layout: &FrameLayout,
        dst: u16,
        param_idx: u8,
        is_f64: bool,
    ) {
        match &self.locs {
            CalleeLocs::Win64(l, _) => {
                win64::emit_win64_load_fp(code, plan, layout, l, dst, param_idx, is_f64)
            }
            CalleeLocs::SysV64(l, _) => {
                sysv64::emit_sysv64_load_fp(code, plan, layout, l, dst, param_idx, is_f64)
            }
        }
    }

    pub(in crate::isa::x86_64) fn emit_ret_value(
        &self,
        code: &mut Vec<u8>,
        plan: &RegAllocPlan,
        pool: &[PhysReg],
        layout: &FrameLayout,
        src: u16,
    ) {
        match &self.locs {
            CalleeLocs::Win64(..) => win64::emit_win64_ret_pack(
                code,
                plan,
                pool,
                layout,
                self.sig.ret,
                self.sret_ptr_slot,
                self.ret_staging_slot,
                src,
            ),
            CalleeLocs::SysV64(..) => sysv64::emit_sysv64_ret_pack(
                code,
                plan,
                pool,
                layout,
                self.sig.ret,
                self.sret_ptr_slot,
                self.ret_staging_slot,
                src,
            ),
        }
    }
}
