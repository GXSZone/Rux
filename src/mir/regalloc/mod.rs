//! # DP4 `mir::regalloc` — Poletto-Sarkar Linear-Scan Register Allocator
//!
//! Parameterized solely by `(IsaKind, has_calls)` with loop back-edge live-range extension.

mod coalesce;
mod liveness;
mod split;
#[cfg(test)]
mod tests;

use crate::core::IsaKind;
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, FloatCvtKind, MirAsmSpec, MirAtomicOp,
    MirFloatOp, MirFunction, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegLocation {
    Phys(u8),
    Spill(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveInterval {
    pub vreg: u16,
    pub start: usize,
    pub end: usize,
}


/// Per-instruction ABI call-barrier bitmask used to classify non-call-crossing live intervals.
#[derive(Debug, Clone, Default)]
pub struct RegAllocCallMask {
    pub is_call_barrier: Vec<bool>,
}

impl RegAllocCallMask {
    pub fn build(mir: &[MirInst]) -> Self {
        let is_call_barrier = mir.iter().map(|i| Self::is_barrier_inst(*i)).collect();
        Self { is_call_barrier }
    }

    #[inline]
    pub fn is_barrier_inst(inst: MirInst) -> bool {
        matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::CallIndirect { .. }
                | MirInst::CallExtern { .. }
                | MirInst::SysCall { .. }
                | MirInst::VecOp(
                    MirVecOp::PrintDynStr { .. }
                        | MirVecOp::AllocZero { .. }
                        | MirVecOp::Free { .. }
                )
                | MirInst::PrintInt { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::PrintStr { .. }
                | MirInst::FloatOp(MirFloatOp::Print { .. })
                | MirInst::Intrinsic(MirIntrinsicOp::Abort)
                | MirInst::StdRt { .. }
        )
    }

    #[inline]
    pub fn crosses_call(&self, start: usize, end: usize) -> bool {
        if self.is_call_barrier.is_empty() || start > end {
            return false;
        }
        let s = start.min(self.is_call_barrier.len() - 1);
        let e = end.min(self.is_call_barrier.len() - 1);
        self.is_call_barrier[s..=e].iter().any(|&b| b)
    }
}

/// Register allocation output shared across `mir::regalloc` and `isa::{x86_64, aarch64}`.
///
/// GP spill stride contract (Wave A3):
/// - When `!has_64bit_vreg`, backends continue using the compact 4-byte GP spill slot stride
///   (zero frame bloat on pure 32-bit functions).
/// - When `has_64bit_vreg` is `true`, backends MUST switch to an 8-byte unified hardware GP spill
///   slot stride so every 64-bit VReg remains naturally 8-byte aligned across spills/reloads.
///
/// FP pool index convention:
/// - `x86_64` leaf (`!has_calls`): `0..12` -> `xmm4..xmm15` (`xmm0..xmm3` reserved for ABI/scratch)
/// - `x86_64` non-leaf (`has_calls`): `0..10` -> `xmm6..xmm15` (Win64 callee-saved; SysV64 caller-saved around calls)
/// - `AArch64` leaf (`!has_calls`): `0..21` -> `d8..d28` (`d29..d31` scratch, `d0..d7` ABI)
/// - `AArch64` non-leaf (`has_calls`): `0..8` -> `d8..d15` (AAPCS64 callee-saved 64-bit)
#[derive(Debug, Clone, Default)]
pub struct RegAllocPlan {
    pub has_calls: bool,
    pub locations: HashMap<u16, RegLocation>,
    pub used_pool_indices: Vec<u8>,
    pub spill_slots: usize,
    pub phys_assigned_count: usize,
    pub spilled_count: usize,
    /// Physical FP register or 8-byte spill slot assignments for floating-point VRegs.
    pub fp_locations: HashMap<u16, RegLocation>,
    /// Sorted list of physical FP pool indices used in this function (for prologue/call saves).
    pub used_fp_pool_indices: Vec<u8>,
    /// Number of 8-byte FP spill slots required beyond GP spill slots.
    pub fp_spill_slots: usize,
    /// Maps each floating-point VReg to its width (`false` = `f32`, `true` = `f64`).
    pub fp_vregs: HashMap<u16, bool>,
    /// Set of 64-bit scalar GP VRegs (`i64`/`u64`/`isize`/`usize` and 64-bit atomics).
    pub wide_vregs: HashSet<u16>,
    /// `true` if the function uses any 64-bit GP VReg; mandates 8-byte aligned GP spill slots.
    pub has_64bit_vreg: bool,
    /// `true` when non-leaf GP allocation uses the extended callee+caller pool (`!crosses_call`).
    pub uses_call_span_pool: bool,
}

impl RegAllocPlan {
    #[inline]
    pub fn loc_of(&self, vreg: u16) -> RegLocation {
        self.locations
            .get(&vreg)
            .copied()
            .unwrap_or(RegLocation::Spill(0))
    }

    #[inline]
    pub fn fp_loc_of(&self, vreg: u16) -> RegLocation {
        self.fp_locations
            .get(&vreg)
            .copied()
            .unwrap_or(RegLocation::Spill(0))
    }

    /// Returns `Some(true)` for `f64`, `Some(false)` for `f32`, or `None` for integer/GP VRegs.
    #[inline]
    pub fn vreg_float_kind(&self, vreg: u16) -> Option<bool> {
        self.fp_vregs.get(&vreg).copied()
    }

    /// Returns `true` if `vreg` carries a 64-bit integer/pointer-width scalar value.
    #[inline]
    pub fn is_wide_vreg(&self, vreg: u16) -> bool {
        self.wide_vregs.contains(&vreg)
    }
}

pub struct LinearScanRegAlloc;

impl LinearScanRegAlloc {
    /// Allocates physical registers or spill slots:
    /// - `x86_64`: 11 regs for leaf (`r10d, r11d, ebx, r12d..r15d, esi, edi, r8d, r9d`), 5 callee-saved for non-leaf (`ebx, r12d..r15d`)
    /// - `AArch64`: 14 regs for leaf (`w12..w15, w19..w24, w9..w11, w25`), 6 callee-saved for non-leaf (`w19..w24`)
    pub fn allocate(mir: &[MirInst], isa: IsaKind) -> RegAllocPlan {
        Self::allocate_with_pools(mir, &[], &[], isa)
    }

    pub fn allocate_fn(mf: &MirFunction, isa: IsaKind) -> RegAllocPlan {
        Self::allocate_with_pools(&mf.insts, &mf.inline_asms, &mf.call_args_pool, isa)
    }

    fn allocate_with_pools(
        mir: &[MirInst],
        inline_asms: &[MirAsmSpec],
        call_args_pool: &[CallArgEntry],
        isa: IsaKind,
    ) -> RegAllocPlan {
        let call_mask = RegAllocCallMask::build(mir);
        let has_calls = call_mask.is_call_barrier.iter().any(|&b| b);
        let gp_pool_size = match (isa, has_calls) {
            (IsaKind::X86_64, false) => 11,
            (IsaKind::X86_64, true) => 5,
            (IsaKind::AArch64, false) => 14,
            (IsaKind::AArch64, true) => 6,
        };
        let fp_pool_size = match (isa, has_calls) {
            (IsaKind::X86_64, false) => 12,
            (IsaKind::X86_64, true) => 10,
            (IsaKind::AArch64, false) => 21,
            (IsaKind::AArch64, true) => 8,
        };

        let (max_vreg, max_lbl) = Self::scan_bounds(mir, inline_asms, call_args_pool);
        let reg_cap = (max_vreg as usize) + 1;
        let fp_kind_vec = Self::collect_fp_vregs_flat(mir, call_args_pool, reg_cap);
        let wide_vec = Self::collect_wide_vregs_flat(mir, call_args_pool, reg_cap);

        let mut fp_vregs = HashMap::new();
        for (r, &k) in fp_kind_vec.iter().enumerate() {
            if let Some(is_f64) = k {
                fp_vregs.insert(r as u16, is_f64);
            }
        }
        let mut wide_vregs = HashSet::new();
        for (r, &is_w) in wide_vec.iter().enumerate() {
            if is_w {
                wide_vregs.insert(r as u16);
            }
        }
        let has_64bit_vreg = !wide_vregs.is_empty();

        let (gp_intervals, fp_intervals) = Self::live_intervals(
            mir,
            inline_asms,
            call_args_pool,
            &fp_kind_vec,
            reg_cap,
            max_lbl,
        );

        let (
            locations,
            used_pool_indices,
            spill_slots,
            phys_assigned_count,
            spilled_count,
            uses_call_span_pool,
        ) = split::allocate_gp_with_call_mask(
            mir,
            gp_intervals,
            isa,
            has_calls,
            gp_pool_size,
            reg_cap,
            &call_mask,
        );
        let (fp_locations, used_fp_pool_indices, fp_spill_slots, _, _) =
            split::scan_pool_with_call_mask(fp_intervals, fp_pool_size, reg_cap, &call_mask);

        RegAllocPlan {
            has_calls,
            locations,
            used_pool_indices,
            spill_slots,
            phys_assigned_count,
            spilled_count,
            fp_locations,
            used_fp_pool_indices,
            fp_spill_slots,
            fp_vregs,
            wide_vregs,
            has_64bit_vreg,
            uses_call_span_pool,
        }
    }

    fn cvt_dst_float_kind(kind: FloatCvtKind) -> Option<bool> {
        match kind {
            FloatCvtKind::I32ToF32
            | FloatCvtKind::U32ToF32
            | FloatCvtKind::I64ToF32
            | FloatCvtKind::U64ToF32
            | FloatCvtKind::F64ToF32
            | FloatCvtKind::F32FromBits => Some(false),
            FloatCvtKind::I32ToF64
            | FloatCvtKind::U32ToF64
            | FloatCvtKind::I64ToF64
            | FloatCvtKind::U64ToF64
            | FloatCvtKind::F32ToF64
            | FloatCvtKind::F64FromBits => Some(true),
            FloatCvtKind::F32ToI32
            | FloatCvtKind::F64ToI32
            | FloatCvtKind::F32ToU32
            | FloatCvtKind::F64ToU32
            | FloatCvtKind::F32ToI64
            | FloatCvtKind::F64ToI64
            | FloatCvtKind::F32ToU64
            | FloatCvtKind::F64ToU64
            | FloatCvtKind::F32ToBits
            | FloatCvtKind::F64ToBits => None,
        }
    }

    fn cvt_src_float_kind(kind: FloatCvtKind) -> Option<bool> {
        match kind {
            FloatCvtKind::F32ToI32
            | FloatCvtKind::F32ToU32
            | FloatCvtKind::F32ToI64
            | FloatCvtKind::F32ToU64
            | FloatCvtKind::F32ToF64
            | FloatCvtKind::F32ToBits => Some(false),
            FloatCvtKind::F64ToI32
            | FloatCvtKind::F64ToU32
            | FloatCvtKind::F64ToI64
            | FloatCvtKind::F64ToU64
            | FloatCvtKind::F64ToF32
            | FloatCvtKind::F64ToBits => Some(true),
            FloatCvtKind::I32ToF32
            | FloatCvtKind::U32ToF32
            | FloatCvtKind::I64ToF32
            | FloatCvtKind::U64ToF32
            | FloatCvtKind::I32ToF64
            | FloatCvtKind::U32ToF64
            | FloatCvtKind::I64ToF64
            | FloatCvtKind::U64ToF64
            | FloatCvtKind::F32FromBits
            | FloatCvtKind::F64FromBits => None,
        }
    }

    fn scan_bounds(
        mir: &[MirInst],
        inline_asms: &[MirAsmSpec],
        call_args_pool: &[CallArgEntry],
    ) -> (u16, u16) {
        let mut max_r = 0u16;
        let mut max_l = 0u16;
        for &inst in mir {
            match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::LoadImm64 { dst, .. }
                | MirInst::LoadParam64 { dst, .. }
                | MirInst::SysCall { dst, .. } => max_r = max_r.max(dst),
                MirInst::MoveReg { dst, src }
                | MirInst::SliceLen { dst, src }
                | MirInst::IntCvt { dst, src, .. } => max_r = max_r.max(dst).max(src),
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => max_r = max_r.max(dst).max(cond_reg).max(true_val).max(false_val),
                MirInst::SliceLoadByte { dst, slice, index } => {
                    max_r = max_r.max(dst).max(slice).max(index);
                }
                MirInst::BinOp { dst, lhs, rhs, .. } | MirInst::BinOp64 { dst, lhs, rhs, .. } => {
                    max_r = max_r.max(dst).max(lhs).max(rhs);
                }
                MirInst::StackLoad { dst, index_reg, .. }
                | MirInst::StackLoad64 { dst, index_reg, .. } => max_r = max_r.max(dst).max(index_reg),
                MirInst::StackStore { index_reg, src, .. }
                | MirInst::StackStore64 { index_reg, src, .. } => {
                    max_r = max_r.max(index_reg).max(src);
                }
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                }
                | MirInst::CallIndirect {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                }
                | MirInst::CallExtern {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    max_r = max_r.max(dst);
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if entry.is_vreg() {
                            max_r = max_r.max(entry.reg_or_slot);
                        }
                    }
                }
                MirInst::FnAddr { .. }
                | MirInst::VTableAddr { .. }
                | MirInst::VTableLoadMethod { .. } => {}
                MirInst::PtrOp(pop) => match pop {
                    MirPtrOp::AddrOfSlot { index_reg, .. }
                    | MirPtrOp::OffsetPtr { index_reg, .. }
                    | MirPtrOp::OffsetBytes { index_reg, .. }
                    | MirPtrOp::AddrOfVecElem { index_reg, .. } => max_r = max_r.max(index_reg),
                    MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | MirPtrOp::StackLoadBytes { dst, .. }
                    | MirPtrOp::PtrToInt { dst, .. } => max_r = max_r.max(dst),
                    MirPtrOp::StoreToPtrBytes { src, .. }
                    | MirPtrOp::StoreFloatToPtr { src, .. }
                    | MirPtrOp::StackStoreBytes { src, .. }
                    | MirPtrOp::PtrFromInt { addr_reg: src, .. } => max_r = max_r.max(src),
                    _ => {}
                },
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        max_r = max_r.max(val_reg);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetUnchecked { dst, index_reg, .. }
                    | MirVecOp::GetSlotField { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        max_r = max_r.max(dst).max(index_reg);
                    }
                    MirVecOp::Set { index_reg, val_reg, .. }
                    | MirVecOp::SetUnchecked { index_reg, val_reg, .. }
                    | MirVecOp::SetSlotField {
                        index_reg,
                        src: val_reg,
                        ..
                    } => {
                        max_r = max_r.max(index_reg).max(val_reg);
                    }
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => max_r = max_r.max(index_reg),
                    _ => {}
                },
                MirInst::FloatOp(fop) => match fop {
                    MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => {
                        max_r = max_r.max(dst);
                    }
                    MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                        max_r = max_r.max(dst).max(lhs).max(rhs);
                    }
                    MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => {
                        max_r = max_r.max(dst).max(src);
                    }
                    MirFloatOp::StackLoad { dst, index_reg, .. } => {
                        max_r = max_r.max(dst).max(index_reg);
                    }
                    MirFloatOp::StackStore { index_reg, src, .. } => {
                        max_r = max_r.max(index_reg).max(src);
                    }
                    MirFloatOp::Print { src, .. } => max_r = max_r.max(src),
                },
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load { dst, .. } => max_r = max_r.max(dst),
                    MirAtomicOp::Store { val_reg, .. } => max_r = max_r.max(val_reg),
                    MirAtomicOp::Swap { dst, val_reg, .. }
                    | MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                        max_r = max_r.max(dst).max(val_reg);
                    }
                    MirAtomicOp::Cas {
                        dst_old,
                        dst_ok,
                        expected_reg,
                        new_reg,
                        ..
                    } => {
                        max_r = max_r
                            .max(dst_old)
                            .max(dst_ok)
                            .max(expected_reg)
                            .max(new_reg);
                    }
                    MirAtomicOp::Fence { .. } => {}
                },
                MirInst::PrintInt { src, .. }
                | MirInst::PrintInt64 { src, .. }
                | MirInst::Ret { src } => max_r = max_r.max(src),
                MirInst::Label(l) | MirInst::Jump(l) => max_l = max_l.max(l),
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => {
                    max_r = max_r.max(cond_reg);
                    max_l = max_l.max(target_label);
                }
                MirInst::InlineAsm { spec_idx } => {
                    if let Some(spec) = inline_asms.get(spec_idx as usize) {
                        for op in &spec.operands {
                            max_r = max_r.max(op.vreg);
                        }
                    }
                }
                MirInst::Intrinsic(iop) => max_r = max_r.max(iop.max_vreg()),
                MirInst::StdRt { op, dst, a, b, c } => {
                    max_r = max_r.max(op.max_vreg(dst, a, b, c))
                }
                MirInst::SimdOp(sop) => max_r = max_r.max(sop.max_vreg()),
                MirInst::PrintStr { .. } => {}
            }
        }
        (max_r, max_l)
    }

    fn collect_fp_vregs_flat(
        mir: &[MirInst],
        call_args_pool: &[CallArgEntry],
        reg_cap: usize,
    ) -> Vec<Option<bool>> {
        let mut fp_vregs = vec![None; reg_cap];
        for &inst in mir {
            match inst {
                MirInst::FloatOp(fop) => match fop {
                    MirFloatOp::LoadConst { dst, is_f64, .. }
                    | MirFloatOp::LoadParam { dst, is_f64, .. }
                    | MirFloatOp::StackLoad { dst, is_f64, .. } => {
                        fp_vregs[dst as usize].get_or_insert(is_f64);
                    }
                    MirFloatOp::Neg { dst, src, is_f64 } => {
                        fp_vregs[dst as usize].get_or_insert(is_f64);
                        fp_vregs[src as usize].get_or_insert(is_f64);
                    }
                    MirFloatOp::Bin {
                        dst,
                        lhs,
                        rhs,
                        is_f64,
                        ..
                    } => {
                        fp_vregs[dst as usize].get_or_insert(is_f64);
                        fp_vregs[lhs as usize].get_or_insert(is_f64);
                        fp_vregs[rhs as usize].get_or_insert(is_f64);
                    }
                    MirFloatOp::Cmp {
                        lhs, rhs, is_f64, ..
                    } => {
                        fp_vregs[lhs as usize].get_or_insert(is_f64);
                        fp_vregs[rhs as usize].get_or_insert(is_f64);
                    }
                    MirFloatOp::StackStore { src, is_f64, .. }
                    | MirFloatOp::Print { src, is_f64, .. } => {
                        fp_vregs[src as usize].get_or_insert(is_f64);
                    }
                    MirFloatOp::Cvt { kind, dst, src } => {
                        if let Some(is_f64) = Self::cvt_dst_float_kind(kind) {
                            fp_vregs[dst as usize].get_or_insert(is_f64);
                        }
                        if let Some(is_f64) = Self::cvt_src_float_kind(kind) {
                            fp_vregs[src as usize].get_or_insert(is_f64);
                        }
                    }
                },
                MirInst::PtrOp(
                    MirPtrOp::LoadFloatFromPtr { dst, is_f64, .. }
                    | MirPtrOp::StoreFloatToPtr {
                        src: dst, is_f64, ..
                    },
                ) => {
                    fp_vregs[dst as usize].get_or_insert(is_f64);
                }
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                }
                | MirInst::CallIndirect {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                }
                | MirInst::CallExtern {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                } => {
                    if (ret_flags & CallArgEntry::IS_FP) != 0 {
                        fp_vregs[dst as usize]
                            .get_or_insert((ret_flags & CallArgEntry::IS_WIDE64) != 0);
                    }
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if entry.is_vreg() && entry.is_fp() {
                            fp_vregs[entry.reg_or_slot as usize].get_or_insert(entry.is_wide64());
                        }
                    }
                }
                _ => {}
            }
        }
        fp_vregs
    }

    /// Collects all 64-bit GP virtual register indices referenced in `mir`.
    pub fn collect_wide_vregs_set(
        mir: &[MirInst],
        inline_asms: &[MirAsmSpec],
        call_args_pool: &[CallArgEntry],
    ) -> HashSet<u16> {
        let (max_vreg, _) = Self::scan_bounds(mir, inline_asms, call_args_pool);
        let wide_vec = Self::collect_wide_vregs_flat(mir, call_args_pool, (max_vreg as usize) + 1);
        let mut out = HashSet::new();
        for (r, &is_w) in wide_vec.iter().enumerate() {
            if is_w {
                out.insert(r as u16);
            }
        }
        out
    }

    fn collect_wide_vregs_flat(
        mir: &[MirInst],
        call_args_pool: &[CallArgEntry],
        reg_cap: usize,
    ) -> Vec<bool> {
        let mut wide = vec![false; reg_cap];
        let mut any = false;
        for &inst in mir {
            match inst {
                MirInst::LoadImm64 { dst, .. }
                | MirInst::LoadParam64 { dst, .. }
                | MirInst::StackLoad64 { dst, .. } => {
                    wide[dst as usize] = true;
                    any = true;
                }
                MirInst::StackStore64 { src, .. } | MirInst::PrintInt64 { src, .. } => {
                    wide[src as usize] = true;
                    any = true;
                }
                MirInst::BinOp64 { op, dst, lhs, rhs } => {
                    wide[lhs as usize] = true;
                    wide[rhs as usize] = true;
                    any = true;
                    if !matches!(
                        op,
                        crate::core::BinaryOp::Eq
                            | crate::core::BinaryOp::Ne
                            | crate::core::BinaryOp::Lt
                            | crate::core::BinaryOp::Le
                            | crate::core::BinaryOp::Gt
                            | crate::core::BinaryOp::Ge
                            | crate::core::BinaryOp::ULt
                            | crate::core::BinaryOp::ULe
                            | crate::core::BinaryOp::UGt
                            | crate::core::BinaryOp::UGe
                    ) {
                        wide[dst as usize] = true;
                    }
                }
                MirInst::IntCvt {
                    dst,
                    src,
                    src_bits,
                    dst_bits,
                    ..
                } => {
                    if src_bits == 64 {
                        wide[src as usize] = true;
                        any = true;
                    }
                    if dst_bits == 64 {
                        wide[dst as usize] = true;
                        any = true;
                    }
                }
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                }
                | MirInst::CallIndirect {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                }
                | MirInst::CallExtern {
                    dst,
                    arg_start,
                    arg_count,
                    ret_flags,
                    ..
                } => {
                    if (ret_flags & (CallArgEntry::IS_FP | CallArgEntry::IS_PTR)) == 0
                        && (ret_flags & CallArgEntry::IS_WIDE64) != 0
                    {
                        wide[dst as usize] = true;
                        any = true;
                    }
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if entry.is_vreg() && !entry.is_fp() && entry.is_wide64() {
                            wide[entry.reg_or_slot as usize] = true;
                            any = true;
                        }
                    }
                }
                MirInst::PtrOp(
                    MirPtrOp::PtrToInt { dst: r, .. } | MirPtrOp::PtrFromInt { addr_reg: r, .. },
                ) => {
                    wide[r as usize] = true; any = true;
                }
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load { dst: r, width_bytes: 8, .. }
                    | MirAtomicOp::Store { val_reg: r, width_bytes: 8, .. } => {
                        wide[r as usize] = true; any = true;
                    }
                    MirAtomicOp::Swap {
                        dst,
                        val_reg,
                        width_bytes: 8,
                        ..
                    }
                    | MirAtomicOp::Rmw {
                        dst_old: dst,
                        val_reg,
                        width_bytes: 8,
                        ..
                    } => {
                        wide[dst as usize] = true;
                        wide[val_reg as usize] = true;
                        any = true;
                    }
                    MirAtomicOp::Cas {
                        dst_old,
                        expected_reg,
                        new_reg,
                        width_bytes: 8,
                        ..
                    } => {
                        wide[dst_old as usize] = true;
                        wide[expected_reg as usize] = true;
                        wide[new_reg as usize] = true;
                        any = true;
                    }
                    _ => {}
                },
                MirInst::Intrinsic(iop) => match iop {
                    MirIntrinsicOp::MemCopy { count_reg, .. }
                    | MirIntrinsicOp::MemWriteBytes { count_reg, .. } => {
                        wide[count_reg as usize] = true; any = true;
                    }
                    MirIntrinsicOp::BitOp { op, is_64: true, dst, src, .. } => {
                        wide[src as usize] = true;
                        if matches!(op, BitIntrinsicKind::Bswap | BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) {
                            wide[dst as usize] = true;
                        }
                        any = true;
                    }
                    MirIntrinsicOp::BlackBox { dst, src, is_64: true } => {
                        wide[src as usize] = true; wide[dst as usize] = true; any = true;
                    }
                    _ => {}
                },
                MirInst::StdRt { op, dst, a, b, c } => {
                    op.visit_vregs(dst, a, b, c, |r, _| {
                        wide[r as usize] = true;
                        any = true;
                    });
                }
                _ => {}
            }
        }
        if any {
            loop {
                let mut changed = false;
                for &inst in mir {
                    match inst {
                        MirInst::MoveReg { dst, src } => {
                            if wide[src as usize] && !wide[dst as usize] {
                                wide[dst as usize] = true;
                                changed = true;
                            }
                        }
                        MirInst::Select {
                            dst,
                            true_val,
                            false_val,
                            ..
                        } => {
                            if (wide[true_val as usize] || wide[false_val as usize])
                                && !wide[dst as usize]
                            {
                                wide[dst as usize] = true;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        wide
    }

}
