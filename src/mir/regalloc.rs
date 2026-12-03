//! # DP4 `mir::regalloc` — Poletto-Sarkar Linear-Scan Register Allocator
//!
//! Parameterized solely by `(IsaKind, has_calls)` with loop back-edge live-range extension.

use crate::core::cold_meta::AsmDir;
use crate::core::IsaKind;
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, FloatCvtKind, MirAsmSpec, MirAtomicOp,
    MirFloatOp, MirFunction, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp, SysIntrinsic,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WeightedInterval {
    vreg: u16,
    start: usize,
    end: usize,
    weight: u64,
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
        let has_calls = mir.iter().any(|i| {
            matches!(
                i,
                MirInst::Call { .. }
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
            )
        });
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

        let (locations, used_pool_indices, spill_slots, phys_assigned_count, spilled_count) =
            Self::scan_pool(gp_intervals, gp_pool_size, reg_cap);
        let (fp_locations, used_fp_pool_indices, fp_spill_slots, _, _) =
            Self::scan_pool(fp_intervals, fp_pool_size, reg_cap);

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
                } => {
                    max_r = max_r.max(dst);
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if !entry.is_ptr() {
                            max_r = max_r.max(entry.reg_or_slot);
                        }
                    }
                }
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
                } => {
                    if (ret_flags & CallArgEntry::IS_FP) != 0 {
                        fp_vregs[dst as usize]
                            .get_or_insert((ret_flags & CallArgEntry::IS_WIDE64) != 0);
                    }
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if !entry.is_ptr() && entry.is_fp() {
                            fp_vregs[entry.reg_or_slot as usize].get_or_insert(entry.is_wide64());
                        }
                    }
                }
                _ => {}
            }
        }
        fp_vregs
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
                } => {
                    if (ret_flags & (CallArgEntry::IS_FP | CallArgEntry::IS_PTR)) == 0
                        && (ret_flags & CallArgEntry::IS_WIDE64) != 0
                    {
                        wide[dst as usize] = true;
                        any = true;
                    }
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if !entry.is_ptr() && !entry.is_fp() && entry.is_wide64() {
                            wide[entry.reg_or_slot as usize] = true;
                            any = true;
                        }
                    }
                }
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load {
                        dst,
                        width_bytes: 8,
                        ..
                    } => {
                        wide[dst as usize] = true;
                        any = true;
                    }
                    MirAtomicOp::Store {
                        val_reg,
                        width_bytes: 8,
                        ..
                    } => {
                        wide[val_reg as usize] = true;
                        any = true;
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

    fn scan_pool(
        mut intervals: Vec<WeightedInterval>,
        pool_size: usize,
        reg_cap: usize,
    ) -> (HashMap<u16, RegLocation>, Vec<u8>, usize, usize, usize) {
        intervals.sort_by_key(|iv| (iv.start, iv.vreg));

        let mut free_regs: Vec<u8> = (0..pool_size as u8).rev().collect();
        let mut active: Vec<(WeightedInterval, u8)> = Vec::with_capacity(pool_size);
        let mut loc_vec: Vec<Option<RegLocation>> = vec![None; reg_cap];
        let mut used_mask = 0u32;
        let mut next_spill = 0u16;
        let mut phys_assigned_count = 0usize;
        let mut spilled_count = 0usize;

        for cur in &intervals {
            active.retain(|&(iv, pr)| {
                if iv.end < cur.start {
                    free_regs.push(pr);
                    false
                } else {
                    true
                }
            });
            free_regs.sort_by(|a, b| b.cmp(a));

            if let Some(pr) = free_regs.pop() {
                loc_vec[cur.vreg as usize] = Some(RegLocation::Phys(pr));
                used_mask |= 1u32 << pr;
                phys_assigned_count += 1;
                active.push((*cur, pr));
            } else if let Some((best_idx, &(cand, cpr))) = active
                .iter()
                .enumerate()
                .min_by_key(|(_, (iv, _))| (iv.weight, std::cmp::Reverse(iv.end)))
            {
                let should_evict = cand.weight < cur.weight
                    || (cand.weight == cur.weight && cand.end > cur.end);
                if should_evict {
                    active.swap_remove(best_idx);
                    let s = next_spill;
                    next_spill = next_spill.saturating_add(1);
                    loc_vec[cand.vreg as usize] = Some(RegLocation::Spill(s));
                    phys_assigned_count = phys_assigned_count.saturating_sub(1);
                    spilled_count += 1;

                    loc_vec[cur.vreg as usize] = Some(RegLocation::Phys(cpr));
                    phys_assigned_count += 1;
                    active.push((*cur, cpr));
                } else {
                    let s = next_spill;
                    next_spill = next_spill.saturating_add(1);
                    loc_vec[cur.vreg as usize] = Some(RegLocation::Spill(s));
                    spilled_count += 1;
                }
            } else {
                let s = next_spill;
                next_spill = next_spill.saturating_add(1);
                loc_vec[cur.vreg as usize] = Some(RegLocation::Spill(s));
                spilled_count += 1;
            }
        }

        let mut locations = HashMap::with_capacity(intervals.len());
        for (vreg, loc_opt) in loc_vec.into_iter().enumerate() {
            if let Some(loc) = loc_opt {
                locations.insert(vreg as u16, loc);
            }
        }
        let used_pool_indices = (0..pool_size as u8)
            .filter(|&i| (used_mask & (1u32 << i)) != 0)
            .collect();

        (
            locations,
            used_pool_indices,
            next_spill as usize,
            phys_assigned_count,
            spilled_count,
        )
    }

    fn extend_loop_intervals(
        bounds: &[(usize, usize)],
        weights: &[u64],
        loops: &[(usize, usize)],
    ) -> Vec<WeightedInterval> {
        let mut out = Vec::new();
        for (vreg, &(start, end)) in bounds.iter().enumerate() {
            if start == usize::MAX {
                continue;
            }
            let mut iv = WeightedInterval {
                vreg: vreg as u16,
                start,
                end,
                weight: weights[vreg].max(1),
            };
            loop {
                let mut ext = false;
                for &(ls, le) in loops {
                    if iv.start <= ls && iv.end >= ls && iv.end < le {
                        iv.end = le;
                        ext = true;
                    }
                }
                if !ext {
                    break;
                }
            }
            out.push(iv);
        }
        out
    }

    fn live_intervals(
        mir: &[MirInst],
        inline_asms: &[MirAsmSpec],
        call_args_pool: &[CallArgEntry],
        fp_kind_vec: &[Option<bool>],
        reg_cap: usize,
        max_lbl: u16,
    ) -> (Vec<WeightedInterval>, Vec<WeightedInterval>) {
        const POW10: [u64; 7] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000];
        let mut gp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut fp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut gp_weights = vec![0u64; reg_cap];
        let mut fp_weights = vec![0u64; reg_cap];
        let mut lbl_pos = vec![usize::MAX; max_lbl as usize + 1];
        let mut loops = Vec::new();
        let mut asm_positions: Vec<(usize, u32)> = Vec::new();
        let mut param_defs: Vec<(u16, bool)> = Vec::new();
        let mut last_param_pos: usize = 0;

        for (i, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::LoadParam { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                    param_defs.push((dst, false));
                    last_param_pos = i;
                }
                MirInst::FloatOp(MirFloatOp::LoadParam { dst, .. }) => {
                    param_defs.push((dst, true));
                    last_param_pos = i;
                }
                MirInst::Label(l) => {
                    lbl_pos[l as usize] = i;
                }
                MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                    let t = lbl_pos[l as usize];
                    if t <= i {
                        loops.push((t, i));
                    }
                }
                _ => {}
            }
        }

        let mut depth_diff = vec![0i32; mir.len() + 1];
        for &(ls, le) in &loops {
            depth_diff[ls] += 1;
            if le + 1 < depth_diff.len() {
                depth_diff[le + 1] -= 1;
            }
        }
        let mut loop_depth = vec![0u8; mir.len()];
        let mut cur_depth = 0i32;
        for i in 0..mir.len() {
            cur_depth += depth_diff[i];
            loop_depth[i] = cur_depth.clamp(0, 6) as u8;
        }

        let touch_in = |bounds: &mut [(usize, usize)],
                        weights: &mut [u64],
                        r: u16,
                        p: usize,
                        w: u64| {
            let idx = r as usize;
            let (s, e) = &mut bounds[idx];
            if *s == usize::MAX {
                *s = p;
                *e = p;
            } else {
                if p < *s {
                    *s = p;
                }
                if p > *e {
                    *e = p;
                }
            }
            weights[idx] = weights[idx].saturating_add(w);
        };
        let mut touch = |r: u16, p: usize| {
            let w = POW10[loop_depth[p].min(6) as usize];
            if fp_kind_vec[r as usize].is_some() {
                touch_in(&mut fp_bounds, &mut fp_weights, r, p, w);
            } else {
                touch_in(&mut gp_bounds, &mut gp_weights, r, p, w);
            }
        };

        for (i, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. } => touch(dst, i),
                MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                    touch(src, i);
                    touch(dst, i);
                }
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => {
                    touch(cond_reg, i);
                    touch(true_val, i);
                    touch(false_val, i);
                    touch(dst, i);
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    touch(slice, i);
                    touch(index, i);
                    touch(dst, i);
                }
                MirInst::BinOp { dst, lhs, rhs, .. } => {
                    touch(lhs, i);
                    touch(rhs, i);
                    touch(dst, i);
                }
                MirInst::StackLoad {
                    dst,
                    index_reg,
                    has_index,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(dst, i);
                }
                MirInst::StackStore {
                    index_reg,
                    has_index,
                    src,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(src, i);
                }
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                        if !entry.is_ptr() {
                            touch(entry.reg_or_slot, i);
                        }
                    }
                    touch(dst, i);
                }
                MirInst::PtrOp(pop) => match pop {
                    crate::mir::MirPtrOp::AddrOfSlot {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::OffsetPtr {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::OffsetBytes {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                        touch(index_reg, i);
                    }
                    crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                    | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                        touch(dst, i);
                    }
                    crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                    | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                    | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                    | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        touch(src, i);
                    }
                    _ => {}
                },
                MirInst::SysCall { dst, op } => {
                    match op {
                        SysIntrinsic::FsReadByte { index_reg, .. } => touch(index_reg, i),
                        SysIntrinsic::OsAllocPage { size_reg } => touch(size_reg, i),
                        SysIntrinsic::CliArgAt { idx_reg, .. } => touch(idx_reg, i),
                        _ => {}
                    }
                    touch(dst, i);
                }
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Init { .. }
                    | MirVecOp::InitStaticStr { .. }
                    | MirVecOp::PopOption { .. }
                    | MirVecOp::PushSlots { .. }
                    | MirVecOp::PrintDynStr { .. }
                    | MirVecOp::AllocZero { .. }
                    | MirVecOp::Free { .. } => {}
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        touch(val_reg, i);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetUnchecked { dst, index_reg, .. }
                    | MirVecOp::GetSlotField { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        touch(index_reg, i);
                        touch(dst, i);
                    }
                    MirVecOp::Set {
                        index_reg, val_reg, ..
                    }
                    | MirVecOp::SetUnchecked {
                        index_reg, val_reg, ..
                    }
                    | MirVecOp::SetSlotField {
                        index_reg,
                        src: val_reg,
                        ..
                    } => {
                        touch(index_reg, i);
                        touch(val_reg, i);
                    }
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => {
                        touch(index_reg, i);
                    }
                },
                MirInst::PrintInt { src, .. } | MirInst::Ret { src } => touch(src, i),
                MirInst::Jump(l) => {
                    let t = lbl_pos[l as usize];
                    if t <= i {
                        // already recorded in pre-scan
                    }
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label: _,
                } => {
                    touch(cond_reg, i);
                }
                MirInst::PrintStr { .. } | MirInst::Label(_) => {}
                MirInst::FloatOp(fop) => match fop {
                    MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => {
                        touch(dst, i);
                    }
                    MirFloatOp::Bin { dst, lhs, rhs, .. } => {
                        touch(lhs, i);
                        touch(rhs, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Neg { dst, src, .. } => {
                        touch(src, i);
                        touch(dst, i);
                    }
                    MirFloatOp::StackLoad {
                        dst,
                        index_reg,
                        has_index,
                        ..
                    } => {
                        if has_index {
                            touch(index_reg, i);
                        }
                        touch(dst, i);
                    }
                    MirFloatOp::StackStore {
                        index_reg,
                        has_index,
                        src,
                        ..
                    } => {
                        if has_index {
                            touch(index_reg, i);
                        }
                        touch(src, i);
                    }
                    MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                        touch(lhs, i);
                        touch(rhs, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Cvt { dst, src, .. } => {
                        touch(src, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Print { src, .. } => {
                        touch(src, i);
                    }
                },
                MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                    touch(dst, i);
                }
                MirInst::BinOp64 { dst, lhs, rhs, .. } => {
                    touch(lhs, i);
                    touch(rhs, i);
                    touch(dst, i);
                }
                MirInst::IntCvt { dst, src, .. } => {
                    touch(src, i);
                    touch(dst, i);
                }
                MirInst::StackLoad64 {
                    dst,
                    index_reg,
                    has_index,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(dst, i);
                }
                MirInst::StackStore64 {
                    index_reg,
                    has_index,
                    src,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(src, i);
                }
                MirInst::PrintInt64 { src, .. } => {
                    touch(src, i);
                }
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load { dst, .. } => touch(dst, i),
                    MirAtomicOp::Store { val_reg, .. } => touch(val_reg, i),
                    MirAtomicOp::Swap { dst, val_reg, .. }
                    | MirAtomicOp::Rmw {
                        dst_old: dst,
                        val_reg,
                        ..
                    } => {
                        touch(val_reg, i);
                        touch(dst, i);
                    }
                    MirAtomicOp::Cas {
                        dst_old,
                        dst_ok,
                        expected_reg,
                        new_reg,
                        ..
                    } => {
                        touch(expected_reg, i);
                        touch(new_reg, i);
                        touch(dst_old, i);
                        touch(dst_ok, i);
                    }
                    MirAtomicOp::Fence { .. } => {}
                },
                MirInst::InlineAsm { spec_idx } => {
                    asm_positions.push((i, spec_idx));
                    if let Some(spec) = inline_asms.get(spec_idx as usize) {
                        for op in &spec.operands {
                            let _ = matches!(
                                op.dir,
                                AsmDir::In | AsmDir::InOut | AsmDir::Out | AsmDir::LateOut
                            );
                            touch(op.vreg, i);
                        }
                    }
                }
                MirInst::Intrinsic(iop) => iop.visit_vregs(|r, _| touch(r, i)),
            }
        }

        if inline_asms.is_empty() && !asm_positions.is_empty() {
            for &(asm_i, _) in &asm_positions {
                for (s, e) in gp_bounds.iter_mut() {
                    if *s == usize::MAX {
                        continue;
                    }
                    // Extend unconsumed temporaries defined just before inline asm up to `asm_i`.
                    if *s < asm_i && *e == *s {
                        *e = asm_i;
                    }
                    // Attribute immediate post-asm reads with no prior def to `asm_i`.
                    if *s > asm_i && *s == asm_i + 1 {
                        *s = asm_i;
                    }
                }
            }
        }

        for (dst, is_fp) in param_defs {
            let bounds = if is_fp || fp_kind_vec[dst as usize].is_some() {
                &mut fp_bounds[dst as usize]
            } else {
                &mut gp_bounds[dst as usize]
            };
            if bounds.0 != usize::MAX {
                bounds.0 = 0;
                bounds.1 = bounds.1.max(last_param_pos);
            }
        }

        (
            Self::extend_loop_intervals(&gp_bounds, &gp_weights, &loops),
            Self::extend_loop_intervals(&fp_bounds, &fp_weights, &loops),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{FloatBinOp, FloatCmpOp};

    #[test]
    fn test_a1_dual_regalloc_separates_gp_and_fp_pools_and_print_has_calls() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 2,
                param_idx: 1,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToF64,
                dst: 3,
                src: 1,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 4,
                lhs: 2,
                rhs: 3,
            }),
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Lt,
                is_f64: true,
                dst: 5,
                lhs: 4,
                rhs: 2,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 6,
                src: 4,
            }),
            MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: true,
                src: 4,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 4,
                is_f64: true,
                newline: true,
            }),
            MirInst::Ret { src: 6 },
        ];

        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert!(plan.has_calls, "Print must mark function non-leaf");
        assert_eq!(plan.vreg_float_kind(1), Some(false));
        assert_eq!(plan.vreg_float_kind(2), Some(true));
        assert_eq!(plan.vreg_float_kind(3), Some(true));
        assert_eq!(plan.vreg_float_kind(4), Some(true));
        assert_eq!(plan.vreg_float_kind(5), None);
        assert_eq!(plan.vreg_float_kind(6), None);
        assert_eq!(plan.vreg_float_kind(0), None);

        for fp_r in [1u16, 2, 3, 4] {
            assert!(!plan.locations.contains_key(&fp_r));
            assert!(plan.fp_locations.contains_key(&fp_r));
        }
        for gp_r in [0u16, 5, 6] {
            assert!(plan.locations.contains_key(&gp_r));
            assert!(!plan.fp_locations.contains_key(&gp_r));
        }
        let mut sorted = plan.used_fp_pool_indices.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(plan.used_fp_pool_indices, sorted);
    }

    #[test]
    fn test_a1_dual_regalloc_fp_pool_limits_and_independent_spills() {
        let build_pressure = |count: u16, with_print: bool| {
            let mut mir = Vec::new();
            for i in 0..count {
                mir.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                    dst: i,
                    pool_idx: 0,
                    is_f64: true,
                }));
            }
            let acc_start = count;
            mir.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: acc_start,
                pool_idx: 0,
                is_f64: true,
            }));
            for i in 0..count {
                let dst = acc_start + 1 + i;
                mir.push(MirInst::FloatOp(MirFloatOp::Bin {
                    op: FloatBinOp::Add,
                    is_f64: true,
                    dst,
                    lhs: acc_start + i,
                    rhs: i,
                }));
            }
            let last = acc_start + count;
            if with_print {
                mir.push(MirInst::FloatOp(MirFloatOp::Print {
                    src: last,
                    is_f64: true,
                    newline: true,
                }));
            }
            mir.push(MirInst::Ret { src: last });
            mir
        };

        let x64_leaf = LinearScanRegAlloc::allocate(&build_pressure(14, false), IsaKind::X86_64);
        assert!(!x64_leaf.has_calls);
        assert!(x64_leaf.used_fp_pool_indices.len() <= 12);
        assert!(x64_leaf.fp_spill_slots > 0);
        assert_eq!(x64_leaf.spill_slots, 0);

        let x64_call = LinearScanRegAlloc::allocate(&build_pressure(12, true), IsaKind::X86_64);
        assert!(x64_call.has_calls);
        assert!(x64_call.used_fp_pool_indices.len() <= 10);
        assert!(x64_call.fp_spill_slots > 0);

        let a64_leaf = LinearScanRegAlloc::allocate(&build_pressure(23, false), IsaKind::AArch64);
        assert!(!a64_leaf.has_calls);
        assert!(a64_leaf.used_fp_pool_indices.len() <= 21);
        assert!(a64_leaf.fp_spill_slots > 0);

        let a64_call = LinearScanRegAlloc::allocate(&build_pressure(10, true), IsaKind::AArch64);
        assert!(a64_call.has_calls);
        assert!(a64_call.used_fp_pool_indices.len() <= 8);
        assert!(a64_call.fp_spill_slots > 0);
    }

    #[test]
    fn test_a3_wide_vreg_tracking_and_zero_bloat_on_32bit_programs() {
        let pure_32 = vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::BinOp {
                op: crate::core::BinaryOp::Add,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 2 },
        ];
        let plan_32 = LinearScanRegAlloc::allocate(&pure_32, IsaKind::X86_64);
        assert!(!plan_32.has_64bit_vreg);
        assert!(plan_32.wide_vregs.is_empty());
        assert!(!plan_32.is_wide_vreg(2));

        let mixed_64 = vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::LoadImm64 { dst: 1, lo: 42, hi: 1 },
            MirInst::LoadParam64 { dst: 2, param_idx: 0 },
            MirInst::BinOp64 {
                op: crate::core::BinaryOp::Add,
                dst: 3,
                lhs: 1,
                rhs: 2,
            },
            MirInst::BinOp64 {
                op: crate::core::BinaryOp::Lt,
                dst: 4,
                lhs: 3,
                rhs: 1,
            },
            MirInst::IntCvt {
                dst: 5,
                src: 0,
                src_bits: 32,
                dst_bits: 64,
                signed: true,
            },
            MirInst::AtomicOp(MirAtomicOp::Cas {
                dst_old: 6,
                dst_ok: 7,
                ptr_slot: 0,
                expected_reg: 3,
                new_reg: 5,
                width_bytes: 8,
                ord_pair: MirAtomicOp::pack_cas_ord(
                    crate::mir::AtomicOrdering::SeqCst,
                    crate::mir::AtomicOrdering::Acquire,
                ),
            }),
            MirInst::AtomicOp(MirAtomicOp::Load {
                dst: 8,
                ptr_slot: 2,
                width_bytes: 4,
                ordering: crate::mir::AtomicOrdering::Acquire,
            }),
            MirInst::PrintInt64 {
                src: 6,
                signed: true,
                newline: true,
            },
            MirInst::Ret { src: 7 },
        ];
        let plan_64 = LinearScanRegAlloc::allocate(&mixed_64, IsaKind::AArch64);
        assert!(plan_64.has_64bit_vreg);
        assert!(plan_64.has_calls);
        for wide_r in [1u16, 2, 3, 5, 6] {
            assert!(plan_64.is_wide_vreg(wide_r), "vreg {} should be wide", wide_r);
        }
        for narrow_r in [0u16, 4, 7, 8] {
            assert!(!plan_64.is_wide_vreg(narrow_r), "vreg {} should be narrow", narrow_r);
        }
    }

    #[test]
    fn test_a6_loop_depth_weighted_spill_keeps_hot_loop_vars_in_regs() {
        // 8 cold outer vregs (0..8) stay live across a nested depth-2 hot loop using vregs 8..11.
        // Non-leaf x86_64 has 5 GP regs; hot loop vregs (weight >= 100) must get Phys regs
        // while cold outer vregs (weight = 2) are evicted to Spill slots.
        let mut mir = Vec::new();
        for c in 0..8u16 {
            mir.push(MirInst::LoadImm { dst: c, imm: c as i32 });
        }
        mir.push(MirInst::LoadImm { dst: 8, imm: 10 });
        mir.push(MirInst::LoadImm { dst: 9, imm: 20 });
        mir.push(MirInst::Label(0)); // outer loop
        mir.push(MirInst::Label(1)); // inner loop (depth 2)
        mir.push(MirInst::BinOp {
            op: crate::core::BinaryOp::Add,
            dst: 10,
            lhs: 8,
            rhs: 9,
        });
        mir.push(MirInst::BinOp {
            op: crate::core::BinaryOp::Add,
            dst: 11,
            lhs: 10,
            rhs: 8,
        });
        mir.push(MirInst::JumpIfZero { cond_reg: 11, target_label: 1 });
        mir.push(MirInst::JumpIfZero { cond_reg: 10, target_label: 0 });
        for c in 0..8u16 {
            mir.push(MirInst::PrintInt { src: c, newline: false });
        }
        mir.push(MirInst::Ret { src: 11 });

        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert!(plan.spilled_count >= 3, "expected cold outer vregs to spill");
        for hot in [8u16, 9, 10, 11] {
            assert!(
                matches!(plan.loc_of(hot), RegLocation::Phys(_)),
                "hot loop vreg {} should remain in Phys reg, got {:?}",
                hot,
                plan.loc_of(hot)
            );
        }
    }
}
