//! AArch64 (ARMv8-A A64) VFP floating-point (`f32`/`f64`) machine-code encoder and AAPCS64 ABI helpers.

pub(super) mod verifier;
#[cfg(test)]
mod tests;

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, emit_str_sp_word, emit_str_sp_x, enc_add_x_from_sp_imm12,
    enc_add_x_lsl, enc_adr_x, enc_b, enc_b_cond, enc_bl, enc_cmp_w_imm12, enc_csel_w, enc_cset_w,
    enc_ldr_x_uoff, enc_str_x_sp, push_inst, read_vreg, read_vreg_64, read_vreg_into,
    read_vreg_into_64, spill_slot8_offset, spill_word_offset, write_vreg_from_64, SCRATCH0,
    SCRATCH1,
};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{
    call_args_slice, CallArgEntry, FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp, MirInst,
    MirPtrOp,
};
use std::collections::HashMap;

pub(super) const D_SCRATCH0: u8 = 29;
pub(super) const D_SCRATCH1: u8 = 30;
pub(super) const D_SCRATCH2: u8 = 31;

#[inline]
pub(super) fn fp_phys_reg(pool_idx: u8) -> u8 {
    (8 + pool_idx).min(28)
}

#[inline]
pub(super) fn cvt_src_is_float(kind: FloatCvtKind) -> bool {
    matches!(
        kind,
        FloatCvtKind::F32ToI32
            | FloatCvtKind::F64ToI32
            | FloatCvtKind::F32ToU32
            | FloatCvtKind::F64ToU32
            | FloatCvtKind::F32ToI64
            | FloatCvtKind::F64ToI64
            | FloatCvtKind::F32ToU64
            | FloatCvtKind::F64ToU64
            | FloatCvtKind::F32ToF64
            | FloatCvtKind::F64ToF32
            | FloatCvtKind::F32ToBits
            | FloatCvtKind::F64ToBits
    )
}

#[inline]
pub(super) fn cvt_dst_float_kind(kind: FloatCvtKind) -> Option<bool> {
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
        _ => None,
    }
}

#[inline]
pub(super) fn cvt_src_float_kind(kind: FloatCvtKind) -> Option<bool> {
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
        _ => None,
    }
}

/// Scans `mir` to identify all floating-point virtual registers and their precision (`false`=`f32`, `true`=`f64`).
pub(super) fn collect_fp_vregs(mir: &[MirInst]) -> HashMap<u16, bool> {
    let mut fp = HashMap::new();
    for &inst in mir {
        match inst {
            MirInst::FloatOp(fop) => match fop {
                MirFloatOp::LoadConst { dst, is_f64, .. }
                | MirFloatOp::LoadParam { dst, is_f64, .. }
                | MirFloatOp::StackLoad { dst, is_f64, .. } => {
                    fp.insert(dst, is_f64);
                }
                MirFloatOp::Bin {
                    dst,
                    lhs,
                    rhs,
                    is_f64,
                    ..
                } => {
                    fp.insert(dst, is_f64);
                    fp.entry(lhs).or_insert(is_f64);
                    fp.entry(rhs).or_insert(is_f64);
                }
                MirFloatOp::Cmp {
                    lhs, rhs, is_f64, ..
                } => {
                    fp.entry(lhs).or_insert(is_f64);
                    fp.entry(rhs).or_insert(is_f64);
                }
                MirFloatOp::Neg {
                    dst, src, is_f64, ..
                } => {
                    fp.insert(dst, is_f64);
                    fp.entry(src).or_insert(is_f64);
                }
                MirFloatOp::Cvt { kind, dst, src } => {
                    if let Some(is_f64) = cvt_dst_float_kind(kind) {
                        fp.insert(dst, is_f64);
                    }
                    if let Some(is_f64) = cvt_src_float_kind(kind) {
                        fp.entry(src).or_insert(is_f64);
                    }
                }
                MirFloatOp::StackStore { src, is_f64, .. }
                | MirFloatOp::Print { src, is_f64, .. } => {
                    fp.entry(src).or_insert(is_f64);
                }
            },
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr { dst, is_f64, .. }) => {
                fp.insert(dst, is_f64);
            }
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr { src, is_f64, .. }) => {
                fp.entry(src).or_insert(is_f64);
            }
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for &inst in mir {
            if let MirInst::MoveReg { dst, src } = inst {
                if let Some(&kind) = fp.get(&src) {
                    if !fp.contains_key(&dst) {
                        fp.insert(dst, kind);
                        changed = true;
                    }
                } else if let Some(&kind) = fp.get(&dst) {
                    fp.insert(src, kind);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    fp
}

/// Ordered AAPCS64 parameter descriptor pre-scanned from `LoadParam` / `LoadParamPtr` / `MirFloatOp::LoadParam`.
#[derive(Debug, Clone)]
pub(super) struct AapcsParamTable {
    is_float: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AapcsParamLoc {
    GpReg(u8),
    FpReg(u8),
    Stack(usize),
}

impl AapcsParamTable {
    pub(super) fn scan(mir: &[MirInst]) -> Self {
        let mut max_idx = 0usize;
        for &inst in mir {
            if let MirInst::FloatOp(MirFloatOp::LoadParam { param_idx, .. }) = inst {
                max_idx = max_idx.max(param_idx as usize + 1);
            }
        }
        let mut is_float = vec![false; max_idx];
        for &inst in mir {
            if let MirInst::FloatOp(MirFloatOp::LoadParam { param_idx, .. }) = inst {
                is_float[param_idx as usize] = true;
            }
        }
        Self { is_float }
    }

    pub(super) fn loc_of(&self, param_idx: u8) -> AapcsParamLoc {
        let idx = param_idx as usize;
        let is_fp = idx < self.is_float.len() && self.is_float[idx];
        let mut gp_rank = 0usize;
        let mut fp_rank = 0usize;
        let mut stack_slot = 0usize;
        for j in 0..idx {
            if j < self.is_float.len() && self.is_float[j] {
                if fp_rank >= 8 {
                    stack_slot += 1;
                }
                fp_rank += 1;
            } else {
                if gp_rank >= 8 {
                    stack_slot += 1;
                }
                gp_rank += 1;
            }
        }
        if is_fp {
            if fp_rank < 8 {
                AapcsParamLoc::FpReg(fp_rank as u8)
            } else {
                AapcsParamLoc::Stack(stack_slot)
            }
        } else if gp_rank < 8 {
            AapcsParamLoc::GpReg(gp_rank as u8)
        } else {
            AapcsParamLoc::Stack(stack_slot)
        }
    }

    pub(super) fn has_stack_params(&self, mir: &[MirInst]) -> bool {
        mir.iter().any(|inst| match *inst {
            MirInst::LoadParam { param_idx, .. }
            | MirInst::LoadParam64 { param_idx, .. }
            | MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx, .. })
            | MirInst::FloatOp(MirFloatOp::LoadParam { param_idx, .. }) => {
                matches!(self.loc_of(param_idx), AapcsParamLoc::Stack(_))
            }
            _ => false,
        })
    }
}

pub(super) fn collect_callee_saved_fp_regs(plan: &RegAllocPlan) -> Vec<u8> {
    let mut saved = Vec::new();
    for &idx in &plan.used_fp_pool_indices {
        let dreg = fp_phys_reg(idx);
        if (8..=15).contains(&dreg) && !saved.contains(&dreg) {
            saved.push(dreg);
        }
    }
    saved
}

pub(super) fn max_call_extra_out_slots(
    mir: &[MirInst],
    call_args_pool: &[CallArgEntry],
    plan: &RegAllocPlan,
) -> usize {
    mir.iter()
        .filter_map(|inst| match *inst {
            MirInst::Call {
                arg_start,
                arg_count,
                ..
            } => {
                let entries = call_args_slice(call_args_pool, arg_start, arg_count);
                let mut gp_rank = 0usize;
                let mut fp_rank = 0usize;
                let mut stack_cnt = 0usize;
                for entry in entries {
                    let is_fp = !entry.is_ptr()
                        && (entry.is_fp() || plan.vreg_float_kind(entry.reg_or_slot).is_some());
                    if is_fp {
                        if fp_rank >= 8 {
                            stack_cnt += 1;
                        }
                        fp_rank += 1;
                    } else {
                        if gp_rank >= 8 {
                            stack_cnt += 1;
                        }
                        gp_rank += 1;
                    }
                }
                Some(stack_cnt)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

// ============================================================================
// Pure Bitwise A64 VFP Instruction Encoders
// ============================================================================

#[inline(always)]
pub(super) const fn enc_str_d_uoff(dt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xFD00_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((dt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldr_d_uoff(dt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xFD40_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((dt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_str_s_uoff(st: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xBD00_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((st as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldr_s_uoff(st: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xBD40_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((st as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_s(rd: u8, rn: u8) -> u32 {
    0x1E20_4000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_d(rd: u8, rn: u8) -> u32 {
    0x1E60_4000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_s_w(rd: u8, rn: u8) -> u32 {
    0x1E27_0000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_w_s(rd: u8, rn: u8) -> u32 {
    0x1E26_0000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_d_x(rd: u8, rn: u8) -> u32 {
    0x9E67_0000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fmov_x_d(rd: u8, rn: u8) -> u32 {
    0x9E66_0000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fneg_s(rd: u8, rn: u8) -> u32 {
    0x1E21_4000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fneg_d(rd: u8, rn: u8) -> u32 {
    0x1E61_4000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_frintz_s(rd: u8, rn: u8) -> u32 {
    0x1E25_C000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_frintz_d(rd: u8, rn: u8) -> u32 {
    0x1E65_C000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fcvt_d_s(rd: u8, rn: u8) -> u32 {
    0x1E22_C000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fcvt_s_d(rd: u8, rn: u8) -> u32 {
    0x1E62_4000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fp_bin(is_f64: bool, opcode: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    let ftype = if is_f64 { 1u32 << 22 } else { 0u32 };
    0x1E20_0800
        | ftype
        | (((rm as u32) & 0x1F) << 16)
        | ((opcode & 0xF) << 12)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_fcmp(is_f64: bool, rn: u8, rm: u8) -> u32 {
    let ftype = if is_f64 { 1u32 << 22 } else { 0u32 };
    0x1E20_2000 | ftype | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
const fn enc_fcmp_zero(is_f64: bool, rn: u8) -> u32 {
    let ftype = if is_f64 { 1u32 << 22 } else { 0u32 };
    0x1E20_2008 | ftype | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
const fn enc_fp_int_cvt(sf: u32, is_f64: bool, rmode: u32, opcode: u32, rd: u8, rn: u8) -> u32 {
    let ftype = if is_f64 { 1u32 << 22 } else { 0u32 };
    ((sf & 1) << 31)
        | 0x1E20_0000
        | ftype
        | ((rmode & 0x3) << 19)
        | ((opcode & 0x7) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_sxtw(rd: u8, rn: u8) -> u32 {
    0x9340_7C00 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

// ============================================================================
// Stack & Register Helpers
// ============================================================================

pub(super) fn emit_str_d_sp(code: &mut Vec<u8>, dt: u8, slot8: usize) {
    if slot8 < 4096 {
        push_inst(code, enc_str_d_uoff(dt, 31, slot8 as u16));
    } else {
        emit_load_imm_w(code, SCRATCH0, (slot8 * 8) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
        push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
        push_inst(code, enc_str_d_uoff(dt, SCRATCH1, 0));
    }
}

pub(super) fn emit_ldr_d_sp(code: &mut Vec<u8>, dt: u8, slot8: usize) {
    if slot8 < 4096 {
        push_inst(code, enc_ldr_d_uoff(dt, 31, slot8 as u16));
    } else {
        emit_load_imm_w(code, SCRATCH0, (slot8 * 8) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
        push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
        push_inst(code, enc_ldr_d_uoff(dt, SCRATCH1, 0));
    }
}

#[inline]
pub(super) fn emit_fmov_rr(code: &mut Vec<u8>, is_f64: bool, dst: u8, src: u8) {
    if dst != src {
        push_inst(
            code,
            if is_f64 {
                enc_fmov_d(dst, src)
            } else {
                enc_fmov_s(dst, src)
            },
        );
    }
}

pub(super) fn read_fp_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    fp_spill_slot8_base: usize,
    vreg: u16,
    scratch_d: u8,
) -> u8 {
    match plan.fp_loc_of(vreg) {
        RegLocation::Phys(idx) => fp_phys_reg(idx),
        RegLocation::Spill(slot) => {
            emit_ldr_d_sp(code, scratch_d, fp_spill_slot8_base + slot as usize);
            scratch_d
        }
    }
}

pub(super) fn read_fp_vreg_into(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    fp_spill_slot8_base: usize,
    is_f64: bool,
    vreg: u16,
    dst_d: u8,
) {
    match plan.fp_loc_of(vreg) {
        RegLocation::Phys(idx) => {
            let src_d = fp_phys_reg(idx);
            emit_fmov_rr(code, is_f64, dst_d, src_d);
        }
        RegLocation::Spill(slot) => {
            emit_ldr_d_sp(code, dst_d, fp_spill_slot8_base + slot as usize);
        }
    }
}

pub(super) fn write_fp_vreg_from(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    fp_spill_slot8_base: usize,
    is_f64: bool,
    dst_vreg: u16,
    src_d: u8,
) {
    match plan.fp_loc_of(dst_vreg) {
        RegLocation::Phys(idx) => {
            let dst_d = fp_phys_reg(idx);
            emit_fmov_rr(code, is_f64, dst_d, src_d);
        }
        RegLocation::Spill(slot) => {
            emit_str_d_sp(code, src_d, fp_spill_slot8_base + slot as usize);
        }
    }
}

pub(super) fn emit_fp_move_reg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    fp_spill_slot8_base: usize,
    is_f64: bool,
    dst: u16,
    src: u16,
) {
    if dst == src {
        return;
    }
    match plan.fp_loc_of(dst) {
        RegLocation::Phys(idx) => {
            read_fp_vreg_into(code, plan, fp_spill_slot8_base, is_f64, src, fp_phys_reg(idx));
        }
        RegLocation::Spill(slot) => {
            let rd = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            emit_str_d_sp(code, rd, fp_spill_slot8_base + slot as usize);
        }
    }
}

// ============================================================================
// Mixed GP/FP Call Lowering
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_mixed_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    callee_name: String,
    dst: u16,
    call_args: &[CallArgEntry],
) {
    let cnt = call_args.len();
    let mut destinations = vec![AapcsParamLoc::Stack(0); cnt];
    let mut arg_fp_kinds = vec![None; cnt];
    let mut gp_rank = 0usize;
    let mut fp_rank = 0usize;
    let mut stack_slot = 0usize;

    for (i, &entry) in call_args.iter().enumerate() {
        let is_ptr = entry.is_ptr();
        let fp_kind = if is_ptr {
            None
        } else if entry.is_fp() {
            Some(entry.is_wide64())
        } else {
            plan.vreg_float_kind(entry.reg_or_slot)
        };
        arg_fp_kinds[i] = fp_kind;

        destinations[i] = if fp_kind.is_some() {
            let loc = if fp_rank < 8 {
                AapcsParamLoc::FpReg(fp_rank as u8)
            } else {
                let s = stack_slot;
                stack_slot += 1;
                AapcsParamLoc::Stack(s)
            };
            fp_rank += 1;
            loc
        } else {
            let loc = if gp_rank < 8 {
                AapcsParamLoc::GpReg(gp_rank as u8)
            } else {
                let s = stack_slot;
                stack_slot += 1;
                AapcsParamLoc::Stack(s)
            };
            gp_rank += 1;
            loc
        };
    }

    // 1. Store all stack-passed arguments first.
    for (i, &entry) in call_args.iter().enumerate() {
        if let AapcsParamLoc::Stack(slot8) = destinations[i] {
            if entry.is_ptr() {
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, entry.reg_or_slot);
                if entry.is_deref() {
                    push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
                }
                push_inst(code, enc_str_x_sp(SCRATCH0, slot8 as u16));
            } else if let Some(is_f64) = arg_fp_kinds[i] {
                let rd = read_fp_vreg(
                    code,
                    plan,
                    fp_spill_slot8_base,
                    entry.reg_or_slot,
                    D_SCRATCH0,
                );
                if is_f64 {
                    push_inst(code, enc_str_d_uoff(rd, 31, slot8 as u16));
                } else {
                    push_inst(code, enc_str_s_uoff(rd, 31, (slot8 * 2) as u16));
                }
            } else if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
                let r = read_vreg_64(code, plan, pool, spill_word_base, entry.reg_or_slot, SCRATCH0);
                push_inst(code, enc_str_x_sp(r, slot8 as u16));
            } else {
                let r = read_vreg(code, plan, pool, spill_word_base, entry.reg_or_slot, SCRATCH0);
                push_inst(code, super::enc::enc_str_w_uoff(r, 31, (slot8 * 2) as u16));
            }
        }
    }

    // 2. Load all register-passed arguments.
    for (i, &entry) in call_args.iter().enumerate() {
        match destinations[i] {
            AapcsParamLoc::GpReg(reg) => {
                if entry.is_ptr() {
                    emit_agg_addr_x(code, reg, agg_word_base, entry.reg_or_slot);
                    if entry.is_deref() {
                        push_inst(code, enc_ldr_x_uoff(reg, reg, 0));
                    }
                } else {
                    read_vreg_into_64(code, plan, pool, spill_word_base, entry.reg_or_slot, reg);
                }
            }
            AapcsParamLoc::FpReg(freg) => {
                let is_f64 = arg_fp_kinds[i].unwrap_or(true);
                read_fp_vreg_into(
                    code,
                    plan,
                    fp_spill_slot8_base,
                    is_f64,
                    entry.reg_or_slot,
                    freg,
                );
            }
            AapcsParamLoc::Stack(_) => {}
        }
    }

    let call_offset = code.len();
    push_inst(code, enc_bl(0));
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::UserFn(callee_name),
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });

    if let Some(is_f64) = plan.vreg_float_kind(dst) {
        write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, 0);
    } else {
        write_vreg_from_64(code, plan, pool, spill_word_base, dst, 0);
    }
}

// ============================================================================
// `MirFloatOp` Codegen
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_float_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    frame_bytes: usize,
    param_table: &AapcsParamTable,
    float_consts: &[u64],
    fop: MirFloatOp,
) {
    match fop {
        MirFloatOp::LoadConst {
            dst,
            pool_idx,
            is_f64,
        } => {
            let bits = float_consts.get(pool_idx as usize).copied().unwrap_or(0);
            let norm_bits = if is_f64 { bits } else { bits & 0xFFFF_FFFF };
            let (dst_d, spill_slot) = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
            };
            if norm_bits == 0 {
                push_inst(
                    code,
                    if is_f64 {
                        enc_fmov_d_x(dst_d, 31)
                    } else {
                        enc_fmov_s_w(dst_d, 31)
                    },
                );
            } else {
                let adr_off = code.len();
                push_inst(code, enc_adr_x(SCRATCH0, 0));
                push_inst(
                    code,
                    if is_f64 {
                        enc_ldr_d_uoff(dst_d, SCRATCH0, 0)
                    } else {
                        enc_ldr_s_uoff(dst_d, SCRATCH0, 0)
                    },
                );
                relocs.push(CodeReloc {
                    call_offset: adr_off,
                    target: RelocTarget::FloatConst {
                        bits: norm_bits,
                        is_f64,
                    },
                    addr_load_offset: Some(adr_off),
                    aux_addr_load_offset: None,
                });
            }
            if let Some(s) = spill_slot {
                emit_str_d_sp(code, dst_d, fp_spill_slot8_base + s as usize);
            }
        }

        MirFloatOp::LoadParam {
            dst,
            param_idx,
            is_f64,
        } => match param_table.loc_of(param_idx) {
            AapcsParamLoc::FpReg(freg) => {
                write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, freg);
            }
            AapcsParamLoc::GpReg(_) => {
                write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, 0);
            }
            AapcsParamLoc::Stack(stack_slot) => {
                let byte_off = frame_bytes + stack_slot * 8;
                let (dst_d, spill_slot) = match plan.fp_loc_of(dst) {
                    RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                    RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
                };
                if is_f64 {
                    emit_ldr_d_sp(code, dst_d, byte_off / 8);
                } else {
                    let word_idx = byte_off / 4;
                    if word_idx < 4096 {
                        push_inst(code, enc_ldr_s_uoff(dst_d, 31, word_idx as u16));
                    } else {
                        emit_load_imm_w(code, SCRATCH0, byte_off as i32);
                        push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
                        push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
                        push_inst(code, enc_ldr_s_uoff(dst_d, SCRATCH1, 0));
                    }
                }
                if let Some(s) = spill_slot {
                    emit_str_d_sp(code, dst_d, fp_spill_slot8_base + s as usize);
                }
            }
        },

        MirFloatOp::Bin {
            op,
            is_f64,
            dst,
            lhs,
            rhs,
        } => {
            let rl = read_fp_vreg(code, plan, fp_spill_slot8_base, lhs, D_SCRATCH0);
            let rr = read_fp_vreg(code, plan, fp_spill_slot8_base, rhs, D_SCRATCH1);
            let (rd, spill_slot) = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
            };
            match op {
                FloatBinOp::Add => push_inst(code, enc_fp_bin(is_f64, 2, rd, rl, rr)),
                FloatBinOp::Sub => push_inst(code, enc_fp_bin(is_f64, 3, rd, rl, rr)),
                FloatBinOp::Mul => push_inst(code, enc_fp_bin(is_f64, 0, rd, rl, rr)),
                FloatBinOp::Div => push_inst(code, enc_fp_bin(is_f64, 1, rd, rl, rr)),
                FloatBinOp::Rem => {
                    // Preserve `rl` in case `rd == rl` during `fdiv` + `frintz` by using `D_SCRATCH2`.
                    push_inst(code, enc_fp_bin(is_f64, 1, D_SCRATCH2, rl, rr));
                    push_inst(
                        code,
                        if is_f64 {
                            enc_frintz_d(D_SCRATCH2, D_SCRATCH2)
                        } else {
                            enc_frintz_s(D_SCRATCH2, D_SCRATCH2)
                        },
                    );
                    push_inst(code, enc_fcmp_zero(is_f64, D_SCRATCH2));
                    push_inst(code, enc_b_cond(0x0, 16)); // b.eq .is_zero (+16)
                    push_inst(code, enc_fp_bin(is_f64, 0, D_SCRATCH2, D_SCRATCH2, rr));
                    push_inst(code, enc_fp_bin(is_f64, 3, rd, rl, D_SCRATCH2));
                    push_inst(code, enc_b(8)); // b .done (+8)
                    if rd != rl {
                        emit_fmov_rr(code, is_f64, rd, rl);
                    } else {
                        push_inst(code, 0xD503_201F); // nop
                    }
                }
            }
            if let Some(s) = spill_slot {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }

        MirFloatOp::Neg { is_f64, dst, src } => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (rd, spill_slot) = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
            };
            push_inst(
                code,
                if is_f64 {
                    enc_fneg_d(rd, rs)
                } else {
                    enc_fneg_s(rd, rs)
                },
            );
            if let Some(s) = spill_slot {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }

        MirFloatOp::Cmp {
            op,
            is_f64,
            dst,
            lhs,
            rhs,
        } => {
            let rl = read_fp_vreg(code, plan, fp_spill_slot8_base, lhs, D_SCRATCH0);
            let rr = read_fp_vreg(code, plan, fp_spill_slot8_base, rhs, D_SCRATCH1);
            push_inst(code, enc_fcmp(is_f64, rl, rr));
            // NaN sets NZCV = 0011; MI/LS/GT/GE/EQ/NE are all NaN-safe.
            let cond = match op {
                FloatCmpOp::Eq => 0x0, // EQ
                FloatCmpOp::Ne => 0x1, // NE
                FloatCmpOp::Lt => 0x4, // MI (N == 1)
                FloatCmpOp::Le => 0x9, // LS (!C || Z)
                FloatCmpOp::Gt => 0xC, // GT
                FloatCmpOp::Ge => 0xA, // GE
            };
            let (wd, spill_slot) = match plan.loc_of(dst) {
                RegLocation::Phys(idx) => (super::enc::phys_of(pool, idx), None),
                RegLocation::Spill(s) => (SCRATCH0, Some(s)),
            };
            push_inst(code, enc_cset_w(wd, cond));
            if let Some(s) = spill_slot {
                emit_str_sp_word(code, wd, spill_word_offset(plan, spill_word_base, s));
            }
        }

        MirFloatOp::Cvt { kind, dst, src } => {
            emit_float_cvt(
                code,
                plan,
                pool,
                fp_spill_slot8_base,
                spill_word_base,
                kind,
                dst,
                src,
            );
        }

        MirFloatOp::StackLoad {
            dst,
            base_slot,
            index_reg,
            has_index,
            is_f64,
        } => {
            let (dst_d, spill_slot) = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
            };
            if !has_index {
                if is_f64 {
                    emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                    push_inst(code, enc_ldr_d_uoff(dst_d, SCRATCH0, 0));
                } else {
                    let word_idx = agg_word_base + base_slot as usize;
                    if word_idx < 4096 {
                        push_inst(code, enc_ldr_s_uoff(dst_d, 31, word_idx as u16));
                    } else {
                        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                        push_inst(code, enc_ldr_s_uoff(dst_d, SCRATCH0, 0));
                    }
                }
            } else {
                read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
                push_inst(code, enc_cmp_w_imm12(SCRATCH1, 0));
                push_inst(code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                push_inst(
                    code,
                    if is_f64 {
                        enc_ldr_d_uoff(dst_d, SCRATCH0, 0)
                    } else {
                        enc_ldr_s_uoff(dst_d, SCRATCH0, 0)
                    },
                );
            }
            if let Some(s) = spill_slot {
                emit_str_d_sp(code, dst_d, fp_spill_slot8_base + s as usize);
            }
        }

        MirFloatOp::StackStore {
            base_slot,
            index_reg,
            has_index,
            src,
            is_f64,
        } => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            if !has_index {
                if is_f64 {
                    emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                    push_inst(code, enc_str_d_uoff(rs, SCRATCH0, 0));
                } else {
                    let word_idx = agg_word_base + base_slot as usize;
                    if word_idx < 4096 {
                        push_inst(code, enc_str_s_uoff(rs, 31, word_idx as u16));
                    } else {
                        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                        push_inst(code, enc_str_s_uoff(rs, SCRATCH0, 0));
                    }
                }
            } else {
                read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
                push_inst(code, enc_cmp_w_imm12(SCRATCH1, 0));
                push_inst(code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                push_inst(
                    code,
                    if is_f64 {
                        enc_str_d_uoff(rs, SCRATCH0, 0)
                    } else {
                        enc_str_s_uoff(rs, SCRATCH0, 0)
                    },
                );
            }
        }

        MirFloatOp::Print {
            src,
            is_f64,
            newline,
        } => {
            read_fp_vreg_into(code, plan, fp_spill_slot8_base, is_f64, src, 0);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimePrintFloat { is_f64, newline },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_float_cvt(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    kind: FloatCvtKind,
    dst: u16,
    src: u16,
) {
    match kind {
        FloatCvtKind::I32ToF32 | FloatCvtKind::I32ToF64 => {
            let is_f64 = kind == FloatCvtKind::I32ToF64;
            let rw = read_vreg(code, plan, pool, spill_word_base, src, SCRATCH0);
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fp_int_cvt(0, is_f64, 0, 2, rd, rw)); // scvtf s/d, w
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::U32ToF32
        | FloatCvtKind::U32ToF64
        | FloatCvtKind::U64ToF32
        | FloatCvtKind::U64ToF64 => {
            let is_f64 = matches!(kind, FloatCvtKind::U32ToF64 | FloatCvtKind::U64ToF64);
            // Reading a 32-bit GP register zero-extends upper bits when read as Xn; wide reads 64-bit.
            read_vreg_into_64(code, plan, pool, spill_word_base, src, SCRATCH0);
            let sf = if matches!(kind, FloatCvtKind::U64ToF32 | FloatCvtKind::U64ToF64) {
                1
            } else {
                0
            };
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fp_int_cvt(sf, is_f64, 0, 3, rd, SCRATCH0)); // ucvtf s/d, w/x
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::I64ToF32 | FloatCvtKind::I64ToF64 => {
            let is_f64 = kind == FloatCvtKind::I64ToF64;
            let rs = if plan.is_wide_vreg(src) {
                read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH0)
            } else {
                let rw = read_vreg(code, plan, pool, spill_word_base, src, SCRATCH0);
                push_inst(code, enc_sxtw(SCRATCH0, rw));
                SCRATCH0
            };
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fp_int_cvt(1, is_f64, 0, 2, rd, rs)); // scvtf s/d, x
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::F32ToI32
        | FloatCvtKind::F64ToI32
        | FloatCvtKind::F32ToI64
        | FloatCvtKind::F64ToI64 => {
            let is_f64 = matches!(kind, FloatCvtKind::F64ToI32 | FloatCvtKind::F64ToI64);
            let is_64 = matches!(kind, FloatCvtKind::F32ToI64 | FloatCvtKind::F64ToI64);
            let sf = u32::from(is_64);
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (wd, spill) = dst_gp_reg(plan, pool, dst);
            push_inst(code, enc_fp_int_cvt(sf, is_f64, 3, 0, wd, rs)); // fcvtzs w/x, s/d
            if let Some(s) = spill {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, wd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, wd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }
        FloatCvtKind::F32ToU32
        | FloatCvtKind::F64ToU32
        | FloatCvtKind::F32ToU64
        | FloatCvtKind::F64ToU64 => {
            let is_f64 = matches!(kind, FloatCvtKind::F64ToU32 | FloatCvtKind::F64ToU64);
            let is_64 = matches!(kind, FloatCvtKind::F32ToU64 | FloatCvtKind::F64ToU64);
            let sf = u32::from(is_64);
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (wd, spill) = dst_gp_reg(plan, pool, dst);
            push_inst(code, enc_fp_int_cvt(sf, is_f64, 3, 1, wd, rs)); // fcvtzu w/x, s/d
            if let Some(s) = spill {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, wd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, wd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }
        FloatCvtKind::F32ToF64 => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fcvt_d_s(rd, rs));
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::F64ToF32 => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fcvt_s_d(rd, rs));
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::F32ToBits => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (wd, spill) = dst_gp_reg(plan, pool, dst);
            push_inst(code, enc_fmov_w_s(wd, rs));
            if let Some(s) = spill {
                emit_str_sp_word(code, wd, spill_word_offset(plan, spill_word_base, s));
            }
        }
        FloatCvtKind::F32FromBits => {
            let rw = read_vreg(code, plan, pool, spill_word_base, src, SCRATCH0);
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fmov_s_w(rd, rw));
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
        FloatCvtKind::F64ToBits => {
            let rs = read_fp_vreg(code, plan, fp_spill_slot8_base, src, D_SCRATCH0);
            let (xd, spill) = dst_gp_reg(plan, pool, dst);
            push_inst(code, enc_fmov_x_d(xd, rs));
            if let Some(s) = spill {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, xd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, xd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }
        FloatCvtKind::F64FromBits => {
            read_vreg_into_64(code, plan, pool, spill_word_base, src, SCRATCH0);
            let (rd, spill) = dst_fp_reg(plan, dst);
            push_inst(code, enc_fmov_d_x(rd, SCRATCH0));
            if let Some(s) = spill {
                emit_str_d_sp(code, rd, fp_spill_slot8_base + s as usize);
            }
        }
    }
}

#[inline]
fn dst_fp_reg(plan: &RegAllocPlan, dst: u16) -> (u8, Option<u16>) {
    match plan.fp_loc_of(dst) {
        RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
        RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
    }
}

#[inline]
fn dst_gp_reg(plan: &RegAllocPlan, pool: &[(u8, bool)], dst: u16) -> (u8, Option<u16>) {
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => (super::enc::phys_of(pool, idx), None),
        RegLocation::Spill(slot) => (SCRATCH0, Some(slot)),
    }
}
