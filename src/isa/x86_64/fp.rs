//! SSE2 floating-point (`f32`/`f64`) machine-code encoder and ABI layout helpers for `isa::x86_64`.

use super::enc::{
    emit_call_rel32, emit_rbp_disp, load_vreg, load_vreg_wide, store_vreg, store_vreg_wide,
    PhysReg, EAX,
};
use crate::core::AbiKind;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{
    call_args_slice, CallArgEntry, FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp, MirInst,
    MirPtrOp,
};
use std::collections::HashMap;

pub(super) const XMM0: u8 = 0;
pub(super) const XMM1: u8 = 1;
pub(super) const XMM2: u8 = 2;
pub(super) const XMM3: u8 = 3;

#[derive(Debug, Clone, Copy)]
pub(super) struct FrameLayout {
    pub(super) cs_bytes: i32,
    pub(super) fp_spill_base: usize,
    pub(super) xmm_save_base: usize,
    pub(super) call_xmm_base: usize,
    pub(super) agg_end: usize,
}

impl FrameLayout {
    #[inline]
    pub(super) fn fp_spill_disp(&self, slot: u16) -> i32 {
        -((self.fp_spill_base + (slot as usize + 1) * 8) as i32)
    }

    #[inline]
    pub(super) fn xmm_save_disp(&self, idx: usize) -> i32 {
        -((self.xmm_save_base + (idx + 1) * 16) as i32)
    }

    #[inline]
    pub(super) fn call_xmm_disp(&self, idx: usize) -> i32 {
        -((self.call_xmm_base + (idx + 1) * 8) as i32)
    }

    #[inline]
    pub(super) fn agg_slot_disp(&self, slot: u16) -> i32 {
        -(self.agg_end as i32) + (slot as i32) * 4
    }
}

#[inline]
pub(super) fn fp_phys_reg(has_calls: bool, pool_idx: u8) -> u8 {
    let base = if has_calls { 6 } else { 4 };
    (base + pool_idx).min(15)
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

/// Ordered parameter signature pre-scanned from `LoadParam` / `LoadParamPtr` / `MirFloatOp::LoadParam`.
#[derive(Debug, Clone)]
pub(super) struct ParamAbiTable {
    is_float: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParamSlotLoc {
    GpReg(PhysReg),
    FpReg(u8),
    Stack(usize),
}

impl ParamAbiTable {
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

    pub(super) fn loc_of(&self, abi: AbiKind, param_idx: u8, param_regs: &[PhysReg]) -> ParamSlotLoc {
        let idx = param_idx as usize;
        let is_fp = idx < self.is_float.len() && self.is_float[idx];
        match abi {
            AbiKind::Win64 => {
                if idx < param_regs.len() {
                    if is_fp {
                        ParamSlotLoc::FpReg(idx as u8)
                    } else {
                        ParamSlotLoc::GpReg(param_regs[idx])
                    }
                } else {
                    ParamSlotLoc::Stack(idx - param_regs.len())
                }
            }
            _ => {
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
                        if gp_rank >= param_regs.len() {
                            stack_slot += 1;
                        }
                        gp_rank += 1;
                    }
                }
                if is_fp {
                    if fp_rank < 8 {
                        ParamSlotLoc::FpReg(fp_rank as u8)
                    } else {
                        ParamSlotLoc::Stack(stack_slot)
                    }
                } else if gp_rank < param_regs.len() {
                    ParamSlotLoc::GpReg(param_regs[gp_rank])
                } else {
                    ParamSlotLoc::Stack(stack_slot)
                }
            }
        }
    }

    pub(super) fn has_stack_params(&self, mir: &[MirInst], abi: AbiKind, param_regs: &[PhysReg]) -> bool {
        mir.iter().any(|inst| match *inst {
            MirInst::LoadParam { param_idx, .. }
            | MirInst::LoadParam64 { param_idx, .. }
            | MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx, .. })
            | MirInst::FloatOp(MirFloatOp::LoadParam { param_idx, .. }) => {
                matches!(self.loc_of(abi, param_idx, param_regs), ParamSlotLoc::Stack(_))
            }
            _ => false,
        })
    }
}

/// Computes Win64 callee-saved XMM register indices (`xmm6..xmm15`, full 128-bit save/restore).
pub(super) fn compute_win64_saved_xmms(abi: AbiKind, plan: &RegAllocPlan) -> Vec<u8> {
    if abi != AbiKind::Win64 {
        return Vec::new();
    }
    let mut saved = Vec::new();
    for &pool_idx in &plan.used_fp_pool_indices {
        let hw = fp_phys_reg(plan.has_calls, pool_idx);
        if hw >= 6 && !saved.contains(&hw) {
            saved.push(hw);
        }
    }
    saved
}

/// Computes SysV64 caller-saved XMM register indices across calls (`xmm6..xmm15`).
pub(super) fn compute_sysv_call_saved_xmms(abi: AbiKind, plan: &RegAllocPlan) -> Vec<(u8, u8)> {
    if abi == AbiKind::Win64 || !plan.has_calls {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &pool_idx in &plan.used_fp_pool_indices {
        let hw = fp_phys_reg(true, pool_idx);
        if !out.iter().any(|&(p, _)| p == pool_idx) {
            out.push((pool_idx, hw));
        }
    }
    out
}

pub(super) fn emit_save_xmms_win64(code: &mut Vec<u8>, layout: &FrameLayout, saved_xmms: &[u8]) {
    for (i, &xmm) in saved_xmms.iter().enumerate() {
        emit_movdqu_store_rbp(code, layout.xmm_save_disp(i), xmm);
    }
}

pub(super) fn emit_restore_xmms_win64(code: &mut Vec<u8>, layout: &FrameLayout, saved_xmms: &[u8]) {
    for (i, &xmm) in saved_xmms.iter().enumerate().rev() {
        emit_movdqu_load_rbp(code, xmm, layout.xmm_save_disp(i));
    }
}

pub(super) fn emit_sysv_call_save_xmms(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
) {
    for (i, &(_, hw)) in call_save_xmms.iter().enumerate() {
        emit_sse_store_rbp(code, true, layout.call_xmm_disp(i), hw);
    }
}

pub(super) fn emit_sysv_call_restore_xmms(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
) {
    for (i, &(_, hw)) in call_save_xmms.iter().enumerate() {
        emit_sse_load_rbp(code, true, hw, layout.call_xmm_disp(i));
    }
}

// ============================================================================
// Low-level SSE2 Instruction Encoders
// ============================================================================

#[inline]
fn emit_sse_rex(code: &mut Vec<u8>, reg_field: u8, rm_field: u8, rex_w: bool) {
    let rex = (if rex_w { 0x08 } else { 0 })
        | (if reg_field >= 8 { 0x04 } else { 0 })
        | (if rm_field >= 8 { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
}

#[inline]
pub(super) fn emit_sse_rr(
    code: &mut Vec<u8>,
    prefix: Option<u8>,
    opcode: u8,
    dst: u8,
    src: u8,
    rex_w: bool,
) {
    if let Some(p) = prefix {
        code.push(p);
    }
    emit_sse_rex(code, dst, src, rex_w);
    code.push(0x0F);
    code.push(opcode);
    code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
}

#[inline]
pub(super) fn emit_mov_fp_rr(code: &mut Vec<u8>, is_f64: bool, dst: u8, src: u8) {
    if dst != src {
        emit_sse_rr(
            code,
            Some(if is_f64 { 0xF2 } else { 0xF3 }),
            0x10,
            dst,
            src,
            false,
        );
    }
}

#[inline]
pub(super) fn emit_sse_load_rbp(code: &mut Vec<u8>, is_f64: bool, dst_xmm: u8, disp: i32) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if dst_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x10]);
    emit_rbp_disp(code, dst_xmm & 7, disp);
}

#[inline]
pub(super) fn emit_sse_store_rbp(code: &mut Vec<u8>, is_f64: bool, disp: i32, src_xmm: u8) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if src_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x11]);
    emit_rbp_disp(code, src_xmm & 7, disp);
}

#[inline]
pub(super) fn emit_movdqu_store_rbp(code: &mut Vec<u8>, disp: i32, src_xmm: u8) {
    code.push(0xF3);
    if src_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x7F]);
    emit_rbp_disp(code, src_xmm & 7, disp);
}

#[inline]
pub(super) fn emit_movdqu_load_rbp(code: &mut Vec<u8>, dst_xmm: u8, disp: i32) {
    code.push(0xF3);
    if dst_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x6F]);
    emit_rbp_disp(code, dst_xmm & 7, disp);
}

#[inline]
fn emit_sse_store_rsp(code: &mut Vec<u8>, is_f64: bool, off: usize, src_xmm: u8) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if src_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x11]);
    let rf = (src_xmm & 7) << 3;
    if off == 0 {
        code.extend_from_slice(&[0x04 | rf, 0x24]);
    } else if off <= 127 {
        code.extend_from_slice(&[0x44 | rf, 0x24, off as u8]);
    } else {
        code.extend_from_slice(&[0x84 | rf, 0x24]);
        code.extend_from_slice(&(off as i32).to_le_bytes());
    }
}

/// Emits `movsd/movss xmm, [rip + disp32]` and returns the `disp32` byte offset.
#[inline]
fn emit_sse_load_rip(code: &mut Vec<u8>, is_f64: bool, dst_xmm: u8) -> usize {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if dst_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x10, 0x05 | ((dst_xmm & 7) << 3)]);
    let disp_off = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());
    disp_off
}

#[inline]
fn emit_float_const_load(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    dst_xmm: u8,
    bits: u64,
    is_f64: bool,
) {
    let norm_bits = if is_f64 { bits } else { bits & 0xFFFF_FFFF };
    if norm_bits == 0 {
        emit_sse_rr(code, None, 0x57, dst_xmm, dst_xmm, false); // xorps dst, dst
    } else {
        let disp_off = emit_sse_load_rip(code, is_f64, dst_xmm);
        relocs.push(CodeReloc {
            call_offset: disp_off,
            target: RelocTarget::FloatConst {
                bits: norm_bits,
                is_f64,
            },
            addr_load_offset: Some(disp_off),
            aux_addr_load_offset: None,
        });
    }
}

// ============================================================================
// FP Virtual Register Load/Store & Move
// ============================================================================

#[inline]
pub(super) fn load_fp_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    is_f64: bool,
    dst_xmm: u8,
    vreg: u16,
) {
    match plan.fp_loc_of(vreg) {
        RegLocation::Phys(idx) => {
            let src_xmm = fp_phys_reg(plan.has_calls, idx);
            emit_mov_fp_rr(code, is_f64, dst_xmm, src_xmm);
        }
        RegLocation::Spill(slot) => {
            emit_sse_load_rbp(code, is_f64, dst_xmm, layout.fp_spill_disp(slot));
        }
    }
}

#[inline]
pub(super) fn store_fp_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    is_f64: bool,
    dst_vreg: u16,
    src_xmm: u8,
) {
    match plan.fp_loc_of(dst_vreg) {
        RegLocation::Phys(idx) => {
            let dst_xmm = fp_phys_reg(plan.has_calls, idx);
            emit_mov_fp_rr(code, is_f64, dst_xmm, src_xmm);
        }
        RegLocation::Spill(slot) => {
            emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), src_xmm);
        }
    }
}

pub(super) fn emit_fp_move_reg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    is_f64: bool,
    dst: u16,
    src: u16,
) {
    if dst == src {
        return;
    }
    match (plan.fp_loc_of(dst), plan.fp_loc_of(src)) {
        (RegLocation::Phys(d), RegLocation::Phys(s)) => {
            let dh = fp_phys_reg(plan.has_calls, d);
            let sh = fp_phys_reg(plan.has_calls, s);
            emit_mov_fp_rr(code, is_f64, dh, sh);
        }
        (RegLocation::Phys(d), RegLocation::Spill(s)) => {
            let dh = fp_phys_reg(plan.has_calls, d);
            emit_sse_load_rbp(code, is_f64, dh, layout.fp_spill_disp(s));
        }
        (RegLocation::Spill(d), RegLocation::Phys(s)) => {
            let sh = fp_phys_reg(plan.has_calls, s);
            emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(d), sh);
        }
        (RegLocation::Spill(d), RegLocation::Spill(s)) => {
            if d != s {
                emit_sse_load_rbp(code, is_f64, XMM0, layout.fp_spill_disp(s));
                emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(d), XMM0);
            }
        }
    }
}

// ============================================================================
// Call Lowering with Mixed GP/FP ABI Dispatch
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_mixed_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    shadow: usize,
    call_save_xmms: &[(u8, u8)],
    callee_name: String,
    dst: u16,
    call_args: &[CallArgEntry],
) {
    let cnt = call_args.len();
    let mut destinations = vec![ParamSlotLoc::Stack(0); cnt];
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

        destinations[i] = match abi {
            AbiKind::Win64 => {
                if i < param_regs.len() {
                    if fp_kind.is_some() {
                        ParamSlotLoc::FpReg(i as u8)
                    } else {
                        ParamSlotLoc::GpReg(param_regs[i])
                    }
                } else {
                    ParamSlotLoc::Stack(i - param_regs.len())
                }
            }
            _ => {
                if fp_kind.is_some() {
                    let loc = if fp_rank < 8 {
                        ParamSlotLoc::FpReg(fp_rank as u8)
                    } else {
                        let s = stack_slot;
                        stack_slot += 1;
                        ParamSlotLoc::Stack(s)
                    };
                    fp_rank += 1;
                    loc
                } else {
                    let loc = if gp_rank < param_regs.len() {
                        ParamSlotLoc::GpReg(param_regs[gp_rank])
                    } else {
                        let s = stack_slot;
                        stack_slot += 1;
                        ParamSlotLoc::Stack(s)
                    };
                    gp_rank += 1;
                    loc
                }
            }
        };
    }

    // SysV64: save active caller-saved XMM pool registers before touching xmm0..xmm7.
    if !call_save_xmms.is_empty() {
        emit_sysv_call_save_xmms(code, layout, call_save_xmms);
    }

    // 1. Store all stack-passed arguments first.
    for (i, &entry) in call_args.iter().enumerate() {
        if let ParamSlotLoc::Stack(slot) = destinations[i] {
            let out_off = shadow + slot * 8;
            if entry.is_ptr() {
                let disp = layout.agg_slot_disp(entry.reg_or_slot);
                let op = if entry.is_deref() { 0x8B } else { 0x8D };
                code.extend_from_slice(&[0x48, op]);
                emit_rbp_disp(code, EAX.hw, disp);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            } else if let Some(is_f64) = arg_fp_kinds[i] {
                load_fp_arg_into(
                    code,
                    plan,
                    layout,
                    call_save_xmms,
                    is_f64,
                    XMM0,
                    entry.reg_or_slot,
                );
                emit_sse_store_rsp(code, is_f64, out_off, XMM0);
            } else if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
                load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, entry.reg_or_slot);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            } else {
                load_vreg(code, plan, pool, layout.cs_bytes, EAX, entry.reg_or_slot);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            }
        }
    }

    // 2. Load all register-passed arguments.
    for (i, &entry) in call_args.iter().enumerate() {
        match destinations[i] {
            ParamSlotLoc::GpReg(preg) => {
                if entry.is_ptr() {
                    let disp = layout.agg_slot_disp(entry.reg_or_slot);
                    let rex = 0x48 | if preg.ext { 0x04 } else { 0 };
                    let op = if entry.is_deref() { 0x8B } else { 0x8D };
                    code.extend_from_slice(&[rex, op]);
                    emit_rbp_disp(code, preg.hw, disp);
                } else {
                    load_vreg_wide(code, plan, pool, layout.cs_bytes, preg, entry.reg_or_slot);
                }
            }
            ParamSlotLoc::FpReg(xmm_arg) => {
                let is_f64 = arg_fp_kinds[i].unwrap_or(true);
                load_fp_arg_into(
                    code,
                    plan,
                    layout,
                    call_save_xmms,
                    is_f64,
                    xmm_arg,
                    entry.reg_or_slot,
                );
            }
            ParamSlotLoc::Stack(_) => {}
        }
    }

    let call_offset = emit_call_rel32(code);
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::UserFn(callee_name),
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });

    if !call_save_xmms.is_empty() {
        emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
    }

    if let Some(is_f64) = plan.vreg_float_kind(dst) {
        store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
    } else {
        store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
    }
}

/// Loads an FP argument for `Call`, reading from the SysV call-save spill slot if saved to prevent
/// `xmm6`/`xmm7` clobbering across 7+ FP argument moves.
fn load_fp_arg_into(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    is_f64: bool,
    dst_xmm: u8,
    vreg: u16,
) {
    if !call_save_xmms.is_empty() {
        if let RegLocation::Phys(idx) = plan.fp_loc_of(vreg) {
            if let Some(pos) = call_save_xmms.iter().position(|&(p, _)| p == idx) {
                emit_sse_load_rbp(code, is_f64, dst_xmm, layout.call_xmm_disp(pos));
                return;
            }
        }
    }
    load_fp_vreg(code, plan, layout, is_f64, dst_xmm, vreg);
}

pub(super) fn max_call_extra_out_slots(
    mir: &[MirInst],
    call_args_pool: &[CallArgEntry],
    abi: AbiKind,
    param_regs: &[PhysReg],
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
                if abi == AbiKind::Win64 {
                    Some(entries.len().saturating_sub(param_regs.len()))
                } else {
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
                            if gp_rank >= param_regs.len() {
                                stack_cnt += 1;
                            }
                            gp_rank += 1;
                        }
                    }
                    Some(stack_cnt)
                }
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

// ============================================================================
// `MirFloatOp` Codegen
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_float_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    param_table: &ParamAbiTable,
    call_save_xmms: &[(u8, u8)],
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
            match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => {
                    let dst_xmm = fp_phys_reg(plan.has_calls, idx);
                    emit_float_const_load(code, relocs, dst_xmm, bits, is_f64);
                }
                RegLocation::Spill(slot) => {
                    emit_float_const_load(code, relocs, XMM0, bits, is_f64);
                    emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), XMM0);
                }
            }
        }

        MirFloatOp::LoadParam {
            dst,
            param_idx,
            is_f64,
        } => match param_table.loc_of(abi, param_idx, param_regs) {
            ParamSlotLoc::FpReg(xmm_arg) => {
                store_fp_vreg(code, plan, layout, is_f64, dst, xmm_arg);
            }
            ParamSlotLoc::GpReg(_) => {
                // Fallback if integer slot holds raw bits (unlikely under typed MIR).
                store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
            }
            ParamSlotLoc::Stack(stack_slot) => {
                let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
                let disp = 16 + in_shadow + (stack_slot as i32) * 8;
                match plan.fp_loc_of(dst) {
                    RegLocation::Phys(idx) => {
                        let dst_xmm = fp_phys_reg(plan.has_calls, idx);
                        emit_sse_load_rbp(code, is_f64, dst_xmm, disp);
                    }
                    RegLocation::Spill(slot) => {
                        emit_sse_load_rbp(code, is_f64, XMM0, disp);
                        emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), XMM0);
                    }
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
            load_fp_vreg(code, plan, layout, is_f64, XMM0, lhs);
            load_fp_vreg(code, plan, layout, is_f64, XMM1, rhs);
            let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
            match op {
                FloatBinOp::Add => emit_sse_rr(code, prefix, 0x58, XMM0, XMM1, false),
                FloatBinOp::Sub => emit_sse_rr(code, prefix, 0x5C, XMM0, XMM1, false),
                FloatBinOp::Mul => emit_sse_rr(code, prefix, 0x59, XMM0, XMM1, false),
                FloatBinOp::Div => emit_sse_rr(code, prefix, 0x5E, XMM0, XMM1, false),
                FloatBinOp::Rem => emit_sse2_float_rem(code, is_f64),
            }
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }

        MirFloatOp::Neg { is_f64, dst, src } => {
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            let mask_bits = if is_f64 {
                0x8000_0000_0000_0000u64
            } else {
                0x8000_0000u64
            };
            // Load 4B/8B mask via movss/movsd into XMM1 (never 16B aligned m128 memory operand) then xorpd/xorps reg-reg.
            emit_float_const_load(code, relocs, XMM1, mask_bits, is_f64);
            let xor_prefix = if is_f64 { Some(0x66) } else { None };
            emit_sse_rr(code, xor_prefix, 0x57, XMM0, XMM1, false);
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }

        MirFloatOp::Cmp {
            op,
            is_f64,
            dst,
            lhs,
            rhs,
        } => {
            load_fp_vreg(code, plan, layout, is_f64, XMM0, lhs);
            load_fp_vreg(code, plan, layout, is_f64, XMM1, rhs);
            let ucomi_prefix = if is_f64 { Some(0x66) } else { None };
            match op {
                FloatCmpOp::Eq => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
                    code.extend_from_slice(&[
                        0x0F, 0x94, 0xC0, // sete al
                        0x0F, 0x9B, 0xC1, // setnp cl
                        0x20, 0xC8, // and al, cl
                        0x0F, 0xB6, 0xC0, // movzx eax, al
                    ]);
                }
                FloatCmpOp::Ne => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
                    code.extend_from_slice(&[
                        0x0F, 0x95, 0xC0, // setne al
                        0x0F, 0x9A, 0xC1, // setp cl
                        0x08, 0xC8, // or al, cl
                        0x0F, 0xB6, 0xC0, // movzx eax, al
                    ]);
                }
                FloatCmpOp::Gt => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
                    code.extend_from_slice(&[0x0F, 0x97, 0xC0, 0x0F, 0xB6, 0xC0]); // seta al; movzx eax, al
                }
                FloatCmpOp::Ge => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
                    code.extend_from_slice(&[0x0F, 0x93, 0xC0, 0x0F, 0xB6, 0xC0]); // setae al; movzx eax, al
                }
                FloatCmpOp::Lt => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM1, XMM0, false); // swap operands: rhs > lhs
                    code.extend_from_slice(&[0x0F, 0x97, 0xC0, 0x0F, 0xB6, 0xC0]);
                }
                FloatCmpOp::Le => {
                    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM1, XMM0, false); // swap operands: rhs >= lhs
                    code.extend_from_slice(&[0x0F, 0x93, 0xC0, 0x0F, 0xB6, 0xC0]);
                }
            }
            store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
        }

        MirFloatOp::Cvt { kind, dst, src } => {
            emit_float_cvt(code, relocs, plan, pool, layout, kind, dst, src);
        }

        MirFloatOp::StackLoad {
            dst,
            base_slot,
            index_reg,
            has_index,
            is_f64,
        } => {
            let disp = layout.agg_slot_disp(base_slot);
            if has_index {
                load_vreg(code, plan, pool, layout.cs_bytes, EAX, index_reg);
                code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                let dst_xmm = match plan.fp_loc_of(dst) {
                    RegLocation::Phys(idx) => fp_phys_reg(plan.has_calls, idx),
                    RegLocation::Spill(_) => XMM0,
                };
                emit_sse_indexed_load(code, is_f64, dst_xmm, disp);
                if let RegLocation::Spill(slot) = plan.fp_loc_of(dst) {
                    emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), XMM0);
                }
            } else {
                match plan.fp_loc_of(dst) {
                    RegLocation::Phys(idx) => {
                        let dst_xmm = fp_phys_reg(plan.has_calls, idx);
                        emit_sse_load_rbp(code, is_f64, dst_xmm, disp);
                    }
                    RegLocation::Spill(slot) => {
                        emit_sse_load_rbp(code, is_f64, XMM0, disp);
                        emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), XMM0);
                    }
                }
            }
        }

        MirFloatOp::StackStore {
            base_slot,
            index_reg,
            has_index,
            src,
            is_f64,
        } => {
            let disp = layout.agg_slot_disp(base_slot);
            if has_index {
                load_vreg(code, plan, pool, layout.cs_bytes, EAX, index_reg);
                code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
                emit_sse_indexed_store(code, is_f64, disp, XMM0);
            } else {
                match plan.fp_loc_of(src) {
                    RegLocation::Phys(idx) => {
                        let src_xmm = fp_phys_reg(plan.has_calls, idx);
                        emit_sse_store_rbp(code, is_f64, disp, src_xmm);
                    }
                    RegLocation::Spill(slot) => {
                        emit_sse_load_rbp(code, is_f64, XMM0, layout.fp_spill_disp(slot));
                        emit_sse_store_rbp(code, is_f64, disp, XMM0);
                    }
                }
            }
        }

        MirFloatOp::Print {
            src,
            is_f64,
            newline,
        } => {
            if !call_save_xmms.is_empty() {
                emit_sysv_call_save_xmms(code, layout, call_save_xmms);
            }
            if !call_save_xmms.is_empty() {
                load_fp_arg_into(code, plan, layout, call_save_xmms, is_f64, XMM0, src);
            } else {
                load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            }
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimePrintFloat { is_f64, newline },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
            if !call_save_xmms.is_empty() {
                emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
            }
        }
    }
}

#[inline]
fn emit_sse_indexed_load(code: &mut Vec<u8>, is_f64: bool, dst_xmm: u8, disp: i32) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if dst_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x10]);
    let rf = (dst_xmm & 7) << 3;
    if (-128..=127).contains(&disp) {
        code.extend_from_slice(&[0x44 | rf, 0x8D, disp as i8 as u8]);
    } else {
        code.extend_from_slice(&[0x84 | rf, 0x8D]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_sse_indexed_store(code: &mut Vec<u8>, is_f64: bool, disp: i32, src_xmm: u8) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if src_xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x11]);
    let rf = (src_xmm & 7) << 3;
    if (-128..=127).contains(&disp) {
        code.extend_from_slice(&[0x44 | rf, 0x8D, disp as i8 as u8]);
    } else {
        code.extend_from_slice(&[0x84 | rf, 0x8D]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Computes IEEE-754 `xmm0 = xmm0 - trunc(xmm0 / xmm1) * xmm1` using pure SSE2 instructions.
fn emit_sse2_float_rem(code: &mut Vec<u8>, is_f64: bool) {
    let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
    let ucomi_prefix = if is_f64 { Some(0x66) } else { None };

    // xmm2 = xmm0 / xmm1
    emit_mov_fp_rr(code, is_f64, XMM2, XMM0);
    emit_sse_rr(code, prefix, 0x5E, XMM2, XMM1, false); // divsd/divss xmm2, xmm1

    // cvttsd2si/cvttss2si rax, xmm2
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM2, true);
    // mov rcx, 0x8000_0000_0000_0000; cmp rax, rcx; je .special
    code.extend_from_slice(&[0x48, 0xB9]);
    code.extend_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    code.extend_from_slice(&[0x74, 0x00]); // je .special
    let je_special_end = code.len();

    // Normal finite |q| < 2^63: if rax == 0, return xmm0 unchanged (preserves -0.0 and x % Inf).
    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    code.extend_from_slice(&[0x74, 0x00]); // jz .done
    let jz_done_end = code.len();

    // cvtsi2sd/cvtsi2ss xmm2, rax; mulsd/mulss xmm2, xmm1; subsd/subss xmm0, xmm2
    emit_sse_rr(code, prefix, 0x2A, XMM2, EAX.hw, true);
    emit_sse_rr(code, prefix, 0x59, XMM2, XMM1, false);
    emit_sse_rr(code, prefix, 0x5C, XMM0, XMM2, false);
    code.extend_from_slice(&[0xEB, 0x00]); // jmp .done
    let jmp_done_end = code.len();

    // .special: either NaN/Inf or finite |q| >= 2^63 (already exact integer in IEEE-754).
    let special_pos = code.len();
    code[je_special_end - 1] = (special_pos - je_special_end) as u8;
    emit_mov_fp_rr(code, is_f64, XMM3, XMM2);
    emit_sse_rr(code, prefix, 0x5C, XMM3, XMM3, false); // xmm3 = q - q (NaN iff q is NaN/Inf)
    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM3, XMM3, false);
    code.extend_from_slice(&[0x7A, 0x00]); // jp .nan
    let jp_nan_end = code.len();

    // Finite |q| >= 2^63: trunc(q) == q, so xmm0 -= xmm2 * xmm1.
    emit_sse_rr(code, prefix, 0x59, XMM2, XMM1, false);
    emit_sse_rr(code, prefix, 0x5C, XMM0, XMM2, false);
    code.extend_from_slice(&[0xEB, 0x00]); // jmp .done
    let jmp_done2_end = code.len();

    // .nan:
    let nan_pos = code.len();
    code[jp_nan_end - 1] = (nan_pos - jp_nan_end) as u8;
    emit_mov_fp_rr(code, is_f64, XMM0, XMM3);

    let done_pos = code.len();
    code[jz_done_end - 1] = (done_pos - jz_done_end) as u8;
    code[jmp_done_end - 1] = (done_pos - jmp_done_end) as u8;
    code[jmp_done2_end - 1] = (done_pos - jmp_done2_end) as u8;
}

#[allow(clippy::too_many_arguments)]
fn emit_float_cvt(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    kind: FloatCvtKind,
    dst: u16,
    src: u16,
) {
    match kind {
        FloatCvtKind::I32ToF32 | FloatCvtKind::I32ToF64 => {
            let is_f64 = kind == FloatCvtKind::I32ToF64;
            load_vreg(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_sse_rr(
                code,
                Some(if is_f64 { 0xF2 } else { 0xF3 }),
                0x2A,
                XMM0,
                EAX.hw,
                false,
            );
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }
        FloatCvtKind::U32ToF32 | FloatCvtKind::U32ToF64 => {
            let is_f64 = kind == FloatCvtKind::U32ToF64;
            // 32-bit GP move into EAX zero-extends into RAX.
            load_vreg(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_sse_rr(
                code,
                Some(if is_f64 { 0xF2 } else { 0xF3 }),
                0x2A,
                XMM0,
                EAX.hw,
                true,
            );
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }
        FloatCvtKind::U64ToF32 | FloatCvtKind::U64ToF64 => {
            let is_f64 = kind == FloatCvtKind::U64ToF64;
            let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
            if plan.is_wide_vreg(src) {
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x79, 0x00]); // test rax, rax; jns .non_neg
                let jns_pos = code.len();
                code.extend_from_slice(&[
                    0x48, 0x89, 0xC1, // mov rcx, rax
                    0x48, 0xD1, 0xE8, // shr rax, 1
                    0x83, 0xE1, 0x01, // and ecx, 1
                    0x48, 0x09, 0xC8, // or rax, rcx
                ]);
                emit_sse_rr(code, prefix, 0x2A, XMM0, EAX.hw, true);
                emit_sse_rr(code, prefix, 0x58, XMM0, XMM0, false); // addss/addsd xmm0, xmm0
                code.extend_from_slice(&[0xEB, 0x00]); // jmp .done
                let jmp_done = code.len();
                let non_neg_pos = code.len();
                code[jns_pos - 1] = (non_neg_pos - jns_pos) as u8;
                emit_sse_rr(code, prefix, 0x2A, XMM0, EAX.hw, true);
                let done_pos = code.len();
                code[jmp_done - 1] = (done_pos - jmp_done) as u8;
            } else {
                emit_sse_rr(code, prefix, 0x2A, XMM0, EAX.hw, true);
            }
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }
        FloatCvtKind::I64ToF32 | FloatCvtKind::I64ToF64 => {
            let is_f64 = kind == FloatCvtKind::I64ToF64;
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
            if !plan.is_wide_vreg(src) {
                code.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
            }
            emit_sse_rr(
                code,
                Some(if is_f64 { 0xF2 } else { 0xF3 }),
                0x2A,
                XMM0,
                EAX.hw,
                true,
            );
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }
        FloatCvtKind::F32ToI32 | FloatCvtKind::F64ToI32 => {
            let is_f64 = kind == FloatCvtKind::F64ToI32;
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            emit_sat_f_to_i32(code, is_f64);
            store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F32ToU32 | FloatCvtKind::F64ToU32 => {
            let is_f64 = kind == FloatCvtKind::F64ToU32;
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            emit_sat_f_to_u32(code, is_f64);
            store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F32ToI64 | FloatCvtKind::F64ToI64 => {
            let is_f64 = kind == FloatCvtKind::F64ToI64;
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            emit_sat_f_to_i64(code, is_f64);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F32ToU64 | FloatCvtKind::F64ToU64 => {
            let is_f64 = kind == FloatCvtKind::F64ToU64;
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
            emit_sat_f_to_u64(code, relocs, is_f64);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F32ToF64 => {
            load_fp_vreg(code, plan, layout, false, XMM0, src);
            emit_sse_rr(code, Some(0xF3), 0x5A, XMM0, XMM0, false); // cvtss2sd xmm0, xmm0
            store_fp_vreg(code, plan, layout, true, dst, XMM0);
        }
        FloatCvtKind::F64ToF32 => {
            load_fp_vreg(code, plan, layout, true, XMM0, src);
            emit_sse_rr(code, Some(0xF2), 0x5A, XMM0, XMM0, false); // cvtsd2ss xmm0, xmm0
            store_fp_vreg(code, plan, layout, false, dst, XMM0);
        }
        FloatCvtKind::F32ToBits => {
            load_fp_vreg(code, plan, layout, false, XMM0, src);
            emit_sse_rr(code, Some(0x66), 0x7E, EAX.hw, XMM0, false); // movd eax, xmm0
            store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F32FromBits => {
            load_vreg(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_sse_rr(code, Some(0x66), 0x6E, XMM0, EAX.hw, false); // movd xmm0, eax
            store_fp_vreg(code, plan, layout, false, dst, XMM0);
        }
        FloatCvtKind::F64ToBits => {
            load_fp_vreg(code, plan, layout, true, XMM0, src);
            emit_sse_rr(code, Some(0x66), 0x7E, EAX.hw, XMM0, true); // movq rax, xmm0
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        FloatCvtKind::F64FromBits => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_sse_rr(code, Some(0x66), 0x6E, XMM0, EAX.hw, true); // movq xmm0, rax
            store_fp_vreg(code, plan, layout, true, dst, XMM0);
        }
    }
}

/// Saturating float -> `i32`: `NaN -> 0`, `>= 2^31 -> i32::MAX`, `<= -2^31 -> i32::MIN`.
fn emit_sat_f_to_i32(code: &mut Vec<u8>, is_f64: bool) {
    let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
    let ucomi_prefix = if is_f64 { Some(0x66) } else { None };
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM0, false); // cvttsd2si/cvttss2si eax, xmm0
    code.extend_from_slice(&[0x3D, 0x00, 0x00, 0x00, 0x80]); // cmp eax, 0x8000_0000
    code.extend_from_slice(&[0x75, 0x00]); // jne .done
    let jne_done = code.len();

    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM0, false);
    code.extend_from_slice(&[0x7B, 0x00]); // jnp .not_nan
    let jnp_not_nan = code.len();
    code.extend_from_slice(&[0x31, 0xC0, 0xEB, 0x00]); // xor eax, eax; jmp .done
    let jmp_nan_done = code.len();

    let not_nan = code.len();
    code[jnp_not_nan - 1] = (not_nan - jnp_not_nan) as u8;
    emit_sse_rr(code, None, 0x57, XMM1, XMM1, false); // xorps xmm1, xmm1
    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
    code.extend_from_slice(&[0x72, 0x05]); // jb .done (negative overflow keeps i32::MIN)
    code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0x7F]); // mov eax, i32::MAX

    let done = code.len();
    code[jne_done - 1] = (done - jne_done) as u8;
    code[jmp_nan_done - 1] = (done - jmp_nan_done) as u8;
}

/// Saturating float -> `u32`: `NaN -> 0`, `< 0 -> 0`, `>= 2^32 -> u32::MAX`.
fn emit_sat_f_to_u32(code: &mut Vec<u8>, is_f64: bool) {
    let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
    let ucomi_prefix = if is_f64 { Some(0x66) } else { None };
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM0, true); // cvttsd2si/cvttss2si rax, xmm0
    code.extend_from_slice(&[0xB9, 0xFF, 0xFF, 0xFF, 0xFF]); // mov ecx, 0xFFFF_FFFF
    code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    code.extend_from_slice(&[0x76, 0x00]); // jbe .done
    let jbe_done = code.len();

    emit_sse_rr(code, None, 0x57, XMM1, XMM1, false); // xorps xmm1, xmm1
    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
    code.extend_from_slice(&[0x77, 0x04]); // ja .sat_max
    code.extend_from_slice(&[0x31, 0xC0, 0xEB, 0x05]); // xor eax, eax; jmp .done
    code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // .sat_max: mov eax, 0xFFFF_FFFF

    let done = code.len();
    code[jbe_done - 1] = (done - jbe_done) as u8;
}

/// Saturating float -> `i64`: `NaN -> 0`, `>= 2^63 -> i64::MAX`, `<= -2^63 -> i64::MIN`.
fn emit_sat_f_to_i64(code: &mut Vec<u8>, is_f64: bool) {
    let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
    let ucomi_prefix = if is_f64 { Some(0x66) } else { None };
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM0, true);
    code.extend_from_slice(&[0x48, 0xB9]);
    code.extend_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x39, 0xC8]);
    code.extend_from_slice(&[0x75, 0x00]); // jne .done
    let jne_done = code.len();

    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM0, false);
    code.extend_from_slice(&[0x7B, 0x00]); // jnp .not_nan
    let jnp_not_nan = code.len();
    code.extend_from_slice(&[0x31, 0xC0, 0xEB, 0x00]); // xor eax, eax; jmp .done
    let jmp_nan_done = code.len();

    let not_nan = code.len();
    code[jnp_not_nan - 1] = (not_nan - jnp_not_nan) as u8;
    emit_sse_rr(code, None, 0x57, XMM1, XMM1, false);
    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
    code.extend_from_slice(&[0x72, 0x0A]); // jb .done (keeps i64::MIN)
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&0x7FFF_FFFF_FFFF_FFFFu64.to_le_bytes());

    let done = code.len();
    code[jne_done - 1] = (done - jne_done) as u8;
    code[jmp_nan_done - 1] = (done - jmp_nan_done) as u8;
}

/// Saturating float -> `u64`: `NaN -> 0`, `<= 0 -> 0`, `>= 2^64 -> u64::MAX`.
fn emit_sat_f_to_u64(code: &mut Vec<u8>, relocs: &mut Vec<CodeReloc>, is_f64: bool) {
    let prefix = Some(if is_f64 { 0xF2 } else { 0xF3 });
    let ucomi_prefix = if is_f64 { Some(0x66) } else { None };
    emit_sse_rr(code, None, 0x57, XMM1, XMM1, false); // xorps xmm1, xmm1
    emit_sse_rr(code, ucomi_prefix, 0x2E, XMM0, XMM1, false);
    code.extend_from_slice(&[0x77, 0x00]); // ja .positive
    let ja_pos = code.len();
    code.extend_from_slice(&[0x31, 0xC0, 0xE9, 0x00, 0x00, 0x00, 0x00]); // xor eax, eax; jmp .done
    let jmp_zero_done = code.len();

    let positive = code.len();
    code[ja_pos - 1] = (positive - ja_pos) as u8;
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM0, true); // cvttsd2si/cvttss2si rax, xmm0
    code.extend_from_slice(&[0x48, 0xB9]);
    code.extend_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x39, 0xC8]);
    code.extend_from_slice(&[0x75, 0x00]); // jne .done (< 2^63)
    let jne_small_done = code.len();

    // Value >= 2^63: subtract 2^63, convert, and add 2^63 (or saturate to u64::MAX).
    let two_pow_63_bits = if is_f64 {
        0x43E0_0000_0000_0000u64
    } else {
        0x5F00_0000u64
    };
    emit_float_const_load(code, relocs, XMM1, two_pow_63_bits, is_f64);
    emit_sse_rr(code, prefix, 0x5C, XMM0, XMM1, false); // sub xmm0, xmm1
    emit_sse_rr(code, prefix, 0x2C, EAX.hw, XMM0, true); // cvttsd2si/cvttss2si rax, xmm0
    code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    code.extend_from_slice(&[0x75, 0x06]); // jne +6
    code.extend_from_slice(&[0x48, 0x83, 0xC8, 0xFF, 0xEB, 0x03]); // or rax, -1; jmp +3
    code.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx

    let done = code.len();
    let zero_rel = (done - jmp_zero_done) as i32;
    code[jmp_zero_done - 4..jmp_zero_done].copy_from_slice(&zero_rel.to_le_bytes());
    code[jne_small_done - 1] = (done - jne_small_done) as u8;
}
