//! # DP5b `isa::aarch64` -- Native AArch64 (ARMv8-A A64) Machine-Code Encoder
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, and top-level `crate::isa`
//! contracts. Isolated from `syntax`, `sema`, `x86_64`, `link`, `emit`, and `service`.

mod sys;
mod verifier;
pub use verifier::{Arm64ExecReport, Arm64VerifierVm};

use crate::core::{BinaryOp, IsaKind};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{LinearScanRegAlloc, RegAllocPlan, RegLocation};
use crate::mir::{MirFunction, MirInst, MirPtrOp, MirVecOp, SysIntrinsic, MAX_CALL_ARGS};
use std::collections::HashMap;

/// Leaf-function register pool (10 registers): `w12..w15` (caller-saved) + `w19..w24` (callee-saved).
const LEAF_POOL: [(u8, bool); 10] = [
    (12, false),
    (13, false),
    (14, false),
    (15, false),
    (19, true),
    (20, true),
    (21, true),
    (22, true),
    (23, true),
    (24, true),
];

/// Non-leaf register pool (6 registers): `w19..w24` (callee-saved across AAPCS64 calls).
const NON_LEAF_POOL: [(u8, bool); 6] = [
    (19, true),
    (20, true),
    (21, true),
    (22, true),
    (23, true),
    (24, true),
];

/// Dedicated caller-saved scratch registers disjoint from `LEAF_POOL`, `NON_LEAF_POOL`, `w0..w7`, and `x18`.
const SCRATCH0: u8 = 9;
const SCRATCH1: u8 = 10;
const SCRATCH2: u8 = 11;

// ============================================================================
// Public A64 Instruction Encoders (shared with `link` runtime synthesis)
// ============================================================================

/// Encodes `SUB SP, SP, #imm12` (`0 <= imm12 < 4096`).
#[inline(always)]
pub const fn enc_sub_sp_imm12(imm12: u16) -> u32 {
    0xD100_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

/// Encodes `ADD SP, SP, #imm12` (`0 <= imm12 < 4096`).
#[inline(always)]
pub const fn enc_add_sp_imm12(imm12: u16) -> u32 {
    0x9100_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

/// Encodes `MOVZ Wd, #imm16, LSL #shift` (`shift` is `0` or `16`, also accepting halfword index `1`).
#[inline(always)]
pub const fn enc_movz_w(rd: u8, imm16: u16, shift: u8) -> u32 {
    let hw = if shift == 16 || shift == 1 { 1u32 } else { 0u32 };
    0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

/// Encodes `MOVK Wd, #imm16, LSL #shift` (`shift` is `0` or `16`, also accepting halfword index `1`).
#[inline(always)]
pub const fn enc_movk_w(rd: u8, imm16: u16, shift: u8) -> u32 {
    let hw = if shift == 16 || shift == 1 { 1u32 } else { 0u32 };
    0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

/// Encodes `BL #byte_offset` (PC-relative signed byte offset, 4-byte aligned, range +/-128 MiB).
#[inline(always)]
pub const fn enc_bl(byte_offset: i32) -> u32 {
    let imm26 = ((byte_offset >> 2) as u32) & 0x03FF_FFFF;
    0x9400_0000 | imm26
}

/// Encodes `ADR Xd, #byte_offset` (PC-relative signed byte offset, range +/-1 MiB).
#[inline(always)]
pub const fn enc_adr_x(rd: u8, byte_offset: i32) -> u32 {
    let imm = byte_offset as u32;
    let immlo = (imm & 0x3) << 29;
    let immhi = ((imm >> 2) & 0x0007_FFFF) << 5;
    0x1000_0000 | immlo | immhi | ((rd as u32) & 0x1F)
}

/// Encodes `RET` (`RET X30`).
#[inline(always)]
pub const fn enc_ret() -> u32 {
    0xD65F_03C0
}

// ============================================================================
// Private A64 Instruction Encoders
// ============================================================================

#[inline(always)]
const fn enc_movn_w(rd: u8, imm16: u16, hw: u32) -> u32 {
    0x1280_0000 | ((hw & 1) << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_mov_w(rd: u8, rm: u8) -> u32 {
    0x2A00_03E0 | (((rm as u32) & 0x1F) << 16) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ubfm_w(rd: u8, rn: u8, immr: u8, imms: u8) -> u32 {
    0x5300_0000
        | (((immr as u32) & 0x1F) << 16)
        | (((imms as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_add_w_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x0B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_sub_w_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_mul_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1B00_7C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_sdiv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_0C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_msub_w(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x1B00_8000
        | (((rm as u32) & 0x1F) << 16)
        | (((ra as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_and_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x0A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_orr_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x2A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_eor_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_lslv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_2000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_asrv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_2800
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_cmp_w_reg(rn: u8, rm: u8) -> u32 {
    0x6B00_001F | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
const fn enc_cmp_w_imm12(rn: u8, imm12: u16) -> u32 {
    0x7100_001F | (((imm12 as u32) & 0x0FFF) << 10) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
const fn enc_cset_w(rd: u8, cond: u8) -> u32 {
    let inv = ((cond ^ 1) & 0xF) as u32;
    0x1A9F_07E0 | (inv << 12) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_csel_w(rd: u8, rn: u8, rm: u8, cond: u8) -> u32 {
    0x1A80_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((cond as u32) & 0xF) << 12)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_str_x_sp(rt: u8, slot8: u16) -> u32 {
    0xF900_03E0 | (((slot8 as u32) & 0x0FFF) << 10) | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ldr_x_sp(rt: u8, slot8: u16) -> u32 {
    0xF940_03E0 | (((slot8 as u32) & 0x0FFF) << 10) | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_str_x_uoff(rt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xF900_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ldr_x_uoff(rt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xF940_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_str_w_uoff(rt: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xB900_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ldr_w_uoff(rt: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xB940_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ldrb_w_uoff(rt: u8, rn_sp: u8, byte_off: u16) -> u32 {
    0x3940_0000
        | (((byte_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_add_x_from_sp_imm12(rd: u8, imm12: u16) -> u32 {
    0x9100_03E0 | (((imm12 as u32) & 0x0FFF) << 10) | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_add_x_lsl(rd: u8, rn: u8, rm: u8, shift: u8) -> u32 {
    0x8B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((shift as u32) & 0x3F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_sub_sp_imm12_lsl12(imm12: u16) -> u32 {
    0xD140_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

#[inline(always)]
const fn enc_add_sp_imm12_lsl12(imm12: u16) -> u32 {
    0x9140_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

#[inline(always)]
const fn enc_b(byte_offset: i32) -> u32 {
    let imm26 = ((byte_offset >> 2) as u32) & 0x03FF_FFFF;
    0x1400_0000 | imm26
}

#[inline(always)]
const fn enc_b_cond(cond: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0x5400_0000 | (imm19 << 5) | ((cond as u32) & 0xF)
}

#[inline(always)]
const fn enc_cbz_w(rt: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0x3400_0000 | (imm19 << 5) | ((rt as u32) & 0x1F)
}

#[inline(always)]
fn push_inst(code: &mut Vec<u8>, inst: u32) {
    code.extend_from_slice(&inst.to_le_bytes());
}

fn emit_load_imm_w(code: &mut Vec<u8>, rd: u8, imm: i32) {
    let u = imm as u32;
    if u <= 0xFFFF {
        push_inst(code, enc_movz_w(rd, u as u16, 0));
    } else if (-65536..0).contains(&imm) {
        push_inst(code, enc_movn_w(rd, (!u) as u16, 0));
    } else if (u & 0xFFFF) == 0 {
        push_inst(code, enc_movz_w(rd, (u >> 16) as u16, 16));
    } else {
        push_inst(code, enc_movz_w(rd, (u & 0xFFFF) as u16, 0));
        push_inst(code, enc_movk_w(rd, (u >> 16) as u16, 16));
    }
}

fn emit_sp_sub(code: &mut Vec<u8>, bytes: usize) {
    let hi = (bytes >> 12) & 0x0FFF;
    let lo = bytes & 0x0FFF;
    if hi > 0 {
        push_inst(code, enc_sub_sp_imm12_lsl12(hi as u16));
    }
    if lo > 0 {
        push_inst(code, enc_sub_sp_imm12(lo as u16));
    }
}

fn emit_sp_add(code: &mut Vec<u8>, bytes: usize) {
    let hi = (bytes >> 12) & 0x0FFF;
    let lo = bytes & 0x0FFF;
    if lo > 0 {
        push_inst(code, enc_add_sp_imm12(lo as u16));
    }
    if hi > 0 {
        push_inst(code, enc_add_sp_imm12_lsl12(hi as u16));
    }
}

// ============================================================================
// Function-Level AArch64 Code Generator
// ============================================================================

#[derive(Clone, Copy)]
enum BranchKind {
    Uncond,
    Cbz { rt: u8 },
    BCond { cond: u8 },
}

struct BranchPatch {
    inst_offset: usize,
    target_label: u16,
    kind: BranchKind,
}

fn visit_inst_vregs(inst: MirInst, mut on_read: impl FnMut(u16), mut on_def: impl FnMut(u16)) {
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. } => on_def(dst),
        MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
            on_read(src);
            on_def(dst);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            on_read(slice);
            on_read(index);
            on_def(dst);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } => {
            on_read(lhs);
            on_read(rhs);
            on_def(dst);
        }
        MirInst::StackLoad {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_def(dst);
        }
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_read(src);
        }
        MirInst::Call {
            dst,
            args,
            arg_count,
            ptr_arg_mask,
            ..
        } => {
            for (idx, &a) in args
                .iter()
                .take((arg_count as usize).min(MAX_CALL_ARGS))
                .enumerate()
            {
                if (ptr_arg_mask & (1u16 << idx)) == 0 {
                    on_read(a);
                }
            }
            on_def(dst);
        }
        MirInst::PtrOp(pop) => match pop {
            MirPtrOp::AddrOfSlot {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::OffsetPtr {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::AddrOfVecElem { index_reg, .. } => on_read(index_reg),
            _ => {}
        },
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => on_read(index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => on_read(size_reg),
                SysIntrinsic::CliArgAt { idx_reg, .. } => on_read(idx_reg),
                SysIntrinsic::FsWrite { .. }
                | SysIntrinsic::FsSize { .. }
                | SysIntrinsic::FsReadAll { .. }
                | SysIntrinsic::CliArgCount { .. }
                | SysIntrinsic::AssertFail { .. } => {}
            }
            on_def(dst);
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
                on_read(val_reg)
            }
            MirVecOp::Get { dst, index_reg, .. } | MirVecOp::GetByte { dst, index_reg, .. } => {
                on_read(index_reg);
                on_def(dst);
            }
            MirVecOp::Set {
                index_reg, val_reg, ..
            } => {
                on_read(index_reg);
                on_read(val_reg);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                on_read(index_reg);
            }
        },
        MirInst::PrintInt { src, .. } | MirInst::Ret { src } => on_read(src),
        MirInst::JumpIfZero { cond_reg, .. } => on_read(cond_reg),
        MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => {}
    }
}

fn max_vreg_in(mir: &[MirInst]) -> usize {
    let mut max_r = 0usize;
    let mut max_w = 0usize;
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| max_r = max_r.max(r as usize),
            |d| max_w = max_w.max(d as usize),
        );
    }
    max_r.max(max_w)
}

fn build_o0_plan(mir: &[MirInst]) -> RegAllocPlan {
    let has_calls = mir.iter().any(|i| {
        matches!(
            i,
            MirInst::Call { .. }
                | MirInst::SysCall { .. }
                | MirInst::VecOp(
                    MirVecOp::Push { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PushByte { .. }
                        | MirVecOp::PrintDynStr { .. }
                        | MirVecOp::AllocZero { .. }
                        | MirVecOp::Free { .. }
                )
                | MirInst::PrintInt { .. }
                | MirInst::PrintStr { .. }
        )
    });

    let max_vreg = max_vreg_in(mir);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }

    let mut locations = HashMap::new();
    let mut count = 0usize;
    for vreg in 0..=max_vreg {
        if seen_use[vreg] || seen_def[vreg] {
            locations.insert(vreg as u16, RegLocation::Spill(count as u16));
            count += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots: count,
        phys_assigned_count: 0,
        spilled_count: count,
    }
}

fn collect_undef_read_vregs(mir: &[MirInst]) -> Vec<u16> {
    let max_vreg = max_vreg_in(mir);
    let mut defined = vec![false; max_vreg + 1];
    let mut read = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| read[r as usize] = true,
            |d| defined[d as usize] = true,
        );
    }
    (0..=max_vreg)
        .filter(|&r| read[r] && !defined[r])
        .map(|r| r as u16)
        .collect()
}

/// Encodes a single `MirFunction` into self-contained AArch64 `ObjectCode`.
pub fn emit_object(mf: &MirFunction, regalloc_o2: bool) -> ObjectCode {
    let plan = if regalloc_o2 {
        LinearScanRegAlloc::allocate(&mf.insts, IsaKind::AArch64)
    } else {
        build_o0_plan(&mf.insts)
    };

    let pool: &[(u8, bool)] = if plan.has_calls {
        &NON_LEAF_POOL
    } else {
        &LEAF_POOL
    };

    let mut saved_callee_regs: Vec<u8> = Vec::new();
    for &idx in &plan.used_pool_indices {
        if let Some(&(preg, is_cs)) = pool.get(idx as usize) {
            if is_cs && !saved_callee_regs.contains(&preg) {
                saved_callee_regs.push(preg);
            }
        }
    }

    let min_agg_slots = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::StackLoad { base_slot, .. } | MirInst::StackStore { base_slot, .. } => {
                Some(base_slot as usize + 1)
            }
            MirInst::VecOp(MirVecOp::PopOption {
                base_slot,
                dst_opt_slot,
            }) => Some((base_slot as usize + 4).max(dst_opt_slot as usize + 2)),
            MirInst::VecOp(
                MirVecOp::PushSlots {
                    base_slot,
                    src_slot: other,
                    stride_slots,
                }
                | MirVecOp::GetSlots {
                    dst_slot: other,
                    base_slot,
                    stride_slots,
                    ..
                }
                | MirVecOp::SetSlots {
                    base_slot,
                    src_slot: other,
                    stride_slots,
                    ..
                },
            ) => Some((base_slot as usize + 4).max(other as usize + stride_slots.max(1) as usize)),
            MirInst::VecOp(
                MirVecOp::Init { base_slot }
                | MirVecOp::InitStaticStr { base_slot, .. }
                | MirVecOp::Push { base_slot, .. }
                | MirVecOp::Get { base_slot, .. }
                | MirVecOp::Set { base_slot, .. }
                | MirVecOp::PushByte { base_slot, .. }
                | MirVecOp::GetByte { base_slot, .. }
                | MirVecOp::PrintDynStr { base_slot }
                | MirVecOp::AllocZero { base_slot, .. }
                | MirVecOp::Free { base_slot, .. },
            ) => Some(base_slot as usize + 4),
            MirInst::SysCall {
                op:
                    SysIntrinsic::FsReadAll {
                        path_slot,
                        dst_vec_slot,
                        ..
                    },
                ..
            } => Some((path_slot as usize + 4).max(dst_vec_slot as usize + 4)),
            MirInst::SysCall {
                op: SysIntrinsic::CliArgAt { dst_str_slot, .. },
                ..
            } => Some(dst_str_slot as usize + 4),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot, .. }) => {
                Some(ptr_slot as usize + 2)
            }
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot,
                ptr_slot,
                slot_count,
            }) => Some((ptr_slot as usize + 2).max(dst_slot as usize + slot_count as usize)),
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot,
                slot_count,
            }) => Some((ptr_slot as usize + 2).max(src_slot as usize + slot_count as usize)),
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot,
                base_slot,
                ..
            }) => Some((ptr_slot as usize + 2).max(base_slot as usize + 1)),
            MirInst::PtrOp(MirPtrOp::OffsetPtr {
                dst_ptr_slot,
                src_ptr_slot,
                ..
            }) => Some((dst_ptr_slot as usize + 2).max(src_ptr_slot as usize + 2)),
            MirInst::PtrOp(MirPtrOp::AddrOfVecElem {
                ptr_slot,
                vec_slot,
                ..
            }) => Some((ptr_slot as usize + 2).max(vec_slot as usize + 4)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let agg_slots = mf.agg_slots.max(min_agg_slots);

    let has_stack_params = mf.insts.iter().any(|inst| match *inst {
        MirInst::LoadParam { param_idx, .. }
        | MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx, .. }) => param_idx >= 8,
        _ => false,
    });
    let max_call_args = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::Call { arg_count, .. } => Some((arg_count as usize).min(MAX_CALL_ARGS)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let extra_out_slots = max_call_args.saturating_sub(8);
    let _ = has_stack_params;

    let save_lr = plan.has_calls;
    let saved_reg_count = usize::from(save_lr) + saved_callee_regs.len();
    let out_word_base = extra_out_slots * 2;
    let spill_word_base = out_word_base + saved_reg_count * 2;
    let agg_word_base = spill_word_base + plan.spill_slots;
    let raw_frame_bytes =
        (out_word_base + saved_reg_count * 2 + plan.spill_slots + agg_slots) * 4;
    let frame_bytes = (raw_frame_bytes + 15) & !15;

    let mut code = Vec::with_capacity(mf.insts.len() * 8 + 32);
    let mut relocs = Vec::new();
    let mut label_offsets: HashMap<u16, usize> = HashMap::new();
    let mut patches: Vec<BranchPatch> = Vec::new();

    if frame_bytes > 0 {
        emit_sp_sub(&mut code, frame_bytes);
        let mut slot8 = extra_out_slots as u16;
        if save_lr {
            push_inst(&mut code, enc_str_x_sp(30, slot8));
            slot8 += 1;
        }
        for &creg in &saved_callee_regs {
            push_inst(&mut code, enc_str_x_sp(creg, slot8));
            slot8 += 1;
        }
    }

    let phys_of = |pool_idx: u8| -> u8 {
        pool.get(pool_idx as usize)
            .map(|&(r, _)| r)
            .unwrap_or(19)
    };

    let emit_ldr_sp_word = |code: &mut Vec<u8>, rt: u8, word_idx: usize| {
        if word_idx < 4096 {
            push_inst(code, enc_ldr_w_uoff(rt, 31, word_idx as u16));
        } else {
            emit_load_imm_w(code, SCRATCH0, (word_idx * 4) as i32);
            push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
            push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
            push_inst(code, enc_ldr_w_uoff(rt, SCRATCH1, 0));
        }
    };

    let emit_str_sp_word = |code: &mut Vec<u8>, rt: u8, word_idx: usize| {
        if word_idx < 4096 {
            push_inst(code, enc_str_w_uoff(rt, 31, word_idx as u16));
        } else {
            emit_load_imm_w(code, SCRATCH0, (word_idx * 4) as i32);
            push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
            push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
            push_inst(code, enc_str_w_uoff(rt, SCRATCH1, 0));
        }
    };

    let read_vreg = |code: &mut Vec<u8>, vreg: u16, scratch: u8| -> u8 {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => phys_of(idx),
            RegLocation::Spill(s) => {
                emit_ldr_sp_word(code, scratch, spill_word_base + (s as usize));
                scratch
            }
        }
    };

    let read_vreg_into = |code: &mut Vec<u8>, vreg: u16, dst_phys: u8| {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => {
                let pr = phys_of(idx);
                if pr != dst_phys {
                    push_inst(code, enc_mov_w(dst_phys, pr));
                }
            }
            RegLocation::Spill(s) => {
                emit_ldr_sp_word(code, dst_phys, spill_word_base + (s as usize));
            }
        }
    };

    let write_vreg_from = |code: &mut Vec<u8>, dst_vreg: u16, src_phys: u8| {
        match plan.loc_of(dst_vreg) {
            RegLocation::Phys(idx) => {
                let pr = phys_of(idx);
                if pr != src_phys {
                    push_inst(code, enc_mov_w(pr, src_phys));
                }
            }
            RegLocation::Spill(s) => {
                emit_str_sp_word(code, src_phys, spill_word_base + (s as usize));
            }
        }
    };

    for vreg in collect_undef_read_vregs(&mf.insts) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => push_inst(&mut code, enc_movz_w(phys_of(idx), 0, 0)),
            RegLocation::Spill(s) => {
                if frame_bytes > 0 {
                    emit_str_sp_word(&mut code, 31, spill_word_base + (s as usize));
                }
            }
        }
    }

    let emit_agg_addr_x = |code: &mut Vec<u8>, rd: u8, slot: u16| {
        let mut rem = (agg_word_base + (slot as usize)) * 4;
        if rem < 4096 {
            push_inst(code, enc_add_x_from_sp_imm12(rd, rem as u16));
        } else {
            push_inst(code, enc_add_x_from_sp_imm12(rd, 0));
            while rem > 0 {
                let step = rem.min(4092);
                push_inst(
                    code,
                    0x9100_0000
                        | (((step as u32) & 0x0FFF) << 10)
                        | ((rd as u32) << 5)
                        | (rd as u32),
                );
                rem -= step;
            }
        }
    };

    let emit_epilogue_and_ret = |code: &mut Vec<u8>| {
        if frame_bytes > 0 {
            let mut slot8 = (extra_out_slots + usize::from(save_lr)) as u16;
            for &creg in &saved_callee_regs {
                push_inst(code, enc_ldr_x_sp(creg, slot8));
                slot8 += 1;
            }
            if save_lr {
                push_inst(code, enc_ldr_x_sp(30, extra_out_slots as u16));
            }
            emit_sp_add(code, frame_bytes);
        }
        push_inst(code, enc_ret());
    };

    let mut use_counts = vec![0u16; max_vreg_in(&mf.insts) + 1];
    for &inst in &mf.insts {
        visit_inst_vregs(
            inst,
            |r| use_counts[r as usize] = use_counts[r as usize].saturating_add(1),
            |_| {},
        );
    }

    let mut pc = 0usize;
    while pc < mf.insts.len() {
        let inst = mf.insts[pc];

        // Peephole Branch Fusion: fuse single-use `BinOp(cmp) + JumpIfZero` into direct `cmp + b.cond`.
        if regalloc_o2 {
            if let MirInst::BinOp {
                op:
                    op @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe),
                dst,
                lhs,
                rhs,
            } = inst
            {
                if let Some(&MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                }) = mf.insts.get(pc + 1)
                {
                    if cond_reg == dst && use_counts[dst as usize] == 1 {
                        let rl = read_vreg(&mut code, lhs, SCRATCH0);
                        let rr = read_vreg(&mut code, rhs, SCRATCH1);
                        let inv_cond = match op {
                            BinaryOp::Eq => 0x1, // NE
                            BinaryOp::Ne => 0x0, // EQ
                            BinaryOp::Lt => 0xA, // GE
                            BinaryOp::Le => 0xC, // GT
                            BinaryOp::Gt => 0xD, // LE
                            BinaryOp::Ge => 0xB, // LT
                            _ => sys::unsigned_inv_cond(op).unwrap(),
                        };
                        push_inst(&mut code, enc_cmp_w_reg(rl, rr));
                        let inst_offset = code.len();
                        push_inst(&mut code, enc_b_cond(inv_cond, 0));
                        patches.push(BranchPatch {
                            inst_offset,
                            target_label,
                            kind: BranchKind::BCond { cond: inv_cond },
                        });
                        pc += 2;
                        continue;
                    }
                }
            }
        }

        match inst {
            MirInst::LoadImm { dst, imm } => match plan.loc_of(dst) {
                RegLocation::Phys(idx) => emit_load_imm_w(&mut code, phys_of(idx), imm),
                RegLocation::Spill(s) => {
                    emit_load_imm_w(&mut code, SCRATCH0, imm);
                    emit_str_sp_word(&mut code, SCRATCH0, spill_word_base + (s as usize));
                }
            },

            MirInst::LoadParam { dst, param_idx } => {
                if param_idx < 8 {
                    write_vreg_from(&mut code, dst, param_idx);
                } else if (param_idx as usize) < MAX_CALL_ARGS {
                    let word_idx = (frame_bytes / 4) + ((param_idx as usize) - 8) * 2;
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            emit_ldr_sp_word(&mut code, phys_of(idx), word_idx);
                        }
                        RegLocation::Spill(s) => {
                            // Use SCRATCH2 to avoid clobbering by emit_str_sp_word when word_idx >= 4096.
                            emit_ldr_sp_word(&mut code, SCRATCH2, word_idx);
                            emit_str_sp_word(&mut code, SCRATCH2, spill_word_base + (s as usize));
                        }
                    }
                } else {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            push_inst(&mut code, enc_movz_w(phys_of(idx), 0, 0));
                        }
                        RegLocation::Spill(s) => {
                            emit_str_sp_word(&mut code, 31, spill_word_base + (s as usize));
                        }
                    }
                }
            }

            MirInst::LoadByteSlice { dst, str_idx } => {
                let movz_off = code.len();
                push_inst(&mut code, enc_movz_w(SCRATCH0, 0, 0)); // 0x5280_0009
                push_inst(&mut code, enc_movk_w(SCRATCH0, 0, 16)); // 0x72A0_0009
                relocs.push(CodeReloc {
                    call_offset: movz_off,
                    target: RelocTarget::ByteSliceHandle { str_idx },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                write_vreg_from(&mut code, dst, SCRATCH0);
            }

            MirInst::SliceLen { dst, src } => {
                read_vreg_into(&mut code, src, SCRATCH0);
                push_inst(&mut code, enc_ubfm_w(SCRATCH0, SCRATCH0, 0, 15)); // uxth w9, w9 (0x5300_3D29)
                write_vreg_from(&mut code, dst, SCRATCH0);
            }

            MirInst::SliceLoadByte { dst, slice, index } => {
                read_vreg_into(&mut code, slice, SCRATCH0); // w9 = slice
                read_vreg_into(&mut code, index, SCRATCH1); // w10 = index
                push_inst(&mut code, enc_ubfm_w(SCRATCH2, SCRATCH0, 0, 15)); // uxth w11, w9
                push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2)); // cmp w10, w11
                push_inst(&mut code, enc_b_cond(0x2, 28)); // b.hs .out_of_bounds (+28)
                push_inst(&mut code, enc_ubfm_w(SCRATCH0, SCRATCH0, 16, 31)); // lsr w9, w9, #16
                push_inst(&mut code, enc_add_w_reg(SCRATCH0, SCRATCH0, SCRATCH1)); // add w9, w9, w10
                let adr_off = code.len();
                push_inst(&mut code, enc_adr_x(SCRATCH1, 0)); // adr x10, #0
                relocs.push(CodeReloc {
                    call_offset: adr_off,
                    target: RelocTarget::ImageBaseAddr,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                push_inst(&mut code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0)); // add x10, x10, x9
                push_inst(&mut code, enc_ldrb_w_uoff(SCRATCH0, SCRATCH1, 0)); // ldrb w9, [x10, #0]
                push_inst(&mut code, enc_b(8)); // b .done (+8)
                push_inst(&mut code, enc_movz_w(SCRATCH0, 0, 0)); // .out_of_bounds: movz w9, #0
                write_vreg_from(&mut code, dst, SCRATCH0);
            }

            MirInst::MoveReg { dst, src } => {
                if dst != src {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => read_vreg_into(&mut code, src, phys_of(idx)),
                        RegLocation::Spill(s) => {
                            let rs = read_vreg(&mut code, src, SCRATCH0);
                            emit_str_sp_word(&mut code, rs, spill_word_base + (s as usize));
                        }
                    }
                }
            }

            MirInst::BinOp { op, dst, lhs, rhs } => {
                let rl = read_vreg(&mut code, lhs, SCRATCH0);
                let rr = read_vreg(&mut code, rhs, SCRATCH1);
                let (rd, spill_slot) = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => (phys_of(idx), None),
                    RegLocation::Spill(s) => (SCRATCH0, Some(s)),
                };

                match op {
                    BinaryOp::Add => push_inst(&mut code, enc_add_w_reg(rd, rl, rr)),
                    BinaryOp::Sub => push_inst(&mut code, enc_sub_w_reg(rd, rl, rr)),
                    BinaryOp::Mul => push_inst(&mut code, enc_mul_w(rd, rl, rr)),
                    BinaryOp::Div => push_inst(&mut code, enc_sdiv_w(rd, rl, rr)),
                    BinaryOp::Rem => {
                        push_inst(&mut code, enc_sdiv_w(SCRATCH2, rl, rr));
                        push_inst(&mut code, enc_msub_w(SCRATCH2, SCRATCH2, rr, rl));
                        push_inst(&mut code, enc_cmp_w_imm12(rr, 0));
                        push_inst(&mut code, enc_csel_w(rd, 31, SCRATCH2, 0x0));
                    }
                    BinaryOp::BitAnd => push_inst(&mut code, enc_and_w(rd, rl, rr)),
                    BinaryOp::BitOr => push_inst(&mut code, enc_orr_w(rd, rl, rr)),
                    BinaryOp::BitXor => push_inst(&mut code, enc_eor_w(rd, rl, rr)),
                    BinaryOp::Shl => push_inst(&mut code, enc_lslv_w(rd, rl, rr)),
                    BinaryOp::Shr => push_inst(&mut code, enc_asrv_w(rd, rl, rr)),
                    BinaryOp::UDiv
                    | BinaryOp::URem
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe
                    | BinaryOp::UShr => {
                        sys::emit_unsigned_binop(&mut code, op, rd, rl, rr);
                    }
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge => {
                        let cond = match op {
                            BinaryOp::Eq => 0x0,
                            BinaryOp::Ne => 0x1,
                            BinaryOp::Lt => 0xB,
                            BinaryOp::Le => 0xD,
                            BinaryOp::Gt => 0xC,
                            BinaryOp::Ge => 0xA,
                            _ => unreachable!(),
                        };
                        push_inst(&mut code, enc_cmp_w_reg(rl, rr));
                        push_inst(&mut code, enc_cset_w(rd, cond));
                    }
                }

                if let Some(s) = spill_slot {
                    emit_str_sp_word(&mut code, rd, spill_word_base + (s as usize));
                }
            }

            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let (rd, spill_slot) = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => (phys_of(idx), None),
                    RegLocation::Spill(s) => (SCRATCH0, Some(s)),
                };

                let base_word = agg_word_base + (base_slot as usize);
                if !has_index {
                    emit_ldr_sp_word(&mut code, rd, base_word);
                } else {
                    read_vreg_into(&mut code, index_reg, SCRATCH1);
                    push_inst(&mut code, enc_cmp_w_imm12(SCRATCH1, 0));
                    push_inst(&mut code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));

                    let byte_base = base_word * 4;
                    if byte_base < 4096 {
                        push_inst(&mut code, enc_add_x_from_sp_imm12(SCRATCH0, byte_base as u16));
                    } else {
                        emit_load_imm_w(&mut code, SCRATCH2, byte_base as i32);
                        push_inst(&mut code, enc_add_x_from_sp_imm12(SCRATCH0, 0));
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH2, 0));
                    }
                    push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                    push_inst(&mut code, enc_ldr_w_uoff(rd, SCRATCH0, 0));
                }

                if let Some(s) = spill_slot {
                    emit_str_sp_word(&mut code, rd, spill_word_base + (s as usize));
                }
            }

            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let rs = read_vreg(&mut code, src, SCRATCH2);
                let base_word = agg_word_base + (base_slot as usize);
                if !has_index {
                    emit_str_sp_word(&mut code, rs, base_word);
                } else {
                    read_vreg_into(&mut code, index_reg, SCRATCH1);
                    push_inst(&mut code, enc_cmp_w_imm12(SCRATCH1, 0));
                    push_inst(&mut code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));

                    let byte_base = base_word * 4;
                    if byte_base < 4096 {
                        push_inst(&mut code, enc_add_x_from_sp_imm12(SCRATCH0, byte_base as u16));
                    } else {
                        push_inst(&mut code, enc_add_x_from_sp_imm12(SCRATCH0, 0));
                        let mut rem = byte_base;
                        while rem > 0 {
                            let step = rem.min(4092);
                            push_inst(
                                &mut code,
                                0x9100_0000
                                    | (((step as u32) & 0x0FFF) << 10)
                                    | ((SCRATCH0 as u32) << 5)
                                    | (SCRATCH0 as u32),
                            );
                            rem -= step;
                        }
                    }
                    push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                    push_inst(&mut code, enc_str_w_uoff(rs, SCRATCH0, 0));
                }
            }

            MirInst::Call {
                dst,
                callee_idx,
                args,
                arg_count,
                ptr_arg_mask,
                deref_arg_mask,
            } => {
                let cnt = (arg_count as usize).min(MAX_CALL_ARGS);
                for i in 8..cnt {
                    let slot8 = (i - 8) as u16;
                    if (ptr_arg_mask & (1u16 << i)) != 0 {
                        emit_agg_addr_x(&mut code, SCRATCH0, args[i]);
                        if (deref_arg_mask & (1u16 << i)) != 0 {
                            push_inst(&mut code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
                        }
                        push_inst(&mut code, enc_str_x_sp(SCRATCH0, slot8));
                    } else {
                        let r = read_vreg(&mut code, args[i], SCRATCH0);
                        push_inst(&mut code, enc_str_w_uoff(r, 31, slot8 * 2));
                    }
                }
                for i in 0..cnt.min(8) {
                    if (ptr_arg_mask & (1u16 << i)) != 0 {
                        emit_agg_addr_x(&mut code, i as u8, args[i]);
                        if (deref_arg_mask & (1u16 << i)) != 0 {
                            push_inst(&mut code, enc_ldr_x_uoff(i as u8, i as u8, 0));
                        }
                    } else {
                        read_vreg_into(&mut code, args[i], i as u8);
                    }
                }
                let call_offset = code.len();
                push_inst(&mut code, enc_bl(0));
                let callee_name = mf
                    .callees
                    .get(callee_idx as usize)
                    .cloned()
                    .unwrap_or_default();
                relocs.push(CodeReloc {
                    call_offset,
                    target: RelocTarget::UserFn(callee_name),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                write_vreg_from(&mut code, dst, 0);
            }

            MirInst::SysCall { dst, op } => {
                match op {
                    SysIntrinsic::FsWrite {
                        path_str,
                        content_str,
                    } => {
                        let addr_load_offset = code.len();
                        push_inst(&mut code, enc_adr_x(0, 0));
                        let aux_addr_load_offset = code.len();
                        push_inst(&mut code, enc_adr_x(1, 0));
                        let content_len = mf
                            .strings
                            .get(content_str as usize)
                            .map(|s| s.len())
                            .unwrap_or(0) as i32;
                        emit_load_imm_w(&mut code, 2, content_len);
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsWrite {
                                path_str,
                                content_str,
                            },
                            addr_load_offset: Some(addr_load_offset),
                            aux_addr_load_offset: Some(aux_addr_load_offset),
                        });
                    }
                    SysIntrinsic::FsSize { path_str } => {
                        let addr_load_offset = code.len();
                        push_inst(&mut code, enc_adr_x(0, 0));
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsSize { path_str },
                            addr_load_offset: Some(addr_load_offset),
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::FsReadByte {
                        path_str,
                        index_reg,
                    } => {
                        read_vreg_into(&mut code, index_reg, 1);
                        let addr_load_offset = code.len();
                        push_inst(&mut code, enc_adr_x(0, 0));
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsReadByte { path_str },
                            addr_load_offset: Some(addr_load_offset),
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::OsAllocPage { size_reg } => {
                        read_vreg_into(&mut code, size_reg, 0);
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeOsAllocPage,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::FsReadAll { .. }
                    | SysIntrinsic::CliArgCount { .. }
                    | SysIntrinsic::CliArgAt { .. }
                    | SysIntrinsic::AssertFail { .. } => {
                        if let SysIntrinsic::CliArgAt { idx_reg, .. } = op {
                            read_vreg_into(&mut code, idx_reg, 0);
                        }
                        sys::emit_m2b_sys_intrinsic(&mut code, &mut relocs, agg_word_base, op);
                    }
                }
                write_vreg_from(&mut code, dst, 0);
            }

            MirInst::VecOp(vop) => {
                let orr_x_lsl32 = |rd: u8, lo: u8, hi: u8| -> u32 {
                    0xAA00_8000
                        | (((hi as u32) & 0x1F) << 16)
                        | (((lo as u32) & 0x1F) << 5)
                        | ((rd as u32) & 0x1F)
                };

                match vop {
                    MirVecOp::Init { base_slot } => {
                        let w = agg_word_base + (base_slot as usize);
                        emit_str_sp_word(&mut code, 31, w);
                        emit_str_sp_word(&mut code, 31, w + 1);
                        emit_str_sp_word(&mut code, 31, w + 2);
                        emit_str_sp_word(&mut code, 31, w + 3);
                    }
                    MirVecOp::InitStaticStr { base_slot, str_idx } => {
                        let adr_off = code.len();
                        push_inst(&mut code, enc_adr_x(SCRATCH0, 0));
                        relocs.push(CodeReloc {
                            call_offset: adr_off,
                            target: RelocTarget::RodataAddr { str_idx },
                            addr_load_offset: Some(adr_off),
                            aux_addr_load_offset: None,
                        });
                        emit_agg_addr_x(&mut code, SCRATCH1, base_slot);
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH0, SCRATCH1, 0));
                        // lsr x11, x9, #32 (`UBFM X11, X9, #32, #63`)
                        push_inst(
                            &mut code,
                            0xD360_FC00 | ((SCRATCH0 as u32) << 5) | (SCRATCH2 as u32),
                        );
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH2, SCRATCH1, 1));
                        let str_len = mf
                            .strings
                            .get(str_idx as usize)
                            .map(|s| s.len())
                            .unwrap_or(0) as i32;
                        emit_load_imm_w(&mut code, SCRATCH0, str_len);
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH0, SCRATCH1, 2));
                        push_inst(&mut code, enc_str_w_uoff(31, SCRATCH1, 3));
                    }
                    MirVecOp::Get {
                        dst,
                        base_slot,
                        index_reg,
                    } => {
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, index_reg, SCRATCH1);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_b_cond(0x2, 28)); // b.hs .oob (+28)
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, enc_b(8)); // b .done (+8)
                        push_inst(&mut code, enc_movz_w(SCRATCH0, 0, 0));
                        write_vreg_from(&mut code, dst, SCRATCH0);
                    }
                    MirVecOp::Set {
                        base_slot,
                        index_reg,
                        val_reg,
                    } => {
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, index_reg, SCRATCH1);
                        read_vreg_into(&mut code, val_reg, 0);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_b_cond(0x2, 24)); // b.hs .done (+24)
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                        push_inst(&mut code, enc_str_w_uoff(0, SCRATCH0, 0));
                    }
                    MirVecOp::PopOption {
                        base_slot,
                        dst_opt_slot,
                    } => {
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        emit_agg_addr_x(&mut code, 0, dst_opt_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
                        push_inst(&mut code, enc_cbz_w(SCRATCH1, 48)); // cbz w10, .empty (+48)
                        push_inst(
                            &mut code,
                            0x5100_0400 | ((SCRATCH1 as u32) << 5) | (SCRATCH1 as u32),
                        ); // sub w10, w10, #1
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 0));
                        push_inst(&mut code, enc_movz_w(SCRATCH0, 1, 0));
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH0, 0, 0));
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH2, 0, 1));
                        push_inst(&mut code, enc_b(12)); // b .done (+12)
                        push_inst(&mut code, enc_str_w_uoff(31, 0, 0));
                        push_inst(&mut code, enc_str_w_uoff(31, 0, 1));
                    }
                    MirVecOp::Push { base_slot, val_reg } => {
                        emit_agg_addr_x(&mut code, 0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, 0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, 0, 3));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_b_cond(0x3, 12)); // b.lo .has_cap (+12 across movz + bl)
                        push_inst(&mut code, enc_movz_w(1, 4, 0)); // w1 = elem_bytes (4)
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeVecGrow,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, val_reg, 0);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(1, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(1, 1, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(1, 1, SCRATCH1, 2));
                        push_inst(&mut code, enc_str_w_uoff(0, 1, 0));
                        push_inst(
                            &mut code,
                            0x1100_0400 | ((SCRATCH1 as u32) << 5) | (SCRATCH1 as u32),
                        ); // add w10, w10, #1
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
                    }
                    MirVecOp::PushSlots {
                        base_slot,
                        src_slot,
                        stride_slots,
                    } => {
                        let stride = stride_slots.max(1) as usize;
                        let elem_bytes = (stride * 4) as i32;
                        emit_agg_addr_x(&mut code, 0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, 0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, 0, 3));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        let b_lo_off = code.len();
                        push_inst(&mut code, enc_b_cond(0x3, 0));
                        emit_load_imm_w(&mut code, 1, elem_bytes);
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeVecGrow,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                        let has_cap_rel = (code.len() - b_lo_off) as i32;
                        code[b_lo_off..b_lo_off + 4]
                            .copy_from_slice(&enc_b_cond(0x3, has_cap_rel).to_le_bytes());

                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2)); // w10 = len
                        emit_load_imm_w(&mut code, SCRATCH2, elem_bytes);
                        push_inst(&mut code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(0, 0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = dst elem ptr
                        for k in 0..stride {
                            emit_ldr_sp_word(&mut code, 1, agg_word_base + src_slot as usize + k);
                            push_inst(&mut code, enc_str_w_uoff(1, 0, k as u16));
                        }
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
                        push_inst(
                            &mut code,
                            0x1100_0400 | ((SCRATCH1 as u32) << 5) | (SCRATCH1 as u32),
                        );
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
                    }
                    MirVecOp::GetSlots {
                        dst_slot,
                        base_slot,
                        index_reg,
                        stride_slots,
                    } => {
                        let stride = stride_slots.max(1) as usize;
                        let elem_bytes = (stride * 4) as i32;
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, index_reg, SCRATCH1);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        let b_hs_off = code.len();
                        push_inst(&mut code, enc_b_cond(0x2, 0)); // b.hs .oob

                        emit_load_imm_w(&mut code, SCRATCH2, elem_bytes);
                        push_inst(&mut code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(0, 0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = src elem ptr
                        for k in 0..stride {
                            push_inst(&mut code, enc_ldr_w_uoff(1, 0, k as u16));
                            emit_str_sp_word(&mut code, 1, agg_word_base + dst_slot as usize + k);
                        }
                        let b_done_off = code.len();
                        push_inst(&mut code, enc_b(0));

                        let oob_rel = (code.len() - b_hs_off) as i32;
                        code[b_hs_off..b_hs_off + 4]
                            .copy_from_slice(&enc_b_cond(0x2, oob_rel).to_le_bytes());
                        for k in 0..stride {
                            emit_str_sp_word(&mut code, 31, agg_word_base + dst_slot as usize + k);
                        }
                        let done_rel = (code.len() - b_done_off) as i32;
                        code[b_done_off..b_done_off + 4]
                            .copy_from_slice(&enc_b(done_rel).to_le_bytes());
                    }
                    MirVecOp::SetSlots {
                        base_slot,
                        index_reg,
                        src_slot,
                        stride_slots,
                    } => {
                        let stride = stride_slots.max(1) as usize;
                        let elem_bytes = (stride * 4) as i32;
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, index_reg, SCRATCH1);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        let b_hs_off = code.len();
                        push_inst(&mut code, enc_b_cond(0x2, 0)); // b.hs .done

                        emit_load_imm_w(&mut code, SCRATCH2, elem_bytes);
                        push_inst(&mut code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(0, 0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = dst elem ptr
                        for k in 0..stride {
                            emit_ldr_sp_word(&mut code, 1, agg_word_base + src_slot as usize + k);
                            push_inst(&mut code, enc_str_w_uoff(1, 0, k as u16));
                        }
                        let done_rel = (code.len() - b_hs_off) as i32;
                        code[b_hs_off..b_hs_off + 4]
                            .copy_from_slice(&enc_b_cond(0x2, done_rel).to_le_bytes());
                    }
                    MirVecOp::PushByte {
                        base_slot,
                        byte_reg,
                    } => {
                        emit_agg_addr_x(&mut code, 0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, 0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, 0, 3));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_b_cond(0x3, 12)); // b.lo .has_cap (+12 across movz + bl)
                        push_inst(&mut code, enc_movz_w(1, 1, 0)); // w1 = elem_bytes (1)
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeVecGrow,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, byte_reg, 0);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(1, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(1, 1, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(1, 1, SCRATCH1, 0));
                        // strb w0, [x1, #0]
                        push_inst(&mut code, 0x3900_0000 | (1 << 5));
                        push_inst(
                            &mut code,
                            0x1100_0400 | ((SCRATCH1 as u32) << 5) | (SCRATCH1 as u32),
                        ); // add w10, w10, #1
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
                    }
                    MirVecOp::GetByte {
                        dst,
                        base_slot,
                        index_reg,
                    } => {
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        read_vreg_into(&mut code, index_reg, SCRATCH1);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
                        push_inst(&mut code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
                        push_inst(&mut code, enc_b_cond(0x2, 28)); // b.hs .oob (+28)
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 0));
                        push_inst(&mut code, enc_ldrb_w_uoff(SCRATCH0, SCRATCH0, 0));
                        push_inst(&mut code, enc_b(8));
                        push_inst(&mut code, enc_movz_w(SCRATCH0, 0, 0));
                        write_vreg_from(&mut code, dst, SCRATCH0);
                    }
                    MirVecOp::PrintDynStr { base_slot } => {
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(1, SCRATCH0, 2)); // w1 = len
                        push_inst(&mut code, enc_cbz_w(1, 20)); // cbz w1, .done (+20)
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 1));
                        push_inst(&mut code, enc_ldr_w_uoff(0, SCRATCH0, 0));
                        push_inst(&mut code, orr_x_lsl32(0, 0, SCRATCH1)); // x0 = ptr
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimePrintDynStr,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                    }
                    MirVecOp::AllocZero {
                        base_slot,
                        stride_slots,
                    } => {
                        let elem_bytes = (stride_slots.max(1) as i32) * 4;
                        emit_agg_addr_x(&mut code, 0, base_slot);
                        push_inst(&mut code, enc_str_w_uoff(31, 0, 0));
                        push_inst(&mut code, enc_str_w_uoff(31, 0, 1));
                        push_inst(&mut code, enc_str_w_uoff(31, 0, 2));
                        emit_load_imm_w(&mut code, 1, elem_bytes);
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeVecGrow,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                        emit_agg_addr_x(&mut code, SCRATCH0, base_slot);
                        push_inst(&mut code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 3));
                        push_inst(&mut code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
                    }
                    MirVecOp::Free {
                        base_slot,
                        elem_bytes,
                    } => {
                        emit_agg_addr_x(&mut code, 0, base_slot);
                        emit_load_imm_w(&mut code, 1, elem_bytes.max(1) as i32);
                        let call_offset = code.len();
                        push_inst(&mut code, enc_bl(0));
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeVecFree,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                    }
                }
            }

            MirInst::PrintInt { src, newline } => {
                read_vreg_into(&mut code, src, 0);
                let call_offset = code.len();
                push_inst(&mut code, enc_bl(0));
                let target = if newline {
                    RelocTarget::RuntimePrintIntLn
                } else {
                    RelocTarget::RuntimePrintInt
                };
                relocs.push(CodeReloc {
                    call_offset,
                    target,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
            }

            MirInst::PrintStr { str_idx, newline } => {
                let addr_load_offset = code.len();
                push_inst(&mut code, enc_adr_x(0, 0));
                let byte_len = mf
                    .strings
                    .get(str_idx as usize)
                    .map(|s| s.len())
                    .unwrap_or(0)
                    + usize::from(newline);
                emit_load_imm_w(&mut code, 1, byte_len as i32);
                let call_offset = code.len();
                push_inst(&mut code, enc_bl(0));
                relocs.push(CodeReloc {
                    call_offset,
                    target: RelocTarget::RuntimePrintStr { str_idx, newline },
                    addr_load_offset: Some(addr_load_offset),
                    aux_addr_load_offset: None,
                });
            }

            MirInst::Label(lbl) => {
                label_offsets.insert(lbl, code.len());
            }

            MirInst::Jump(target_label) => {
                let inst_offset = code.len();
                push_inst(&mut code, enc_b(0));
                patches.push(BranchPatch {
                    inst_offset,
                    target_label,
                    kind: BranchKind::Uncond,
                });
            }

            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                let rt = read_vreg(&mut code, cond_reg, SCRATCH0);
                let inst_offset = code.len();
                push_inst(&mut code, enc_cbz_w(rt, 0));
                patches.push(BranchPatch {
                    inst_offset,
                    target_label,
                    kind: BranchKind::Cbz { rt },
                });
            }

            MirInst::Ret { src } => {
                read_vreg_into(&mut code, src, 0);
                emit_epilogue_and_ret(&mut code);
            }

            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                    if param_idx < 8 {
                        push_inst(&mut code, enc_str_x_uoff(param_idx, SCRATCH0, 0));
                    } else if (param_idx as usize) < MAX_CALL_ARGS {
                        let stack_byte_off = frame_bytes + ((param_idx as usize) - 8) * 8;
                        if stack_byte_off < 4096 * 8 && stack_byte_off % 8 == 0 {
                            push_inst(
                                &mut code,
                                enc_ldr_x_sp(SCRATCH1, (stack_byte_off / 8) as u16),
                            );
                        } else {
                            emit_load_imm_w(&mut code, SCRATCH1, stack_byte_off as i32);
                            push_inst(&mut code, enc_add_x_from_sp_imm12(SCRATCH2, 0));
                            push_inst(&mut code, enc_add_x_lsl(SCRATCH2, SCRATCH2, SCRATCH1, 0));
                            push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH2, 0));
                        }
                        push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                    } else {
                        push_inst(&mut code, enc_str_x_uoff(31, SCRATCH0, 0));
                    }
                }
                MirPtrOp::CopyFromPtr {
                    dst_slot,
                    ptr_slot,
                    slot_count,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    for k in 0..slot_count {
                        if k < 4096 {
                            push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH1, k));
                        } else {
                            emit_load_imm_w(&mut code, SCRATCH2, (k as i32) * 4);
                            push_inst(&mut code, enc_add_x_lsl(SCRATCH2, SCRATCH1, SCRATCH2, 0));
                            push_inst(&mut code, enc_ldr_w_uoff(SCRATCH2, SCRATCH2, 0));
                        }
                        let dst_word = agg_word_base + dst_slot as usize + k as usize;
                        emit_str_sp_word(&mut code, SCRATCH2, dst_word);
                        if dst_word >= 4096 && k + 1 < slot_count {
                            emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                            push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                        }
                    }
                }
                MirPtrOp::CopyToPtr {
                    ptr_slot,
                    src_slot,
                    slot_count,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    for k in 0..slot_count {
                        let src_word = agg_word_base + src_slot as usize + k as usize;
                        emit_ldr_sp_word(&mut code, SCRATCH2, src_word);
                        if src_word >= 4096 {
                            emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                            push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                        }
                        if k < 4096 {
                            push_inst(&mut code, enc_str_w_uoff(SCRATCH2, SCRATCH1, k));
                        } else {
                            emit_load_imm_w(&mut code, SCRATCH0, (k as i32) * 4);
                            push_inst(&mut code, enc_add_x_lsl(SCRATCH0, SCRATCH1, SCRATCH0, 0));
                            push_inst(&mut code, enc_str_w_uoff(SCRATCH2, SCRATCH0, 0));
                        }
                    }
                }
                MirPtrOp::AddrOfSlot {
                    ptr_slot,
                    base_slot,
                    index_reg,
                    has_index,
                } => {
                    if has_index {
                        read_vreg_into(&mut code, index_reg, SCRATCH2);
                        push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                        push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH1, base_slot);
                    if has_index {
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                    push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
                MirPtrOp::OffsetPtr {
                    dst_ptr_slot,
                    src_ptr_slot,
                    word_offset,
                    index_reg,
                    has_index,
                } => {
                    if has_index {
                        read_vreg_into(&mut code, index_reg, SCRATCH2);
                        push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                        push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, src_ptr_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    let mut rem = (word_offset as usize) * 4;
                    while rem > 0 {
                        let step = rem.min(4092);
                        push_inst(
                            &mut code,
                            0x9100_0000
                                | (((step as u32) & 0x0FFF) << 10)
                                | ((SCRATCH1 as u32) << 5)
                                | (SCRATCH1 as u32),
                        );
                        rem -= step;
                    }
                    if has_index {
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, dst_ptr_slot);
                    push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
                MirPtrOp::AddrOfVecElem {
                    ptr_slot,
                    vec_slot,
                    index_reg,
                    stride_slots,
                } => {
                    read_vreg_into(&mut code, index_reg, SCRATCH2);
                    push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                    push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    emit_agg_addr_x(&mut code, SCRATCH0, vec_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    emit_load_imm_w(&mut code, SCRATCH0, (stride_slots.max(1) as i32) * 4);
                    push_inst(
                        &mut code,
                        0x9B20_0000
                            | ((SCRATCH0 as u32) << 16)
                            | ((SCRATCH1 as u32) << 10)
                            | ((SCRATCH2 as u32) << 5)
                            | (SCRATCH1 as u32),
                    );
                    emit_agg_addr_x(&mut code, SCRATCH0, ptr_slot);
                    push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
            },
        }
        pc += 1;
    }

    if !matches!(mf.insts.last(), Some(MirInst::Ret { .. })) {
        push_inst(&mut code, enc_movz_w(0, 0, 0));
        emit_epilogue_and_ret(&mut code);
    }

    for patch in patches {
        if let Some(&target_off) = label_offsets.get(&patch.target_label) {
            let delta = (target_off as isize - patch.inst_offset as isize) as i32;
            let encoded = match patch.kind {
                BranchKind::Uncond => enc_b(delta),
                BranchKind::Cbz { rt } => enc_cbz_w(rt, delta),
                BranchKind::BCond { cond } => enc_b_cond(cond, delta),
            };
            code[patch.inst_offset..patch.inst_offset + 4]
                .copy_from_slice(&encoded.to_le_bytes());
        }
    }

    ObjectCode {
        symbol_name: mf.symbol_name.clone(),
        code,
        relocs,
        strings: mf.strings.clone(),
        regalloc: plan,
    }
}

#[cfg(test)]
mod tests;
