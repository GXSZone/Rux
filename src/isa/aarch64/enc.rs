//! Low-level AArch64 (ARMv8-A A64) machine-code encoding primitives.

use crate::core::BinaryOp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::MirVecOp;
use std::collections::HashMap;

/// Dedicated caller-saved scratch registers disjoint from `LEAF_POOL`, `NON_LEAF_POOL`, `w0..w7`, and `x18`.
pub(super) const SCRATCH0: u8 = 16;
pub(super) const SCRATCH1: u8 = 17;
pub(super) const SCRATCH2: u8 = 8;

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
// Crate-Internal A64 Instruction Encoders
// ============================================================================

#[inline(always)]
pub(super) const fn enc_movn_w(rd: u8, imm16: u16, hw: u32) -> u32 {
    0x1280_0000 | ((hw & 1) << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mov_w(rd: u8, rm: u8) -> u32 {
    0x2A00_03E0 | (((rm as u32) & 0x1F) << 16) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mov_x(rd: u8, rm: u8) -> u32 {
    0xAA00_03E0 | (((rm as u32) & 0x1F) << 16) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_and_w_imm1(rd: u8, rn: u8) -> u32 {
    0x1200_0000 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sbfm_w(rd: u8, rn: u8, immr: u8, imms: u8) -> u32 {
    0x1300_0000
        | (((immr as u32) & 0x3F) << 16)
        | (((imms as u32) & 0x3F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sbfm_x(rd: u8, rn: u8, immr: u8, imms: u8) -> u32 {
    0x9340_0000
        | (((immr as u32) & 0x3F) << 16)
        | (((imms as u32) & 0x3F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ubfm_w(rd: u8, rn: u8, immr: u8, imms: u8) -> u32 {
    0x5300_0000
        | (((immr as u32) & 0x1F) << 16)
        | (((imms as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_w_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x0B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_w_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_w_imm12(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x1100_0000
        | (((imm12 as u32) & 0x0FFF) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_w_imm12(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x5100_0000
        | (((imm12 as u32) & 0x0FFF) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_x_imm12(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x9100_0000
        | (((imm12 as u32) & 0x0FFF) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_x_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_x_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCB00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mul_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9B00_7C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sdiv_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_0C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_udiv_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_0800
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_msub_x(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x9B00_8000
        | (((rm as u32) & 0x1F) << 16)
        | (((ra as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_and_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_orr_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0xAA00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_eor_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCA00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_lslv_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_2000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_lsrv_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_2400
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_asrv_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_2800
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_cmp_x_reg(rn: u8, rm: u8) -> u32 {
    0xEB00_001F | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
pub(super) const fn enc_cmp_x_imm12(rn: u8, imm12: u16) -> u32 {
    0xF100_001F | (((imm12 as u32) & 0x0FFF) << 10) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
pub(super) const fn enc_csel_x(rd: u8, rn: u8, rm: u8, cond: u8) -> u32 {
    0x9A80_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((cond as u32) & 0xF) << 12)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mul_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1B00_7C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sdiv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_0C00
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_msub_w(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x1B00_8000
        | (((rm as u32) & 0x1F) << 16)
        | (((ra as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_umaddl(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x9B20_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((ra as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_and_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x0A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_orr_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x2A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_orr_x_lsl32(rd: u8, lo: u8, hi: u8) -> u32 {
    0xAA00_8000
        | (((hi as u32) & 0x1F) << 16)
        | (((lo as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_lsr_x_32(rd: u8, rn: u8) -> u32 {
    0xD360_FC00 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_eor_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4A00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_lslv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_2000
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_asrv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_2800
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_cmp_w_reg(rn: u8, rm: u8) -> u32 {
    0x6B00_001F | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
pub(super) const fn enc_cmp_w_imm12(rn: u8, imm12: u16) -> u32 {
    0x7100_001F | (((imm12 as u32) & 0x0FFF) << 10) | (((rn as u32) & 0x1F) << 5)
}

#[inline(always)]
pub(super) const fn enc_cset_w(rd: u8, cond: u8) -> u32 {
    let inv = ((cond ^ 1) & 0xF) as u32;
    0x1A9F_07E0 | (inv << 12) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_csel_w(rd: u8, rn: u8, rm: u8, cond: u8) -> u32 {
    0x1A80_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((cond as u32) & 0xF) << 12)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_str_x_sp(rt: u8, slot8: u16) -> u32 {
    0xF900_03E0 | (((slot8 as u32) & 0x0FFF) << 10) | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldr_x_sp(rt: u8, slot8: u16) -> u32 {
    0xF940_03E0 | (((slot8 as u32) & 0x0FFF) << 10) | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_str_x_uoff(rt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xF900_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldr_x_uoff(rt: u8, rn_sp: u8, slot8: u16) -> u32 {
    0xF940_0000
        | (((slot8 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_str_w_uoff(rt: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xB900_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldr_w_uoff(rt: u8, rn_sp: u8, slot4: u16) -> u32 {
    0xB940_0000
        | (((slot4 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_strb_w_uoff(rt: u8, rn_sp: u8, byte_off: u16) -> u32 {
    0x3900_0000
        | (((byte_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldrb_w_uoff(rt: u8, rn_sp: u8, byte_off: u16) -> u32 {
    0x3940_0000
        | (((byte_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldrsb_w_uoff(rt: u8, rn_sp: u8, byte_off: u16) -> u32 {
    0x39C0_0000
        | (((byte_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_strh_w_uoff(rt: u8, rn_sp: u8, half_off: u16) -> u32 {
    0x7900_0000
        | (((half_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldrh_w_uoff(rt: u8, rn_sp: u8, half_off: u16) -> u32 {
    0x7940_0000
        | (((half_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_ldrsh_w_uoff(rt: u8, rn_sp: u8, half_off: u16) -> u32 {
    0x79C0_0000
        | (((half_off as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_x_imm12(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xD100_0000
        | (((imm12 as u32) & 0x0FFF) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sxtw_x(rd: u8, rn: u8) -> u32 {
    0x9340_7C00 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_uxtw_x(rd: u8, rn: u8) -> u32 {
    0xD340_7C00 | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_madd_x(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x9B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((ra as u32) & 0x1F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_movz_x(rd: u8, imm16: u16, hw: u32) -> u32 {
    0xD280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_movn_x(rd: u8, imm16: u16, hw: u32) -> u32 {
    0x9280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_movk_x(rd: u8, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_x_from_sp_imm12(rd: u8, imm12: u16) -> u32 {
    0x9100_03E0 | (((imm12 as u32) & 0x0FFF) << 10) | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_x_lsl(rd: u8, rn: u8, rm: u8, shift: u8) -> u32 {
    0x8B00_0000
        | (((rm as u32) & 0x1F) << 16)
        | (((shift as u32) & 0x3F) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_sp_imm12_lsl12(imm12: u16) -> u32 {
    0xD140_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

#[inline(always)]
pub(super) const fn enc_add_sp_imm12_lsl12(imm12: u16) -> u32 {
    0x9140_03FF | (((imm12 as u32) & 0x0FFF) << 10)
}

#[inline(always)]
pub(super) const fn enc_b(byte_offset: i32) -> u32 {
    let imm26 = ((byte_offset >> 2) as u32) & 0x03FF_FFFF;
    0x1400_0000 | imm26
}

#[inline(always)]
pub(super) const fn enc_b_cond(cond: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0x5400_0000 | (imm19 << 5) | ((cond as u32) & 0xF)
}

#[inline(always)]
pub(super) const fn enc_cbz_w(rt: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0x3400_0000 | (imm19 << 5) | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_cbnz_w(rt: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0x3500_0000 | (imm19 << 5) | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_cbz_x(rt: u8, byte_offset: i32) -> u32 {
    let imm19 = ((byte_offset >> 2) as u32) & 0x0007_FFFF;
    0xB400_0000 | (imm19 << 5) | ((rt as u32) & 0x1F)
}

// ============================================================================
// Immediate, Stack-Frame, Register & Branch Emission Primitives
// ============================================================================

#[inline(always)]
pub(super) fn push_inst(code: &mut Vec<u8>, inst: u32) {
    code.extend_from_slice(&inst.to_le_bytes());
}

/// Emits minimal `MOVZ` / `MOVN` / `MOVZ+MOVK` sequence to load any 32-bit immediate into `Wd`.
pub(super) fn emit_load_imm_w(code: &mut Vec<u8>, rd: u8, imm: i32) {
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

/// Emits minimal `MOVZ` / `MOVN` / `MOVK` sequence to load any 64-bit signed immediate into `Xd`.
pub(super) fn emit_load_imm_x(code: &mut Vec<u8>, rd: u8, val: i64) {
    let u = val as u64;
    if val >= 0 && u <= 0xFFFF_FFFF {
        emit_load_imm_w(code, rd, u as i32);
    } else if (-65536..0).contains(&val) {
        push_inst(code, enc_movn_x(rd, (!u) as u16, 0));
    } else {
        let mut emitted = false;
        for hw in 0..4u32 {
            let chunk = ((u >> (hw * 16)) & 0xFFFF) as u16;
            if chunk != 0 || (hw == 3 && !emitted) {
                if !emitted {
                    push_inst(code, enc_movz_x(rd, chunk, hw));
                    emitted = true;
                } else {
                    push_inst(code, enc_movk_x(rd, chunk, hw));
                }
            }
        }
    }
}

pub(super) fn emit_sp_sub(code: &mut Vec<u8>, bytes: usize) {
    let hi = (bytes >> 12) & 0x0FFF;
    let lo = bytes & 0x0FFF;
    if hi > 0 {
        push_inst(code, enc_sub_sp_imm12_lsl12(hi as u16));
    }
    if lo > 0 {
        push_inst(code, enc_sub_sp_imm12(lo as u16));
    }
}

pub(super) fn emit_sp_add(code: &mut Vec<u8>, bytes: usize) {
    let hi = (bytes >> 12) & 0x0FFF;
    let lo = bytes & 0x0FFF;
    if lo > 0 {
        push_inst(code, enc_add_sp_imm12(lo as u16));
    }
    if hi > 0 {
        push_inst(code, enc_add_sp_imm12_lsl12(hi as u16));
    }
}

/// Computes `&stack[agg_word_base + slot]` into 64-bit register `Xd`.
pub(super) fn emit_agg_addr_x(code: &mut Vec<u8>, rd: u8, agg_word_base: usize, slot: u16) {
    let mut rem = (agg_word_base + (slot as usize)) * 4;
    if rem < 4096 {
        push_inst(code, enc_add_x_from_sp_imm12(rd, rem as u16));
    } else {
        push_inst(code, enc_add_x_from_sp_imm12(rd, 0));
        while rem > 0 {
            let step = rem.min(4092);
            push_inst(code, enc_add_x_imm12(rd, rd, step as u16));
            rem -= step;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum BranchKind {
    Uncond,
    Cbz { rt: u8 },
    CbzX { rt: u8 },
    BCond { cond: u8 },
}

pub(super) struct BranchPatch {
    pub(super) inst_offset: usize,
    pub(super) target_label: u16,
    pub(super) kind: BranchKind,
}

/// Patches all recorded A64 PC-relative branch instructions once label offsets are resolved.
pub(super) fn patch_branches(
    code: &mut [u8],
    label_offsets: &HashMap<u16, usize>,
    patches: &[BranchPatch],
) {
    for patch in patches {
        if let Some(&target_off) = label_offsets.get(&patch.target_label) {
            let delta = (target_off as isize - patch.inst_offset as isize) as i32;
            let encoded = match patch.kind {
                BranchKind::Uncond => enc_b(delta),
                BranchKind::Cbz { rt } => enc_cbz_w(rt, delta),
                BranchKind::CbzX { rt } => enc_cbz_x(rt, delta),
                BranchKind::BCond { cond } => enc_b_cond(cond, delta),
            };
            code[patch.inst_offset..patch.inst_offset + 4]
                .copy_from_slice(&encoded.to_le_bytes());
        }
    }
}

#[inline]
pub(super) fn phys_of(pool: &[(u8, bool)], pool_idx: u8) -> u8 {
    pool.get(pool_idx as usize).map(|&(r, _)| r).unwrap_or(19)
}

#[inline]
pub(super) fn spill_word_offset(plan: &RegAllocPlan, spill_word_base: usize, slot: u16) -> usize {
    let stride = if plan.has_64bit_vreg { 2 } else { 1 };
    spill_word_base + (slot as usize) * stride
}

#[inline]
pub(super) fn spill_slot8_offset(spill_word_base: usize, slot: u16) -> usize {
    (spill_word_base / 2) + (slot as usize)
}

#[inline]
fn two_scratch_regs_excluding(rt: u8) -> (u8, u8) {
    let mut picks = [0u8; 2];
    let mut n = 0;
    for cand in [SCRATCH0, SCRATCH1, SCRATCH2] {
        if cand != rt && n < 2 {
            picks[n] = cand;
            n += 1;
        }
    }
    (picks[0], picks[1])
}

pub(super) fn emit_ldr_sp_x(code: &mut Vec<u8>, rt: u8, slot8: usize) {
    if slot8 < 4096 {
        push_inst(code, enc_ldr_x_sp(rt, slot8 as u16));
    } else {
        let (t0, t1) = two_scratch_regs_excluding(rt);
        emit_load_imm_w(code, t0, (slot8 * 8) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(t1, 0));
        push_inst(code, enc_add_x_lsl(t1, t1, t0, 0));
        push_inst(code, enc_ldr_x_uoff(rt, t1, 0));
    }
}

pub(super) fn emit_str_sp_x(code: &mut Vec<u8>, rt: u8, slot8: usize) {
    if slot8 < 4096 {
        push_inst(code, enc_str_x_sp(rt, slot8 as u16));
    } else {
        let (t0, t1) = two_scratch_regs_excluding(rt);
        emit_load_imm_w(code, t0, (slot8 * 8) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(t1, 0));
        push_inst(code, enc_add_x_lsl(t1, t1, t0, 0));
        push_inst(code, enc_str_x_uoff(rt, t1, 0));
    }
}

pub(super) fn emit_ldr_sp_word(code: &mut Vec<u8>, rt: u8, word_idx: usize) {
    if word_idx < 4096 {
        push_inst(code, enc_ldr_w_uoff(rt, 31, word_idx as u16));
    } else {
        emit_load_imm_w(code, SCRATCH0, (word_idx * 4) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
        push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
        push_inst(code, enc_ldr_w_uoff(rt, SCRATCH1, 0));
    }
}

pub(super) fn emit_str_sp_word(code: &mut Vec<u8>, rt: u8, word_idx: usize) {
    if word_idx < 4096 {
        push_inst(code, enc_str_w_uoff(rt, 31, word_idx as u16));
    } else {
        emit_load_imm_w(code, SCRATCH0, (word_idx * 4) as i32);
        push_inst(code, enc_add_x_from_sp_imm12(SCRATCH1, 0));
        push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH0, 0));
        push_inst(code, enc_str_w_uoff(rt, SCRATCH1, 0));
    }
}

#[inline]
pub(super) fn read_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    vreg: u16,
    scratch: u8,
) -> u8 {
    match plan.loc_of(vreg) {
        RegLocation::Phys(idx) => phys_of(pool, idx),
        RegLocation::Spill(s) => {
            emit_ldr_sp_word(code, scratch, spill_word_offset(plan, spill_word_base, s));
            scratch
        }
    }
}

#[inline]
pub(super) fn read_vreg_into(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    vreg: u16,
    dst_phys: u8,
) {
    match plan.loc_of(vreg) {
        RegLocation::Phys(idx) => {
            let pr = phys_of(pool, idx);
            if pr != dst_phys {
                push_inst(code, enc_mov_w(dst_phys, pr));
            }
        }
        RegLocation::Spill(s) => {
            emit_ldr_sp_word(code, dst_phys, spill_word_offset(plan, spill_word_base, s));
        }
    }
}

#[inline]
pub(super) fn write_vreg_from_spill_only(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    spill_word_base: usize,
    dst_vreg: u16,
    slot: u16,
    src_phys: u8,
) {
    if plan.is_wide_vreg(dst_vreg) {
        if src_phys != 31 {
            push_inst(code, enc_mov_w(src_phys, src_phys));
        }
        emit_str_sp_x(code, src_phys, spill_slot8_offset(spill_word_base, slot));
    } else {
        emit_str_sp_word(code, src_phys, spill_word_offset(plan, spill_word_base, slot));
    }
}

#[inline]
pub(super) fn write_vreg_from(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst_vreg: u16,
    src_phys: u8,
) {
    match plan.loc_of(dst_vreg) {
        RegLocation::Phys(idx) => {
            let pr = phys_of(pool, idx);
            if pr != src_phys || plan.is_wide_vreg(dst_vreg) {
                push_inst(code, enc_mov_w(pr, src_phys));
            }
        }
        RegLocation::Spill(s) => {
            if plan.is_wide_vreg(dst_vreg) {
                if src_phys != 31 {
                    push_inst(code, enc_mov_w(src_phys, src_phys));
                }
                emit_str_sp_x(code, src_phys, spill_slot8_offset(spill_word_base, s));
            } else {
                emit_str_sp_word(code, src_phys, spill_word_offset(plan, spill_word_base, s));
            }
        }
    }
}

#[inline]
pub(super) fn read_vreg_64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    vreg: u16,
    scratch: u8,
) -> u8 {
    if plan.is_wide_vreg(vreg) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => phys_of(pool, idx),
            RegLocation::Spill(s) => {
                emit_ldr_sp_x(code, scratch, spill_slot8_offset(spill_word_base, s));
                scratch
            }
        }
    } else {
        read_vreg(code, plan, pool, spill_word_base, vreg, scratch)
    }
}

#[inline]
pub(super) fn read_vreg_into_64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    vreg: u16,
    dst_phys: u8,
) {
    if plan.is_wide_vreg(vreg) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => {
                let pr = phys_of(pool, idx);
                if pr != dst_phys {
                    push_inst(code, enc_mov_x(dst_phys, pr));
                }
            }
            RegLocation::Spill(s) => {
                emit_ldr_sp_x(code, dst_phys, spill_slot8_offset(spill_word_base, s));
            }
        }
    } else {
        read_vreg_into(code, plan, pool, spill_word_base, vreg, dst_phys);
    }
}

#[inline]
pub(super) fn write_vreg_from_64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst_vreg: u16,
    src_phys: u8,
) {
    if plan.is_wide_vreg(dst_vreg) {
        match plan.loc_of(dst_vreg) {
            RegLocation::Phys(idx) => {
                let pr = phys_of(pool, idx);
                if pr != src_phys {
                    push_inst(code, enc_mov_x(pr, src_phys));
                }
            }
            RegLocation::Spill(s) => {
                emit_str_sp_x(code, src_phys, spill_slot8_offset(spill_word_base, s));
            }
        }
    } else {
        write_vreg_from(code, plan, pool, spill_word_base, dst_vreg, src_phys);
    }
}

/// Emits A64 signed arithmetic, bitwise, shift, or comparison instructions for `Wd = Wl <op> Wr`.
pub(super) fn emit_binop_alu(code: &mut Vec<u8>, op: BinaryOp, rd: u8, rl: u8, rr: u8) {
    match op {
        BinaryOp::Add => push_inst(code, enc_add_w_reg(rd, rl, rr)),
        BinaryOp::Sub => push_inst(code, enc_sub_w_reg(rd, rl, rr)),
        BinaryOp::Mul => push_inst(code, enc_mul_w(rd, rl, rr)),
        BinaryOp::Div => push_inst(code, enc_sdiv_w(rd, rl, rr)),
        BinaryOp::Rem => {
            push_inst(code, enc_sdiv_w(SCRATCH2, rl, rr));
            push_inst(code, enc_msub_w(SCRATCH2, SCRATCH2, rr, rl));
            push_inst(code, enc_cmp_w_imm12(rr, 0));
            push_inst(code, enc_csel_w(rd, 31, SCRATCH2, 0x0));
        }
        BinaryOp::BitAnd => push_inst(code, enc_and_w(rd, rl, rr)),
        BinaryOp::BitOr => push_inst(code, enc_orr_w(rd, rl, rr)),
        BinaryOp::BitXor => push_inst(code, enc_eor_w(rd, rl, rr)),
        BinaryOp::Shl => push_inst(code, enc_lslv_w(rd, rl, rr)),
        BinaryOp::Shr => push_inst(code, enc_asrv_w(rd, rl, rr)),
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
            push_inst(code, enc_cmp_w_reg(rl, rr));
            push_inst(code, enc_cset_w(rd, cond));
        }
        BinaryOp::UDiv
        | BinaryOp::URem
        | BinaryOp::ULt
        | BinaryOp::ULe
        | BinaryOp::UGt
        | BinaryOp::UGe
        | BinaryOp::UShr => {
            unreachable!("unsigned ops are dispatched to sys::emit_unsigned_binop")
        }
    }
}

/// Emits capacity check (`len < cap`) and grows the A64 vector via `RuntimeVecGrow` in a shrink-wrapped cold path.
fn emit_vec_ensure_cap(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    agg_word_base: usize,
    base_slot: u16,
    elem_bytes: i32,
) {
    emit_agg_addr_x(code, 0, agg_word_base, base_slot);
    push_inst(code, enc_ldr_w_uoff(SCRATCH1, 0, 2));
    push_inst(code, enc_ldr_w_uoff(SCRATCH2, 0, 3));
    push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
    let b_lo_off = code.len();
    push_inst(code, enc_b_cond(0x3, 0));

    let mut gp_saves: Vec<u8> = Vec::new();
    let mut fp_saves: Vec<u8> = Vec::new();
    if !plan.has_calls {
        gp_saves.push(30); // LR must be preserved across BL in leaf functions
        for &idx in &plan.used_pool_indices {
            if let Some(&(preg, is_cs)) = pool.get(idx as usize) {
                if !is_cs && !gp_saves.contains(&preg) {
                    gp_saves.push(preg);
                }
            }
        }
        for &idx in &plan.used_fp_pool_indices {
            let dreg = (8 + idx).min(28);
            if dreg >= 16 && !fp_saves.contains(&dreg) {
                fp_saves.push(dreg);
            }
        }
    }
    let save_bytes = ((gp_saves.len() + fp_saves.len()) * 8 + 15) & !15;
    if save_bytes > 0 {
        emit_sp_sub(code, save_bytes);
        for (i, &reg) in gp_saves.iter().enumerate() {
            emit_str_sp_x(code, reg, i);
        }
        for (i, &dreg) in fp_saves.iter().enumerate() {
            let slot8 = (gp_saves.len() + i) as u32;
            push_inst(code, 0xFD00_03E0 | ((slot8 & 0x0FFF) << 10) | ((dreg as u32) & 0x1F));
        }
    }

    emit_load_imm_w(code, 1, elem_bytes);
    let call_offset = code.len();
    push_inst(code, enc_bl(0));
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::RuntimeVecGrow,
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });

    if save_bytes > 0 {
        for (i, &dreg) in fp_saves.iter().enumerate().rev() {
            let slot8 = (gp_saves.len() + i) as u32;
            push_inst(code, 0xFD40_03E0 | ((slot8 & 0x0FFF) << 10) | ((dreg as u32) & 0x1F));
        }
        for (i, &reg) in gp_saves.iter().enumerate().rev() {
            emit_ldr_sp_x(code, reg, i);
        }
        emit_sp_add(code, save_bytes);
    }

    let has_cap_rel = (code.len() - b_lo_off) as i32;
    code[b_lo_off..b_lo_off + 4].copy_from_slice(&enc_b_cond(0x3, has_cap_rel).to_le_bytes());
}

/// Emits `MirVecOp` lowering sequences against stack-allocated `{ ptr, len, cap }` descriptors.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    strings: &[String],
    vop: MirVecOp,
) {
    match vop {
        MirVecOp::Init { base_slot } => {
            let w = agg_word_base + (base_slot as usize);
            emit_str_sp_word(code, 31, w);
            emit_str_sp_word(code, 31, w + 1);
            emit_str_sp_word(code, 31, w + 2);
            emit_str_sp_word(code, 31, w + 3);
        }
        MirVecOp::InitStaticStr { base_slot, str_idx } => {
            let adr_off = code.len();
            push_inst(code, enc_adr_x(SCRATCH0, 0));
            relocs.push(CodeReloc {
                call_offset: adr_off,
                target: RelocTarget::RodataAddr { str_idx },
                addr_load_offset: Some(adr_off),
                aux_addr_load_offset: None,
            });
            emit_agg_addr_x(code, SCRATCH1, agg_word_base, base_slot);
            push_inst(code, enc_str_w_uoff(SCRATCH0, SCRATCH1, 0));
            push_inst(code, enc_lsr_x_32(SCRATCH2, SCRATCH0));
            push_inst(code, enc_str_w_uoff(SCRATCH2, SCRATCH1, 1));
            let str_len = strings.get(str_idx as usize).map(|s| s.len()).unwrap_or(0) as i32;
            emit_load_imm_w(code, SCRATCH0, str_len);
            push_inst(code, enc_str_w_uoff(SCRATCH0, SCRATCH1, 2));
            push_inst(code, enc_str_w_uoff(31, SCRATCH1, 3));
        }
        MirVecOp::Get {
            dst,
            base_slot,
            index_reg,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            push_inst(code, enc_b_cond(0x2, 28)); // b.hs .oob (+28)
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_b(8)); // b .done (+8)
            push_inst(code, enc_movz_w(SCRATCH0, 0, 0));
            write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        MirVecOp::Set {
            base_slot,
            index_reg,
            val_reg,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            read_vreg_into(code, plan, pool, spill_word_base, val_reg, 0);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            push_inst(code, enc_b_cond(0x2, 24)); // b.hs .done (+24)
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            push_inst(code, enc_str_w_uoff(0, SCRATCH0, 0));
        }
        MirVecOp::PopOption {
            base_slot,
            dst_opt_slot,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            emit_agg_addr_x(code, 0, agg_word_base, dst_opt_slot);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
            push_inst(code, enc_cbz_w(SCRATCH1, 48)); // cbz w10, .empty (+48)
            push_inst(code, enc_sub_w_imm12(SCRATCH1, SCRATCH1, 1));
            push_inst(code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 0));
            push_inst(code, enc_movz_w(SCRATCH0, 1, 0));
            push_inst(code, enc_str_w_uoff(SCRATCH0, 0, 0));
            push_inst(code, enc_str_w_uoff(SCRATCH2, 0, 1));
            push_inst(code, enc_b(12)); // b .done (+12)
            push_inst(code, enc_str_w_uoff(31, 0, 0));
            push_inst(code, enc_str_w_uoff(31, 0, 1));
        }
        MirVecOp::Push { base_slot, val_reg } => {
            emit_vec_ensure_cap(code, relocs, plan, pool, agg_word_base, base_slot, 4);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, val_reg, 0);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(1, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(1, 1, SCRATCH2));
            push_inst(code, enc_add_x_lsl(1, 1, SCRATCH1, 2));
            push_inst(code, enc_str_w_uoff(0, 1, 0));
            push_inst(code, enc_add_w_imm12(SCRATCH1, SCRATCH1, 1));
            push_inst(code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
        }
        MirVecOp::PushSlots {
            base_slot,
            src_slot,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            emit_vec_ensure_cap(code, relocs, plan, pool, agg_word_base, base_slot, elem_bytes);

            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2)); // w10 = len
            emit_load_imm_w(code, SCRATCH2, elem_bytes);
            push_inst(code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(0, 0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = dst elem ptr
            for k in 0..stride {
                emit_ldr_sp_word(code, 1, agg_word_base + src_slot as usize + k);
                push_inst(code, enc_str_w_uoff(1, 0, k as u16));
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
            push_inst(code, enc_add_w_imm12(SCRATCH1, SCRATCH1, 1));
            push_inst(code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
        }
        MirVecOp::GetSlots {
            dst_slot,
            base_slot,
            index_reg,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            let b_hs_off = code.len();
            push_inst(code, enc_b_cond(0x2, 0)); // b.hs .oob

            emit_load_imm_w(code, SCRATCH2, elem_bytes);
            push_inst(code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(0, 0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = src elem ptr
            for k in 0..stride {
                push_inst(code, enc_ldr_w_uoff(1, 0, k as u16));
                emit_str_sp_word(code, 1, agg_word_base + dst_slot as usize + k);
            }
            let b_done_off = code.len();
            push_inst(code, enc_b(0));

            let oob_rel = (code.len() - b_hs_off) as i32;
            code[b_hs_off..b_hs_off + 4].copy_from_slice(&enc_b_cond(0x2, oob_rel).to_le_bytes());
            for k in 0..stride {
                emit_str_sp_word(code, 31, agg_word_base + dst_slot as usize + k);
            }
            let done_rel = (code.len() - b_done_off) as i32;
            code[b_done_off..b_done_off + 4].copy_from_slice(&enc_b(done_rel).to_le_bytes());
        }
        MirVecOp::SetSlots {
            base_slot,
            index_reg,
            src_slot,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            let b_hs_off = code.len();
            push_inst(code, enc_b_cond(0x2, 0)); // b.hs .done

            emit_load_imm_w(code, SCRATCH2, elem_bytes);
            push_inst(code, enc_mul_w(SCRATCH1, SCRATCH1, SCRATCH2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(0, 0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(0, 0, SCRATCH1, 0)); // x0 = dst elem ptr
            for k in 0..stride {
                emit_ldr_sp_word(code, 1, agg_word_base + src_slot as usize + k);
                push_inst(code, enc_str_w_uoff(1, 0, k as u16));
            }
            let done_rel = (code.len() - b_hs_off) as i32;
            code[b_hs_off..b_hs_off + 4].copy_from_slice(&enc_b_cond(0x2, done_rel).to_le_bytes());
        }
        MirVecOp::PushByte {
            base_slot,
            byte_reg,
        } => {
            emit_vec_ensure_cap(code, relocs, plan, pool, agg_word_base, base_slot, 1);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, byte_reg, 0);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 2));
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(1, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(1, 1, SCRATCH2));
            push_inst(code, enc_add_x_lsl(1, 1, SCRATCH1, 0));
            push_inst(code, enc_strb_w_uoff(0, 1, 0));
            push_inst(code, enc_add_w_imm12(SCRATCH1, SCRATCH1, 1));
            push_inst(code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
        }
        MirVecOp::GetByte {
            dst,
            base_slot,
            index_reg,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2));
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            push_inst(code, enc_b_cond(0x2, 28)); // b.hs .oob (+28)
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 0));
            push_inst(code, enc_ldrb_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_b(8));
            push_inst(code, enc_movz_w(SCRATCH0, 0, 0));
            write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        MirVecOp::PrintDynStr { base_slot } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            push_inst(code, enc_ldr_w_uoff(1, SCRATCH0, 2)); // w1 = len
            push_inst(code, enc_cbz_w(1, 20)); // cbz w1, .done (+20)
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(0, 0, SCRATCH1)); // x0 = ptr
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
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
            emit_agg_addr_x(code, 0, agg_word_base, base_slot);
            push_inst(code, enc_str_w_uoff(31, 0, 0));
            push_inst(code, enc_str_w_uoff(31, 0, 1));
            push_inst(code, enc_str_w_uoff(31, 0, 2));
            emit_load_imm_w(code, 1, elem_bytes);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeVecGrow,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            push_inst(code, enc_ldr_w_uoff(SCRATCH1, SCRATCH0, 3));
            push_inst(code, enc_str_w_uoff(SCRATCH1, SCRATCH0, 2));
        }
        MirVecOp::Free {
            base_slot,
            elem_bytes,
        } => {
            emit_agg_addr_x(code, 0, agg_word_base, base_slot);
            emit_load_imm_w(code, 1, elem_bytes.max(1) as i32);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeVecFree,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        MirVecOp::GetUnchecked { .. }
        | MirVecOp::SetUnchecked { .. }
        | MirVecOp::GetSlotField { .. }
        | MirVecOp::SetSlotField { .. } => {
            unreachable!("fast-path MirVecOp variants are dispatched in mod.rs")
        }
    }
}
