//! Byte-accurate raw pointer and aggregate stack-slot lowering for `isa::aarch64`.

use super::enc::{
    emit_agg_addr_x, emit_ldr_sp_word, emit_ldr_sp_x, emit_load_imm_w, emit_load_imm_x,
    emit_sp_add, emit_sp_sub, emit_str_sp_word, emit_str_sp_x, enc_add_w_reg, enc_add_x_imm12,
    enc_add_x_lsl, enc_add_x_reg, enc_and_w, enc_and_x, enc_b, enc_b_cond, enc_bl, enc_cbz_x,
    enc_cmp_x_reg, enc_ldr_w_uoff, enc_ldr_x_uoff, enc_ldrb_w_uoff, enc_ldrh_w_uoff,
    enc_ldrsb_w_uoff, enc_ldrsh_w_uoff, enc_madd_x, enc_mov_x, enc_movz_w, enc_mul_w,
    enc_mul_x, enc_str_w_uoff, enc_str_x_uoff, enc_strb_w_uoff, enc_strh_w_uoff, enc_sub_w_reg,
    enc_sub_x_imm12, enc_sub_x_reg, enc_sxtw_x, enc_ubfm_w, enc_uxtw_x, phys_of, push_inst,
    read_vreg_64, read_vreg_into, read_vreg_into_64, spill_slot8_offset, spill_word_offset,
    write_vreg_from, write_vreg_from_64, SCRATCH0, SCRATCH1, SCRATCH2,
};
use super::fp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{BitIntrinsicKind, MirIntrinsicOp, MirPtrOffsetSpec, MirPtrOp};

#[inline]
fn emit_add_signed_i64(code: &mut Vec<u8>, rd_x: u8, scratch_x: u8, offset: i64) {
    if offset == 0 {
        return;
    }
    if (1..4096).contains(&offset) {
        push_inst(code, enc_add_x_imm12(rd_x, rd_x, offset as u16));
    } else if (-4095..0).contains(&offset) {
        push_inst(code, enc_sub_x_imm12(rd_x, rd_x, (-offset) as u16));
    } else {
        emit_load_imm_x(code, scratch_x, offset);
        push_inst(code, enc_add_x_lsl(rd_x, rd_x, scratch_x, 0));
    }
}

/// Loads `agg_slots[ptr_slot]` into `SCRATCH1` and returns `(base_x, scaled_uoff)`.
/// Leaves `SCRATCH2` untouched so callers may keep a data register in `SCRATCH2`.
fn emit_load_ptr_plus_uoff(
    code: &mut Vec<u8>,
    agg_word_base: usize,
    ptr_slot: u16,
    byte_offset: u32,
    align: u32,
) -> (u8, u16) {
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
    push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
    let a = align.max(1);
    if byte_offset.is_multiple_of(a) && (byte_offset / a) < 4096 {
        (SCRATCH1, (byte_offset / a) as u16)
    } else {
        emit_add_signed_i64(code, SCRATCH1, SCRATCH0, byte_offset as i64);
        (SCRATCH1, 0)
    }
}

/// Resolves `&agg_slots[base_slot] + byte_offset` using `[SP, #uoff]` when aligned and in range.
/// Leaves `SCRATCH2` untouched.
fn resolve_stack_byte_base(
    code: &mut Vec<u8>,
    agg_word_base: usize,
    base_slot: u16,
    byte_offset: u32,
    align: u32,
) -> (u8, u16) {
    let total = (agg_word_base + base_slot as usize) * 4 + (byte_offset as usize);
    let a = align.max(1) as usize;
    if total.is_multiple_of(a) && (total / a) < 4096 {
        (31, (total / a) as u16)
    } else {
        emit_agg_addr_x(code, SCRATCH1, agg_word_base, base_slot);
        emit_add_signed_i64(code, SCRATCH1, SCRATCH0, byte_offset as i64);
        (SCRATCH1, 0)
    }
}

fn emit_gp_load_sized(
    code: &mut Vec<u8>,
    rd: u8,
    base_x: u8,
    uoff: u16,
    width_bytes: u8,
    signed: bool,
) {
    let inst = match (width_bytes, signed) {
        (0, _) => enc_movz_w(rd, 0, 0),
        (1, false) => enc_ldrb_w_uoff(rd, base_x, uoff),
        (1, true) => enc_ldrsb_w_uoff(rd, base_x, uoff),
        (2, false) => enc_ldrh_w_uoff(rd, base_x, uoff),
        (2, true) => enc_ldrsh_w_uoff(rd, base_x, uoff),
        (4, _) => enc_ldr_w_uoff(rd, base_x, uoff),
        (8, _) => enc_ldr_x_uoff(rd, base_x, uoff),
        _ => unreachable!("unsupported byte load width: {}", width_bytes),
    };
    push_inst(code, inst);
}

fn emit_gp_store_sized(code: &mut Vec<u8>, rs: u8, base_x: u8, uoff: u16, width_bytes: u8) {
    match width_bytes {
        0 => {}
        1 => push_inst(code, enc_strb_w_uoff(rs, base_x, uoff)),
        2 => push_inst(code, enc_strh_w_uoff(rs, base_x, uoff)),
        4 => push_inst(code, enc_str_w_uoff(rs, base_x, uoff)),
        8 => push_inst(code, enc_str_x_uoff(rs, base_x, uoff)),
        _ => unreachable!("unsupported byte store width: {}", width_bytes),
    }
}

/// Emits AArch64 machine code for the 10 byte-accurate `MirPtrOp` variants.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_byte_ptr_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    ptr_offsets: &[MirPtrOffsetSpec],
    pop: MirPtrOp,
) {
    match pop {
        MirPtrOp::OffsetBytes {
            spec_idx,
            index_reg,
            has_index,
        } => {
            let Some(&MirPtrOffsetSpec {
                dst_ptr_slot,
                src_ptr_slot,
                static_bytes,
                elem_bytes,
            }) = ptr_offsets.get(spec_idx as usize)
            else {
                return;
            };
            if has_index && elem_bytes != 0 {
                // Compute signed 64-bit byte delta into `SCRATCH2` before touching `SCRATCH0`/`SCRATCH1`.
                read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH2);
                push_inst(code, enc_sxtw_x(SCRATCH2, SCRATCH2));
                if elem_bytes != 1 {
                    emit_load_imm_w(code, SCRATCH0, elem_bytes as i32);
                    push_inst(code, enc_madd_x(SCRATCH2, SCRATCH2, SCRATCH0, 31));
                }
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, src_ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
            emit_add_signed_i64(code, SCRATCH1, SCRATCH0, static_bytes as i64);
            if has_index && elem_bytes != 0 {
                push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 0));
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        MirPtrOp::LoadFromPtrBytes {
            dst,
            ptr_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let (rd, spill_slot) = match plan.loc_of(dst) {
                RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                RegLocation::Spill(s) => (SCRATCH2, Some(s)),
            };
            if width_bytes == 0 {
                push_inst(code, enc_movz_w(rd, 0, 0));
            } else {
                let (base_x, uoff) = emit_load_ptr_plus_uoff(
                    code,
                    agg_word_base,
                    ptr_slot,
                    byte_offset,
                    width_bytes as u32,
                );
                emit_gp_load_sized(code, rd, base_x, uoff, width_bytes, signed);
            }
            if let Some(s) = spill_slot {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }
        MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            if width_bytes != 0 {
                let mut rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH2);
                if width_bytes == 8 && !plan.is_wide_vreg(src) {
                    push_inst(code, enc_uxtw_x(SCRATCH2, rs));
                    rs = SCRATCH2;
                }
                let (base_x, uoff) = emit_load_ptr_plus_uoff(
                    code,
                    agg_word_base,
                    ptr_slot,
                    byte_offset,
                    width_bytes as u32,
                );
                emit_gp_store_sized(code, rs, base_x, uoff, width_bytes);
            }
        }
        MirPtrOp::LoadFloatFromPtr {
            dst,
            ptr_slot,
            byte_offset,
            is_f64,
        } => {
            let align = if is_f64 { 8 } else { 4 };
            let (base_x, uoff) =
                emit_load_ptr_plus_uoff(code, agg_word_base, ptr_slot, byte_offset, align);
            let dst_d = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => fp::fp_phys_reg(idx),
                RegLocation::Spill(_) => fp::D_SCRATCH0,
            };
            let inst = if is_f64 {
                fp::enc_ldr_d_uoff(dst_d, base_x, uoff)
            } else {
                fp::enc_ldr_s_uoff(dst_d, base_x, uoff)
            };
            push_inst(code, inst);
            if let RegLocation::Spill(s) = plan.fp_loc_of(dst) {
                fp::emit_str_d_sp(code, dst_d, fp_spill_slot8_base + s as usize);
            }
        }
        MirPtrOp::StoreFloatToPtr {
            ptr_slot,
            byte_offset,
            src,
            is_f64,
        } => {
            let rs_d = fp::read_fp_vreg(code, plan, fp_spill_slot8_base, src, fp::D_SCRATCH0);
            let align = if is_f64 { 8 } else { 4 };
            let (base_x, uoff) =
                emit_load_ptr_plus_uoff(code, agg_word_base, ptr_slot, byte_offset, align);
            let inst = if is_f64 {
                fp::enc_str_d_uoff(rs_d, base_x, uoff)
            } else {
                fp::enc_str_s_uoff(rs_d, base_x, uoff)
            };
            push_inst(code, inst);
        }
        MirPtrOp::StackLoadBytes {
            dst,
            base_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let (rd, spill_slot) = match plan.loc_of(dst) {
                RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                RegLocation::Spill(s) => (SCRATCH2, Some(s)),
            };
            if width_bytes == 0 {
                push_inst(code, enc_movz_w(rd, 0, 0));
            } else {
                let (base_x, uoff) = resolve_stack_byte_base(
                    code,
                    agg_word_base,
                    base_slot,
                    byte_offset,
                    width_bytes as u32,
                );
                emit_gp_load_sized(code, rd, base_x, uoff, width_bytes, signed);
            }
            if let Some(s) = spill_slot {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }
        MirPtrOp::StackStoreBytes {
            base_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            if width_bytes != 0 {
                let mut rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH2);
                if width_bytes == 8 && !plan.is_wide_vreg(src) {
                    push_inst(code, enc_uxtw_x(SCRATCH2, rs));
                    rs = SCRATCH2;
                }
                let (base_x, uoff) = resolve_stack_byte_base(
                    code,
                    agg_word_base,
                    base_slot,
                    byte_offset,
                    width_bytes as u32,
                );
                emit_gp_store_sized(code, rs, base_x, uoff, width_bytes);
            }
        }
        MirPtrOp::PtrFromInt {
            dst_ptr_slot,
            addr_reg,
        } => {
            let mut rs = read_vreg_64(code, plan, pool, spill_word_base, addr_reg, SCRATCH2);
            if !plan.is_wide_vreg(addr_reg) {
                push_inst(code, enc_uxtw_x(SCRATCH2, rs));
                rs = SCRATCH2;
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
            push_inst(code, enc_str_x_uoff(rs, SCRATCH0, 0));
        }
        MirPtrOp::PtrToInt { dst, ptr_slot } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH2, SCRATCH0, 0));
            write_vreg_from_64(code, plan, pool, spill_word_base, dst, SCRATCH2);
        }
        MirPtrOp::CopyPtrSlot {
            dst_ptr_slot,
            src_ptr_slot,
        } => {
            if dst_ptr_slot != src_ptr_slot {
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, src_ptr_slot);
                push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
                push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
            }
        }
        _ => unreachable!("legacy MirPtrOp dispatched in mod.rs"),
    }
}

#[inline(always)]
const fn enc_byte_idx(is_load: bool, is_pre: bool, rt: u8, rn: u8, simm9: i16) -> u32 {
    let opc = if is_load { 1u32 } else { 0u32 };
    let mode = if is_pre { 3u32 } else { 1u32 };
    0x3800_0000
        | (opc << 22)
        | (((simm9 as u32) & 0x1FF) << 12)
        | (mode << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_subs_x_imm12(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xF100_0000
        | (((imm12 as u32) & 0x0FFF) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_lsr_x_imm(rd: u8, rn: u8, shift: u8) -> u32 {
    0xD340_FC00
        | (((shift as u32) & 0x3F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_clz(is_64: bool, rd: u8, rn: u8) -> u32 {
    (if is_64 { 0xDAC0_1000 } else { 0x5AC0_1000 })
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_rbit(is_64: bool, rd: u8, rn: u8) -> u32 {
    (if is_64 { 0xDAC0_0000 } else { 0x5AC0_0000 })
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_rev(is_64: bool, rd: u8, rn: u8) -> u32 {
    (if is_64 { 0xDAC0_0C00 } else { 0x5AC0_0800 })
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_rorv(is_64: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    (if is_64 { 0x9AC0_2C00 } else { 0x1AC0_2C00 })
        | (((rm as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline]
fn read_src64_into(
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
                push_inst(code, enc_mov_x(dst_phys, pr));
            }
        }
        RegLocation::Spill(s) => {
            if plan.is_wide_vreg(vreg) {
                emit_ldr_sp_x(code, dst_phys, spill_slot8_offset(spill_word_base, s));
            } else {
                emit_ldr_sp_word(code, dst_phys, spill_word_offset(plan, spill_word_base, s));
            }
        }
    }
}

#[inline]
fn write_dst64_from(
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
            if pr != src_phys {
                push_inst(code, enc_mov_x(pr, src_phys));
            }
        }
        RegLocation::Spill(s) => {
            if plan.is_wide_vreg(dst_vreg) || plan.has_64bit_vreg {
                emit_str_sp_x(code, src_phys, spill_slot8_offset(spill_word_base, s));
            } else {
                emit_str_sp_word(code, src_phys, spill_word_offset(plan, spill_word_base, s));
            }
        }
    }
}

#[inline]
fn patch_b_cond(code: &mut [u8], off: usize, cond: u8, target: usize) {
    let rel = (target as isize - off as isize) as i32;
    code[off..off + 4].copy_from_slice(&enc_b_cond(cond, rel).to_le_bytes());
}

#[inline]
fn patch_cbz_x(code: &mut [u8], off: usize, rt: u8, target: usize) {
    let rel = (target as isize - off as isize) as i32;
    code[off..off + 4].copy_from_slice(&enc_cbz_x(rt, rel).to_le_bytes());
}

#[inline]
fn patch_b(code: &mut [u8], off: usize, target: usize) {
    let rel = (target as isize - off as isize) as i32;
    code[off..off + 4].copy_from_slice(&enc_b(rel).to_le_bytes());
}

#[inline]
fn emit_total_bytes_x8(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    count_reg: u16,
    elem_bytes: u32,
) -> usize {
    read_vreg_into_64(code, plan, pool, spill_word_base, count_reg, SCRATCH2);
    let cbz_off = code.len();
    push_inst(code, enc_cbz_x(SCRATCH2, 0));
    if elem_bytes > 1 {
        emit_load_imm_w(code, SCRATCH0, elem_bytes as i32);
        push_inst(code, enc_mul_x(SCRATCH2, SCRATCH2, SCRATCH0));
    }
    cbz_off
}

#[allow(clippy::too_many_arguments)]
fn emit_mem_copy(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    dst_ptr_slot: u16,
    src_ptr_slot: u16,
    count_reg: u16,
    elem_bytes: u32,
    nonoverlapping: bool,
) {
    if elem_bytes == 0 {
        return;
    }
    let cbz_done_off =
        emit_total_bytes_x8(code, plan, pool, spill_word_base, count_reg, elem_bytes);

    emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
    push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0)); // x16 = dst
    emit_agg_addr_x(code, SCRATCH1, agg_word_base, src_ptr_slot);
    push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH1, 0)); // x17 = src

    let beq_done_off = if !nonoverlapping {
        push_inst(code, enc_cmp_x_reg(SCRATCH0, SCRATCH1));
        let off = code.len();
        push_inst(code, enc_b_cond(0x0, 0)); // b.eq .done
        Some(off)
    } else {
        None
    };

    // Preserve x9 across the copy loop (after loading sp-relative agg slots).
    emit_sp_sub(code, 16);
    emit_str_sp_x(code, 9, 0);

    if nonoverlapping {
        let fwd_loop = code.len();
        push_inst(code, enc_byte_idx(true, false, 9, SCRATCH1, 1));
        push_inst(code, enc_byte_idx(false, false, 9, SCRATCH0, 1));
        push_inst(code, enc_subs_x_imm12(SCRATCH2, SCRATCH2, 1));
        let rel = (fwd_loop as isize - code.len() as isize) as i32;
        push_inst(code, enc_b_cond(0x1, rel));
    } else {
        let blo_fwd_off = code.len();
        push_inst(code, enc_b_cond(0x3, 0)); // b.lo .fwd_loop (dst < src)

        // Backward copy (`dst > src`).
        push_inst(code, enc_add_x_reg(SCRATCH0, SCRATCH0, SCRATCH2));
        push_inst(code, enc_add_x_reg(SCRATCH1, SCRATCH1, SCRATCH2));
        let bwd_loop = code.len();
        push_inst(code, enc_byte_idx(true, true, 9, SCRATCH1, -1));
        push_inst(code, enc_byte_idx(false, true, 9, SCRATCH0, -1));
        push_inst(code, enc_subs_x_imm12(SCRATCH2, SCRATCH2, 1));
        let bwd_rel = (bwd_loop as isize - code.len() as isize) as i32;
        push_inst(code, enc_b_cond(0x1, bwd_rel));
        let b_restore_off = code.len();
        push_inst(code, enc_b(0));

        let fwd_loop = code.len();
        patch_b_cond(code, blo_fwd_off, 0x3, fwd_loop);
        push_inst(code, enc_byte_idx(true, false, 9, SCRATCH1, 1));
        push_inst(code, enc_byte_idx(false, false, 9, SCRATCH0, 1));
        push_inst(code, enc_subs_x_imm12(SCRATCH2, SCRATCH2, 1));
        let fwd_rel = (fwd_loop as isize - code.len() as isize) as i32;
        push_inst(code, enc_b_cond(0x1, fwd_rel));

        let restore_pos = code.len();
        patch_b(code, b_restore_off, restore_pos);
    }

    emit_ldr_sp_x(code, 9, 0);
    emit_sp_add(code, 16);

    let done_pos = code.len();
    patch_cbz_x(code, cbz_done_off, SCRATCH2, done_pos);
    if let Some(off) = beq_done_off {
        patch_b_cond(code, off, 0x0, done_pos);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_mem_write_bytes(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    dst_ptr_slot: u16,
    byte_reg: u16,
    count_reg: u16,
    elem_bytes: u32,
) {
    if elem_bytes == 0 {
        return;
    }
    let cbz_done_off =
        emit_total_bytes_x8(code, plan, pool, spill_word_base, count_reg, elem_bytes);

    read_vreg_into(code, plan, pool, spill_word_base, byte_reg, SCRATCH1);
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
    push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));

    let loop_off = code.len();
    push_inst(code, enc_byte_idx(false, false, SCRATCH1, SCRATCH0, 1));
    push_inst(code, enc_subs_x_imm12(SCRATCH2, SCRATCH2, 1));
    let rel = (loop_off as isize - code.len() as isize) as i32;
    push_inst(code, enc_b_cond(0x1, rel));

    let done_pos = code.len();
    patch_cbz_x(code, cbz_done_off, SCRATCH2, done_pos);
}

fn emit_ctpop_swar(code: &mut Vec<u8>, is_64: bool) {
    if is_64 {
        push_inst(code, enc_lsr_x_imm(SCRATCH2, SCRATCH0, 1));
        emit_load_imm_x(code, SCRATCH1, 0x5555_5555_5555_5555u64 as i64);
        push_inst(code, enc_and_x(SCRATCH2, SCRATCH2, SCRATCH1));
        push_inst(code, enc_sub_x_reg(SCRATCH0, SCRATCH0, SCRATCH2));

        emit_load_imm_x(code, SCRATCH1, 0x3333_3333_3333_3333u64 as i64);
        push_inst(code, enc_lsr_x_imm(SCRATCH2, SCRATCH0, 2));
        push_inst(code, enc_and_x(SCRATCH0, SCRATCH0, SCRATCH1));
        push_inst(code, enc_and_x(SCRATCH2, SCRATCH2, SCRATCH1));
        push_inst(code, enc_add_x_reg(SCRATCH0, SCRATCH0, SCRATCH2));

        push_inst(code, enc_lsr_x_imm(SCRATCH2, SCRATCH0, 4));
        push_inst(code, enc_add_x_reg(SCRATCH0, SCRATCH0, SCRATCH2));
        emit_load_imm_x(code, SCRATCH1, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64);
        push_inst(code, enc_and_x(SCRATCH0, SCRATCH0, SCRATCH1));

        emit_load_imm_x(code, SCRATCH1, 0x0101_0101_0101_0101u64 as i64);
        push_inst(code, enc_mul_x(SCRATCH0, SCRATCH0, SCRATCH1));
        push_inst(code, enc_lsr_x_imm(SCRATCH0, SCRATCH0, 56));
    } else {
        push_inst(code, enc_ubfm_w(SCRATCH2, SCRATCH0, 1, 31));
        emit_load_imm_w(code, SCRATCH1, 0x5555_5555);
        push_inst(code, enc_and_w(SCRATCH2, SCRATCH2, SCRATCH1));
        push_inst(code, enc_sub_w_reg(SCRATCH0, SCRATCH0, SCRATCH2));

        emit_load_imm_w(code, SCRATCH1, 0x3333_3333);
        push_inst(code, enc_ubfm_w(SCRATCH2, SCRATCH0, 2, 31));
        push_inst(code, enc_and_w(SCRATCH0, SCRATCH0, SCRATCH1));
        push_inst(code, enc_and_w(SCRATCH2, SCRATCH2, SCRATCH1));
        push_inst(code, enc_add_w_reg(SCRATCH0, SCRATCH0, SCRATCH2));

        push_inst(code, enc_ubfm_w(SCRATCH2, SCRATCH0, 4, 31));
        push_inst(code, enc_add_w_reg(SCRATCH0, SCRATCH0, SCRATCH2));
        emit_load_imm_w(code, SCRATCH1, 0x0F0F_0F0F);
        push_inst(code, enc_and_w(SCRATCH0, SCRATCH0, SCRATCH1));

        emit_load_imm_w(code, SCRATCH1, 0x0101_0101);
        push_inst(code, enc_mul_w(SCRATCH0, SCRATCH0, SCRATCH1));
        push_inst(code, enc_ubfm_w(SCRATCH0, SCRATCH0, 24, 31));
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_bit_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    op: BitIntrinsicKind,
    is_64: bool,
    dst: u16,
    src: u16,
    shift_reg: u16,
) {
    if is_64 {
        read_src64_into(code, plan, pool, spill_word_base, src, SCRATCH0);
    } else {
        read_vreg_into(code, plan, pool, spill_word_base, src, SCRATCH0);
    }

    match op {
        BitIntrinsicKind::Ctlz => {
            push_inst(code, enc_clz(is_64, SCRATCH0, SCRATCH0));
            write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        BitIntrinsicKind::Cttz => {
            push_inst(code, enc_rbit(is_64, SCRATCH0, SCRATCH0));
            push_inst(code, enc_clz(is_64, SCRATCH0, SCRATCH0));
            write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        BitIntrinsicKind::Ctpop => {
            emit_ctpop_swar(code, is_64);
            write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        BitIntrinsicKind::Bswap => {
            push_inst(code, enc_rev(is_64, SCRATCH0, SCRATCH0));
            if is_64 {
                write_dst64_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            } else {
                write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            }
        }
        BitIntrinsicKind::Rol | BitIntrinsicKind::Ror => {
            read_vreg_into(code, plan, pool, spill_word_base, shift_reg, SCRATCH1);
            let sh_reg = if matches!(op, BitIntrinsicKind::Rol) {
                push_inst(code, enc_sub_w_reg(SCRATCH2, 31, SCRATCH1));
                SCRATCH2
            } else {
                SCRATCH1
            };
            push_inst(code, enc_rorv(is_64, SCRATCH0, SCRATCH0, sh_reg));
            if is_64 {
                write_dst64_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            } else {
                write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            }
        }
    }
}

/// Emits AArch64 machine code for `MirInst::Intrinsic(op)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_intrinsic_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    op: MirIntrinsicOp,
) {
    match op {
        MirIntrinsicOp::MemCopy {
            dst_ptr_slot,
            src_ptr_slot,
            count_reg,
            elem_bytes,
            nonoverlapping,
        } => {
            emit_mem_copy(
                code,
                plan,
                pool,
                spill_word_base,
                agg_word_base,
                dst_ptr_slot,
                src_ptr_slot,
                count_reg,
                elem_bytes,
                nonoverlapping,
            );
        }
        MirIntrinsicOp::MemWriteBytes {
            dst_ptr_slot,
            byte_reg,
            count_reg,
            elem_bytes,
        } => {
            emit_mem_write_bytes(
                code,
                plan,
                pool,
                spill_word_base,
                agg_word_base,
                dst_ptr_slot,
                byte_reg,
                count_reg,
                elem_bytes,
            );
        }
        MirIntrinsicOp::BitOp {
            op,
            is_64,
            dst,
            src,
            shift_reg,
        } => {
            emit_bit_op(
                code,
                plan,
                pool,
                spill_word_base,
                op,
                is_64,
                dst,
                src,
                shift_reg,
            );
        }
        MirIntrinsicOp::BlackBox { dst, src, is_64 } => {
            if dst == src {
                return;
            }
            if is_64 {
                read_src64_into(code, plan, pool, spill_word_base, src, SCRATCH0);
                write_dst64_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            } else {
                read_vreg_into(code, plan, pool, spill_word_base, src, SCRATCH0);
                write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
            }
        }
        MirIntrinsicOp::Abort => {
            emit_load_imm_w(code, 0, 0);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeAssertFail,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
            push_inst(code, 0xD420_0000); // brk #0 safe halt
        }
    }
}

#[cfg(test)]
mod a5_tests {
    use super::super::{emit_object, Arm64VerifierVm};
    use crate::core::{BinaryOp, SymbolId};
    use crate::isa::RelocTarget;
    use crate::mir::{
        BitIntrinsicKind, MirFunction, MirInst, MirIntrinsicOp, MirOptStats, MirPtrOp,
    };

    fn make_fn(agg_slots: usize, insts: Vec<MirInst>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "a64_intrinsics_test".to_string(),
            agg_slots,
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
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
        }
    }

    #[test]
    fn test_a64_intrinsics_all_bitops_32_and_64_in_verifier_vm() {
        // Test all 6 bit ops in both 32-bit and 64-bit modes, including 0 edge cases and BlackBox.
        let val64: u64 = 0x0123_4567_89AB_CDEF;
        let val32: u32 = 0x00F0_1200;
        let shift: u32 = 9;
        let insts = vec![
            MirInst::LoadImm64 {
                dst: 0,
                lo: val64 as u32,
                hi: (val64 >> 32) as u32,
            },
            MirInst::LoadImm64 { dst: 1, lo: 0, hi: 0 },
            MirInst::LoadImm {
                dst: 2,
                imm: val32 as i32,
            },
            MirInst::LoadImm { dst: 3, imm: 0 },
            MirInst::LoadImm {
                dst: 4,
                imm: shift as i32,
            },
            // 32-bit ops
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctlz,
                is_64: false,
                dst: 10,
                src: 2,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctlz,
                is_64: false,
                dst: 11,
                src: 3,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Cttz,
                is_64: false,
                dst: 12,
                src: 2,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Cttz,
                is_64: false,
                dst: 13,
                src: 3,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctpop,
                is_64: false,
                dst: 14,
                src: 2,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Bswap,
                is_64: false,
                dst: 15,
                src: 2,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Rol,
                is_64: false,
                dst: 16,
                src: 2,
                shift_reg: 4,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ror,
                is_64: false,
                dst: 17,
                src: 2,
                shift_reg: 4,
            }),
            // 64-bit ops
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctlz,
                is_64: true,
                dst: 20,
                src: 0,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctlz,
                is_64: true,
                dst: 21,
                src: 1,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Cttz,
                is_64: true,
                dst: 22,
                src: 0,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Cttz,
                is_64: true,
                dst: 23,
                src: 1,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctpop,
                is_64: true,
                dst: 24,
                src: 0,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Bswap,
                is_64: true,
                dst: 25,
                src: 0,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Rol,
                is_64: true,
                dst: 26,
                src: 0,
                shift_reg: 4,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ror,
                is_64: true,
                dst: 27,
                src: 0,
                shift_reg: 4,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                dst: 28,
                src: 25,
                is_64: true,
            }),
            // Verify all expected values by accumulating a pass bitmask or checking equality.
            MirInst::LoadImm {
                dst: 30,
                imm: val32.leading_zeros() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 31,
                lhs: 10,
                rhs: 30,
            },
            MirInst::LoadImm { dst: 30, imm: 32 },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 11,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val32.trailing_zeros() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 12,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm { dst: 30, imm: 32 },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 13,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val32.count_ones() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 14,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val32.swap_bytes() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 15,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val32.rotate_left(shift) as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 16,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val32.rotate_right(shift) as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 17,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            // 64-bit checks
            MirInst::LoadImm {
                dst: 30,
                imm: val64.leading_zeros() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 20,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm { dst: 30, imm: 64 },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 21,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val64.trailing_zeros() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 22,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm { dst: 30, imm: 64 },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 23,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm {
                dst: 30,
                imm: val64.count_ones() as i32,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 24,
                rhs: 30,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm64 {
                dst: 33,
                lo: val64.swap_bytes() as u32,
                hi: (val64.swap_bytes() >> 32) as u32,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 28,
                rhs: 33,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm64 {
                dst: 33,
                lo: val64.rotate_left(shift) as u32,
                hi: (val64.rotate_left(shift) >> 32) as u32,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 26,
                rhs: 33,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::LoadImm64 {
                dst: 33,
                lo: val64.rotate_right(shift) as u32,
                hi: (val64.rotate_right(shift) >> 32) as u32,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 32,
                lhs: 27,
                rhs: 33,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 31,
                lhs: 31,
                rhs: 32,
            },
            MirInst::Ret { src: 31 },
        ];

        for o2 in [false, true] {
            let obj = emit_object(&make_fn(0, insts.clone()), o2);
            let res = Arm64VerifierVm::execute_at(&obj.code, 0, 0, 0).unwrap();
            assert_eq!(res, 1, "bitops mismatch on AArch64 (o2={})", o2);
        }
    }

    #[test]
    fn test_a64_intrinsics_mem_write_and_overlapping_mem_copy_in_verifier_vm() {
        // Stack layout:
        // slot 0..2: ptr_buf (base_slot=8)
        // slot 2..4: ptr_dst_fwd (base_slot=12)
        // slot 4..6: ptr_overlap_dst (base_slot=8 + 2 bytes offset)
        // slot 8..16: 32-byte buffer
        let mut ptr_offsets = Vec::new();
        ptr_offsets.push(crate::mir::MirPtrOffsetSpec {
            dst_ptr_slot: 4,
            src_ptr_slot: 0,
            static_bytes: 2,
            elem_bytes: 1,
        });
        let mut mf = make_fn(
            16,
            vec![
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 0,
                    base_slot: 8,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 2,
                    base_slot: 12,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::PtrOp(MirPtrOp::OffsetBytes {
                    spec_idx: 0,
                    index_reg: 0,
                    has_index: false,
                }),
                // Fill 8 bytes at buf[0..8] with 0xAA.
                MirInst::LoadImm { dst: 0, imm: 8 },
                MirInst::LoadImm { dst: 1, imm: 0xAA },
                MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                    dst_ptr_slot: 0,
                    byte_reg: 1,
                    count_reg: 0,
                    elem_bytes: 1,
                }),
                // Write distinct header 0x11223344 at buf[0..4].
                MirInst::LoadImm {
                    dst: 2,
                    imm: 0x4433_2211,
                },
                MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                    ptr_slot: 0,
                    byte_offset: 0,
                    src: 2,
                    width_bytes: 4,
                }),
                // Overlapping backward MemCopy: buf[2..6] <- buf[0..4] (dst > src!).
                MirInst::LoadImm { dst: 3, imm: 4 },
                MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                    dst_ptr_slot: 4,
                    src_ptr_slot: 0,
                    count_reg: 3,
                    elem_bytes: 1,
                    nonoverlapping: false,
                }),
                // Non-overlapping forward MemCopy: dst_fwd[0..8] <- buf[0..8].
                MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                    dst_ptr_slot: 2,
                    src_ptr_slot: 0,
                    count_reg: 0,
                    elem_bytes: 1,
                    nonoverlapping: true,
                }),
                // Read dst_fwd[2..6] (must equal 0x44332211, not corrupted by overlap)
                // and dst_fwd[6..8] (must equal 0xAAAA).
                MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                    dst: 4,
                    ptr_slot: 2,
                    byte_offset: 2,
                    width_bytes: 4,
                    signed: false,
                }),
                MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                    dst: 5,
                    ptr_slot: 2,
                    byte_offset: 6,
                    width_bytes: 2,
                    signed: false,
                }),
                MirInst::LoadImm {
                    dst: 6,
                    imm: 0x4433_2211,
                },
                MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst: 7,
                    lhs: 4,
                    rhs: 6,
                },
                MirInst::LoadImm {
                    dst: 6,
                    imm: 0xAAAA,
                },
                MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst: 8,
                    lhs: 5,
                    rhs: 6,
                },
                MirInst::BinOp {
                    op: BinaryOp::BitAnd,
                    dst: 9,
                    lhs: 7,
                    rhs: 8,
                },
                MirInst::Ret { src: 9 },
            ],
        );
        mf.ptr_offsets = ptr_offsets;

        for o2 in [false, true] {
            let obj = emit_object(&mf, o2);
            let res = Arm64VerifierVm::execute_at(&obj.code, 0, 0, 0).unwrap();
            assert_eq!(res, 1, "mem ops mismatch on AArch64 (o2={})", o2);
        }

        let abort_obj = emit_object(&make_fn(0, vec![MirInst::Intrinsic(MirIntrinsicOp::Abort)]), true);
        assert_eq!(abort_obj.relocs.len(), 1);
        assert_eq!(abort_obj.relocs[0].target, RelocTarget::RuntimeAssertFail);
        assert!(abort_obj.code.chunks_exact(4).any(|c| c == 0xD420_0000u32.to_le_bytes()));
    }
}
