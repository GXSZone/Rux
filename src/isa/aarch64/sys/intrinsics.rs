//! AArch64 `MirIntrinsicOp` lowering (memcopy, memset, bitops, black_box, abort).

use super::super::enc::{
    emit_agg_addr_x, emit_ldr_sp_word, emit_ldr_sp_x, emit_load_imm_w, emit_load_imm_x,
    emit_sp_add, emit_sp_sub, emit_str_sp_word, emit_str_sp_x, enc_add_w_reg, enc_add_x_reg,
    enc_and_w, enc_and_x, enc_b, enc_b_cond, enc_bl, enc_cbz_x, enc_cmp_x_reg, enc_ldr_x_uoff,
    enc_mov_x,
    enc_mul_w, enc_mul_x, enc_sub_w_reg, enc_sub_x_reg, enc_ubfm_w, phys_of, push_inst,
    read_vreg_into, read_vreg_into_64, spill_slot8_offset, spill_word_offset,
    write_vreg_from, SCRATCH0, SCRATCH1, SCRATCH2,
};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{BitIntrinsicKind, MirIntrinsicOp};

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
pub(in super::super) fn emit_intrinsic_op(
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
