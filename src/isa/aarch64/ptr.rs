//! Byte-accurate raw pointer and aggregate stack-slot lowering for `isa::aarch64`.

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, emit_load_imm_x, emit_str_sp_word,
    emit_str_sp_x, enc_add_x_lsl, enc_add_x_imm12, enc_ldr_w_uoff, enc_ldr_x_uoff,
    enc_ldrb_w_uoff, enc_ldrh_w_uoff, enc_ldrsb_w_uoff, enc_ldrsh_w_uoff, enc_madd_x,
    enc_movz_w, enc_str_w_uoff, enc_str_x_uoff, enc_strb_w_uoff, enc_strh_w_uoff,
    enc_sub_x_imm12, enc_sxtw_x, enc_uxtw_x, phys_of, push_inst, read_vreg_64,
    read_vreg_into, spill_slot8_offset, spill_word_offset, write_vreg_from_64, SCRATCH0,
    SCRATCH1, SCRATCH2,
};
use super::fp;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirPtrOffsetSpec, MirPtrOp};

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
