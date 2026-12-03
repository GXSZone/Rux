//! Native ARMv8.0 LL/SC & acquire/release atomic instruction encoding for `isa::aarch64`.

use super::super::enc::{
    emit_agg_addr_x, emit_str_sp_word, emit_str_sp_x, enc_add_w_reg, enc_add_x_reg, enc_and_w,
    enc_and_x, enc_b, enc_b_cond, enc_cbnz_w, enc_cmp_w_reg, enc_cmp_x_reg, enc_eor_w, enc_eor_x,
    enc_ldr_w_uoff, enc_ldr_x_uoff, enc_ldrb_w_uoff, enc_mov_x, enc_movz_w, enc_orr_w, enc_orr_x,
    enc_str_w_uoff, enc_str_x_uoff, enc_strb_w_uoff, enc_sub_w_reg, enc_sub_x_reg, enc_ubfm_w,
    phys_of, push_inst, read_vreg_64, read_vreg_into_64, spill_slot8_offset, spill_word_offset,
    write_vreg_from_64, SCRATCH0, SCRATCH1, SCRATCH2,
};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp};

const TMP_OLD: u8 = 26;
const TMP_VAL: u8 = 27;

#[inline(always)]
const fn size_bits(width_bytes: u8) -> u32 {
    match width_bytes {
        1 => 0,
        4 => 2,
        8 => 3,
        _ => panic!("unsupported atomic width_bytes"),
    }
}

#[inline(always)]
const fn enc_ldar(width_bytes: u8, rt: u8, rn: u8) -> u32 {
    (size_bits(width_bytes) << 30) | 0x08DF_FC00 | (((rn as u32) & 0x1F) << 5) | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_stlr(width_bytes: u8, rt: u8, rn: u8) -> u32 {
    (size_bits(width_bytes) << 30) | 0x089F_FC00 | (((rn as u32) & 0x1F) << 5) | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_ldxr(width_bytes: u8, acquire: bool, rt: u8, rn: u8) -> u32 {
    let o0 = if acquire { 0x0000_8000 } else { 0 };
    (size_bits(width_bytes) << 30)
        | 0x085F_7C00
        | o0
        | (((rn as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
const fn enc_stxr(width_bytes: u8, release: bool, rs: u8, rt: u8, rn: u8) -> u32 {
    let o0 = if release { 0x0000_8000 } else { 0 };
    (size_bits(width_bytes) << 30)
        | 0x0800_7C00
        | o0
        | (((rs as u32) & 0x1F) << 16)
        | (((rn as u32) & 0x1F) << 5)
        | ((rt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_dmb_ish() -> u32 {
    0xD503_3BBF
}

#[inline(always)]
pub(super) const fn enc_dmb_ishld() -> u32 {
    0xD503_39BF
}

#[inline]
fn needs_acquire(ord: AtomicOrdering) -> bool {
    matches!(
        ord,
        AtomicOrdering::Acquire | AtomicOrdering::AcqRel | AtomicOrdering::SeqCst
    )
}

#[inline]
fn needs_release(ord: AtomicOrdering) -> bool {
    matches!(
        ord,
        AtomicOrdering::Release | AtomicOrdering::AcqRel | AtomicOrdering::SeqCst
    )
}

/// Emits ARMv8.0 LL/SC and barrier sequences for `MirAtomicOp` (`width_bytes` in `{1, 4, 8}`).
pub(in super::super) fn emit_atomic_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    aop: MirAtomicOp,
) {
    match aop {
        MirAtomicOp::Load {
            dst,
            ptr_slot,
            width_bytes,
            ordering,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
            let (rd, spill_slot) = match plan.loc_of(dst) {
                RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                RegLocation::Spill(s) => (SCRATCH2, Some(s)),
            };
            if ordering == AtomicOrdering::Relaxed {
                let inst = match width_bytes {
                    1 => enc_ldrb_w_uoff(rd, SCRATCH0, 0),
                    4 => enc_ldr_w_uoff(rd, SCRATCH0, 0),
                    8 => enc_ldr_x_uoff(rd, SCRATCH0, 0),
                    _ => unreachable!("unsupported atomic width: {}", width_bytes),
                };
                push_inst(code, inst);
            } else {
                push_inst(code, enc_ldar(width_bytes, rd, SCRATCH0));
            }
            if let Some(s) = spill_slot {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
                }
            }
        }

        MirAtomicOp::Store {
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            let rs = read_vreg_64(code, plan, pool, spill_word_base, val_reg, SCRATCH2);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
            if ordering == AtomicOrdering::Relaxed {
                let inst = match width_bytes {
                    1 => enc_strb_w_uoff(rs, SCRATCH0, 0),
                    4 => enc_str_w_uoff(rs, SCRATCH0, 0),
                    8 => enc_str_x_uoff(rs, SCRATCH0, 0),
                    _ => unreachable!("unsupported atomic width: {}", width_bytes),
                };
                push_inst(code, inst);
            } else {
                push_inst(code, enc_stlr(width_bytes, rs, SCRATCH0));
            }
        }

        MirAtomicOp::Swap {
            dst,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            let rs = read_vreg_64(code, plan, pool, spill_word_base, val_reg, SCRATCH2);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
            let acq = needs_acquire(ordering);
            let rel = needs_release(ordering);

            let loop_off = code.len();
            push_inst(code, enc_ldxr(width_bytes, acq, TMP_OLD, SCRATCH0));
            push_inst(code, enc_stxr(width_bytes, rel, SCRATCH1, rs, SCRATCH0));
            let cbnz_off = code.len();
            push_inst(
                code,
                enc_cbnz_w(SCRATCH1, (loop_off as isize - cbnz_off as isize) as i32),
            );

            push_inst(code, enc_mov_x(SCRATCH2, TMP_OLD));
            write_vreg_from_64(code, plan, pool, spill_word_base, dst, SCRATCH2);
        }

        MirAtomicOp::Rmw {
            op,
            dst_old,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            let rs = read_vreg_64(code, plan, pool, spill_word_base, val_reg, SCRATCH2);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));
            let acq = needs_acquire(ordering);
            let rel = needs_release(ordering);

            let loop_off = code.len();
            push_inst(code, enc_ldxr(width_bytes, acq, TMP_OLD, SCRATCH0));
            let alu_inst = if width_bytes == 8 {
                match op {
                    AtomicRmwOp::Add => enc_add_x_reg(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Sub => enc_sub_x_reg(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::And => enc_and_x(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Or => enc_orr_x(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Xor => enc_eor_x(TMP_VAL, TMP_OLD, rs),
                }
            } else {
                match op {
                    AtomicRmwOp::Add => enc_add_w_reg(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Sub => enc_sub_w_reg(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::And => enc_and_w(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Or => enc_orr_w(TMP_VAL, TMP_OLD, rs),
                    AtomicRmwOp::Xor => enc_eor_w(TMP_VAL, TMP_OLD, rs),
                }
            };
            push_inst(code, alu_inst);
            push_inst(
                code,
                enc_stxr(width_bytes, rel, SCRATCH1, TMP_VAL, SCRATCH0),
            );
            let cbnz_off = code.len();
            push_inst(
                code,
                enc_cbnz_w(SCRATCH1, (loop_off as isize - cbnz_off as isize) as i32),
            );

            push_inst(code, enc_mov_x(SCRATCH2, TMP_OLD));
            write_vreg_from_64(code, plan, pool, spill_word_base, dst_old, SCRATCH2);
        }

        MirAtomicOp::Cas {
            dst_old,
            dst_ok,
            ptr_slot,
            expected_reg,
            new_reg,
            width_bytes,
            ord_pair,
        } => {
            let (success_ord, failure_ord) = MirAtomicOp::unpack_cas_ord(ord_pair);
            read_vreg_into_64(code, plan, pool, spill_word_base, expected_reg, TMP_VAL);
            if width_bytes == 1 {
                push_inst(code, enc_ubfm_w(TMP_VAL, TMP_VAL, 0, 7));
            }
            let rnew = read_vreg_64(code, plan, pool, spill_word_base, new_reg, SCRATCH2);
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH0, SCRATCH0, 0));

            let acq = needs_acquire(success_ord) || needs_acquire(failure_ord);
            let rel = needs_release(success_ord);

            let loop_off = code.len();
            push_inst(code, enc_ldxr(width_bytes, acq, TMP_OLD, SCRATCH0));
            if width_bytes == 8 {
                push_inst(code, enc_cmp_x_reg(TMP_OLD, TMP_VAL));
            } else {
                push_inst(code, enc_cmp_w_reg(TMP_OLD, TMP_VAL));
            }
            let b_ne_off = code.len();
            push_inst(code, enc_b_cond(0x1, 0)); // b.ne .fail
            push_inst(code, enc_stxr(width_bytes, rel, SCRATCH1, rnew, SCRATCH0));
            let cbnz_off = code.len();
            push_inst(
                code,
                enc_cbnz_w(SCRATCH1, (loop_off as isize - cbnz_off as isize) as i32),
            );
            push_inst(code, enc_movz_w(SCRATCH1, 1, 0));
            let b_done_off = code.len();
            push_inst(code, enc_b(0));

            let fail_off = code.len();
            code[b_ne_off..b_ne_off + 4]
                .copy_from_slice(&enc_b_cond(0x1, (fail_off - b_ne_off) as i32).to_le_bytes());
            push_inst(code, enc_movz_w(SCRATCH1, 0, 0));

            let done_off = code.len();
            code[b_done_off..b_done_off + 4]
                .copy_from_slice(&enc_b((done_off - b_done_off) as i32).to_le_bytes());

            push_inst(code, enc_mov_x(SCRATCH2, TMP_OLD));
            write_vreg_from_64(code, plan, pool, spill_word_base, dst_old, SCRATCH2);
            write_vreg_from_64(code, plan, pool, spill_word_base, dst_ok, SCRATCH1);
        }

        MirAtomicOp::Fence {
            ordering,
            compiler_only,
        } => {
            if !compiler_only {
                match ordering {
                    AtomicOrdering::Relaxed => {}
                    AtomicOrdering::Acquire => push_inst(code, enc_dmb_ishld()),
                    AtomicOrdering::Release | AtomicOrdering::AcqRel | AtomicOrdering::SeqCst => {
                        push_inst(code, enc_dmb_ish());
                    }
                }
            }
        }
    }
}
