//! AArch64 `MirVecOp` lowering against stack-allocated `{ ptr, len, cap }` descriptors.

use super::super::enc::{
    emit_agg_addr_x, emit_ldr_sp_word, emit_ldr_sp_x, emit_load_imm_w, emit_sp_add, emit_sp_sub,
    emit_str_sp_word, emit_str_sp_x, enc_add_w_imm12, enc_add_x_lsl, enc_adr_x, enc_b,
    enc_b_cond, enc_bl, enc_cbz_w, enc_cmp_w_reg, enc_ldr_w_uoff, enc_ldrb_w_uoff,
    enc_lsr_x_32, enc_movz_w, enc_mul_w, enc_orr_x_lsl32, enc_str_w_uoff, enc_strb_w_uoff,
    enc_sub_w_imm12, push_inst, read_vreg_into, write_vreg_from, SCRATCH0, SCRATCH1, SCRATCH2,
};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::MirVecOp;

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
pub(in super::super) fn emit_vec_op(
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
