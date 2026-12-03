//! Indirect call, function-pointer address, and shared AAPCS64 call-marshaling helpers for `isa::aarch64`.

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, enc_add_x_lsl, enc_add_x_reg, enc_adr_x, enc_bl,
    enc_ldr_x_uoff, enc_str_w_uoff, enc_str_x_sp, enc_str_x_uoff, push_inst, read_vreg,
    read_vreg_64, read_vreg_into_64, write_vreg_from_64, SCRATCH0, SCRATCH1, SCRATCH2,
};
use super::fp::{
    enc_str_d_uoff, enc_str_s_uoff, read_fp_vreg, read_fp_vreg_into, write_fp_vreg_from,
    AapcsParamLoc, D_SCRATCH0,
};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{call_args_slice, CallArgEntry, MirInst};

/// Encodes `BLR Xn` (branch with link to register).
#[inline(always)]
pub(super) const fn enc_blr(rn: u8) -> u32 {
    0xD63F_0000 | (((rn as u32) & 0x1F) << 5)
}

/// Emits `MirInst::FnAddr`: `adr x8, #0; nop` (`RelocTarget::UserFnAddr`, patched by `StaticLinker`
/// with `adrp + add` fallback for offsets >= +/-1MB) and stores the 64-bit pointer into `dst_slot`.
pub(super) fn emit_fn_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    agg_word_base: usize,
    dst_slot: u16,
    fn_name: String,
) {
    let adr_off = code.len();
    push_inst(code, enc_adr_x(SCRATCH2, 0)); // adr x8, #0
    push_inst(code, 0xD503_201F); // nop (ADRP+ADD fallback slot)
    relocs.push(CodeReloc {
        call_offset: adr_off,
        target: RelocTarget::UserFnAddr { fn_name },
        addr_load_offset: Some(adr_off),
        aux_addr_load_offset: None,
    });
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_slot);
    push_inst(code, enc_str_x_uoff(SCRATCH2, SCRATCH0, 0));
}

/// Emits `MirInst::VTableAddr`: `adr x8, #0; nop` (`RelocTarget::VTableAddr`, patched by
/// `StaticLinker` with `adrp + add` fallback for offsets >= +/-1MB) and stores the 64-bit
/// vtable pointer into `agg_slots[dst_slot..dst_slot+2]`.
pub(super) fn emit_vtable_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    agg_word_base: usize,
    dst_slot: u16,
    vtable_idx: u32,
) {
    let adr_off = code.len();
    push_inst(code, enc_adr_x(SCRATCH2, 0)); // adr x8, #0
    push_inst(code, 0xD503_201F); // nop (ADRP+ADD fallback slot)
    relocs.push(CodeReloc {
        call_offset: adr_off,
        target: RelocTarget::VTableAddr { vtable_idx },
        addr_load_offset: Some(adr_off),
        aux_addr_load_offset: None,
    });
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_slot);
    push_inst(code, enc_str_x_uoff(SCRATCH2, SCRATCH0, 0));
}

/// Emits `MirInst::VTableLoadMethod`: loads `r_vt = [vtable_ptr_slot]` (`x9` when non-leaf,
/// `x17` when leaf to avoid clobbering `LEAF_POOL`), loads `x8 = [r_vt + 24 + method_slot * 8]`
/// (handling offsets > 32760 via `x16`), computes `add x8, x8, r_vt`, and stores the resolved
/// function pointer into `agg_slots[dst_fn_slot..dst_fn_slot+2]`.
pub(super) fn emit_vtable_load_method(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    agg_word_base: usize,
    dst_fn_slot: u16,
    vtable_ptr_slot: u16,
    method_slot: u16,
) {
    let vt_reg = if plan.has_calls { 9 } else { SCRATCH1 };
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, vtable_ptr_slot);
    push_inst(code, enc_ldr_x_uoff(vt_reg, SCRATCH0, 0));

    let byte_off = 24usize + (method_slot as usize) * 8;
    let slot8 = byte_off / 8;
    if slot8 < 4096 {
        push_inst(code, enc_ldr_x_uoff(SCRATCH2, vt_reg, slot8 as u16));
    } else {
        emit_load_imm_w(code, SCRATCH0, byte_off as i32);
        push_inst(code, enc_add_x_lsl(SCRATCH0, vt_reg, SCRATCH0, 0));
        push_inst(code, enc_ldr_x_uoff(SCRATCH2, SCRATCH0, 0));
    }

    push_inst(code, enc_add_x_reg(SCRATCH2, SCRATCH2, vt_reg));
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_fn_slot);
    push_inst(code, enc_str_x_uoff(SCRATCH2, SCRATCH0, 0));
}

enum CallTarget {
    Direct(String),
    Indirect { fn_ptr_slot: u16 },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_direct_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    callee_name: String,
    dst: u16,
    ret_flags: u8,
    call_args: &[CallArgEntry],
) {
    emit_call_common(
        code,
        relocs,
        plan,
        pool,
        fp_spill_slot8_base,
        spill_word_base,
        agg_word_base,
        CallTarget::Direct(callee_name),
        dst,
        ret_flags,
        call_args,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_indirect_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    fn_ptr_slot: u16,
    dst: u16,
    ret_flags: u8,
    call_args: &[CallArgEntry],
) {
    emit_call_common(
        code,
        relocs,
        plan,
        pool,
        fp_spill_slot8_base,
        spill_word_base,
        agg_word_base,
        CallTarget::Indirect { fn_ptr_slot },
        dst,
        ret_flags,
        call_args,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_call_common(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    target: CallTarget,
    dst: u16,
    ret_flags: u8,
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
                push_inst(code, enc_str_w_uoff(r, 31, (slot8 * 2) as u16));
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

    // 3. Emit direct `bl` or indirect `ldr x9, [fn_ptr_slot]; blr x9`.
    match target {
        CallTarget::Direct(callee_name) => {
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::UserFn(callee_name),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        CallTarget::Indirect { fn_ptr_slot } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, fn_ptr_slot);
            push_inst(code, enc_ldr_x_uoff(9, SCRATCH0, 0)); // ldr x9, [x16, #0]
            push_inst(code, enc_blr(9)); // blr x9
        }
    }

    let fp_ret = if (ret_flags & CallArgEntry::IS_FP) != 0 {
        Some((ret_flags & CallArgEntry::IS_WIDE64) != 0)
    } else {
        plan.vreg_float_kind(dst)
    };
    if let Some(is_f64) = fp_ret {
        write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, 0);
    } else {
        write_vreg_from_64(code, plan, pool, spill_word_base, dst, 0);
    }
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
            }
            | MirInst::CallIndirect {
                arg_start,
                arg_count,
                ..
            } => {
                let entries = call_args_slice(call_args_pool, arg_start, arg_count);
                if entries.last().is_some_and(|e| e.kind == CallArgEntry::KIND_C_ABI_SIG) {
                    return None;
                }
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
