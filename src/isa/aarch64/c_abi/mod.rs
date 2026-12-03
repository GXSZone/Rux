//! AAPCS64 C ABI call/callee lowering (`CallExtern`, C-ABI `CallIndirect`, HFA, `PairGp`, `sret`, Darwin/Linux stack packing).

mod aapcs64;
mod std_rt;

pub(super) use std_rt::emit_std_rt_op;

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, enc_add_x_from_sp_imm12, enc_add_x_imm12, enc_add_x_lsl,
    enc_bl, enc_ldr_w_uoff, enc_ldr_x_uoff, enc_ldrb_w_uoff, enc_ldrh_w_uoff, enc_mov_x,
    enc_movz_x, enc_orr_x, enc_str_w_uoff, enc_str_x_uoff, enc_strb_w_uoff, enc_strh_w_uoff,
    phys_of, push_inst, read_vreg, read_vreg_64, read_vreg_into_64, spill_slot8_offset,
    spill_word_offset, write_vreg_from, write_vreg_from_64, SCRATCH0, SCRATCH1, SCRATCH2,
};
use super::fp::{
    enc_ldr_d_uoff, enc_ldr_s_uoff, enc_str_d_uoff, enc_str_s_uoff, fp_phys_reg, read_fp_vreg,
    read_fp_vreg_into, write_fp_vreg_from, D_SCRATCH0,
};
use super::indirect::enc_blr;
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::TargetTriple;
use crate::isa::{CAbiEmitContext, CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{call_args_slice, CallArgEntry, MirFunction, MirInst, MirPtrOp};
use aapcs64::{fallback_sig_from_entries, plan_aapcs64_call, plan_aapcs64_params, Aapcs64ArgLoc};

/// Target call destination for C-ABI lowering.
pub(super) enum CAbiCallTarget {
    Extern { ext_idx: u16 },
    Indirect { fn_ptr_slot: u16 },
}

/// Per-function AAPCS64 callee layout and staging offsets when `MirFunction::c_abi_sig_idx.is_some()`.
#[derive(Debug, Clone)]
pub(super) struct Aapcs64CalleeLayout {
    sig: CAbiSignature,
    param_locs: Vec<Aapcs64ArgLoc>,
    sret_save_off: Option<usize>,
    ret_buf_off: Option<usize>,
    param_unpack_offs: Vec<Option<usize>>,
    pub(super) staging_bytes: usize,
}

impl Aapcs64CalleeLayout {
    /// Builds an AAPCS64 callee layout when `mf.c_abi_sig_idx` resolves in `ctx.c_abi_sigs`.
    pub(super) fn from_fn(
        mf: &MirFunction,
        target: TargetTriple,
        ctx: CAbiEmitContext<'_>,
    ) -> Option<Self> {
        let sig_idx = mf.c_abi_sig_idx? as usize;
        let sig = ctx.c_abi_sigs.get(sig_idx)?.clone();
        let param_locs = plan_aapcs64_params(&sig, target);
        let mut needs_ptr_unpack = vec![false; param_locs.len()];
        let mut has_sret_param_load = false;

        for &inst in &mf.insts {
            if let MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx, .. }) = inst {
                let p = param_idx as usize;
                if p < needs_ptr_unpack.len() {
                    needs_ptr_unpack[p] = true;
                } else if p == sig.params.len() {
                    has_sret_param_load = true;
                }
            }
        }

        let mut staging_bytes = 0usize;
        let sret_save_off = if sig.has_sret() {
            let off = staging_bytes;
            staging_bytes += 8;
            Some(off)
        } else {
            None
        };

        let ret_buf_off = if has_sret_param_load && !sig.has_sret() {
            let ret_bytes = match sig.ret {
                CAbiArgClass::Hfa { is_f64, count } => {
                    ((count as usize) * if is_f64 { 8 } else { 4 }).div_ceil(8) * 8
                }
                CAbiArgClass::PairGp { .. } => 16,
                CAbiArgClass::DirectGp { .. } | CAbiArgClass::DirectFp { .. } => 8,
                _ => 0,
            };
            if ret_bytes > 0 {
                let off = staging_bytes;
                staging_bytes += ret_bytes;
                Some(off)
            } else {
                None
            }
        } else {
            None
        };

        let mut param_unpack_offs = vec![None; param_locs.len()];
        for (i, &loc) in param_locs.iter().enumerate() {
            if !needs_ptr_unpack[i] {
                continue;
            }
            let alloc = match loc {
                Aapcs64ArgLoc::DirectGp { .. } | Aapcs64ArgLoc::DirectFp { .. } => 8,
                Aapcs64ArgLoc::PairGp { .. } => 16,
                Aapcs64ArgLoc::HfaReg { is_f64, count, .. } => {
                    ((count as usize) * if is_f64 { 8 } else { 4 }).div_ceil(8) * 8
                }
                _ => 0,
            };
            if alloc > 0 {
                param_unpack_offs[i] = Some(staging_bytes);
                staging_bytes += alloc;
            }
        }

        Some(Self {
            sig,
            param_locs,
            sret_save_off,
            ret_buf_off,
            param_unpack_offs,
            staging_bytes,
        })
    }
}

/// Decodes an optional trailing `CallArgEntry::KIND_C_ABI_SIG` metadata entry from `raw_args`.
pub(super) fn split_c_abi_sig_entry(raw_args: &[CallArgEntry]) -> (Option<u32>, &[CallArgEntry]) {
    if let Some(&last) = raw_args.last() {
        if last.kind == CallArgEntry::KIND_C_ABI_SIG {
            let sig_idx = ((last.flags as u32) << 16) | (last.reg_or_slot as u32);
            return (Some(sig_idx), &raw_args[..raw_args.len() - 1]);
        }
    }
    (None, raw_args)
}

fn split_sret_and_user_args(
    args: &[CallArgEntry],
    sig_has_sret: bool,
    dst: u16,
    ret_flags: u8,
) -> (Option<CallArgEntry>, Vec<CallArgEntry>) {
    let mut sret_entry = None;
    let mut user_args = Vec::with_capacity(args.len());
    for &entry in args {
        if entry.kind == CallArgEntry::KIND_C_SRET && sret_entry.is_none() {
            sret_entry = Some(entry);
        } else {
            user_args.push(entry);
        }
    }
    if sig_has_sret && sret_entry.is_none() && (ret_flags & CallArgEntry::IS_PTR) != 0 {
        sret_entry = Some(CallArgEntry::new(
            dst,
            CallArgEntry::IS_PTR,
            CallArgEntry::KIND_C_SRET,
        ));
    }
    (sret_entry, user_args)
}

/// Computes maximum outgoing stack 8-byte slots needed across all `CallExtern` and C-ABI `CallIndirect` sites.
pub(super) fn max_c_abi_extra_out_slots(
    mir: &[MirInst],
    call_args_pool: &[CallArgEntry],
    plan: &RegAllocPlan,
    target: TargetTriple,
    ctx: CAbiEmitContext<'_>,
) -> usize {
    mir.iter()
        .filter_map(|inst| match *inst {
            MirInst::CallExtern {
                dst,
                ext_idx,
                arg_start,
                arg_count,
                ret_flags,
            } => {
                let raw = call_args_slice(call_args_pool, arg_start, arg_count);
                let (_, trimmed) = split_c_abi_sig_entry(raw);
                let sig = ctx
                    .extern_imports
                    .get(ext_idx as usize)
                    .and_then(|imp| ctx.c_abi_sigs.get(imp.c_abi_sig_idx as usize))
                    .cloned()
                    .unwrap_or_else(|| {
                        let has_sret = trimmed.iter().any(|e| e.kind == CallArgEntry::KIND_C_SRET);
                        let user: Vec<CallArgEntry> = trimmed
                            .iter()
                            .copied()
                            .filter(|e| e.kind != CallArgEntry::KIND_C_SRET)
                            .collect();
                        fallback_sig_from_entries(&user, has_sret, ret_flags, plan)
                    });
                let (_, user_args) = split_sret_and_user_args(trimmed, sig.has_sret(), dst, ret_flags);
                let call_plan = plan_aapcs64_call(&sig, target, &user_args, plan);
                Some(call_plan.total_stack_bytes.div_ceil(8))
            }
            MirInst::CallIndirect {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            } => {
                let raw = call_args_slice(call_args_pool, arg_start, arg_count);
                let (Some(sig_idx), trimmed) = split_c_abi_sig_entry(raw) else {
                    return None;
                };
                let sig = ctx.c_abi_sigs.get(sig_idx as usize)?;
                let (_, user_args) = split_sret_and_user_args(trimmed, sig.has_sret(), dst, ret_flags);
                let call_plan = plan_aapcs64_call(sig, target, &user_args, plan);
                Some(call_plan.total_stack_bytes.div_ceil(8))
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

#[inline(always)]
const fn enc_lsr_x_imm(rd: u8, rn: u8, shift: u8) -> u32 {
    0xD340_0000
        | (((shift as u32) & 0x3F) << 16)
        | (63u32 << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

#[inline(always)]
const fn enc_lsl_x_imm(rd: u8, rn: u8, shift: u8) -> u32 {
    let immr = (64 - shift) & 63;
    let imms = 63 - shift;
    0xD340_0000
        | ((immr as u32) << 16)
        | ((imms as u32) << 10)
        | (((rn as u32) & 0x1F) << 5)
        | ((rd as u32) & 0x1F)
}

fn emit_addr_plus_off(code: &mut Vec<u8>, rd: u8, base_reg: u8, byte_off: usize) {
    if byte_off == 0 {
        if base_reg == 31 {
            push_inst(code, enc_add_x_from_sp_imm12(rd, 0));
        } else if rd != base_reg {
            push_inst(code, enc_mov_x(rd, base_reg));
        }
        return;
    }
    if byte_off < 4096 {
        if base_reg == 31 {
            push_inst(code, enc_add_x_from_sp_imm12(rd, byte_off as u16));
        } else {
            push_inst(code, enc_add_x_imm12(rd, base_reg, byte_off as u16));
        }
        return;
    }
    if base_reg == 31 {
        push_inst(code, enc_add_x_from_sp_imm12(rd, 0));
    } else if rd != base_reg {
        push_inst(code, enc_mov_x(rd, base_reg));
    }
    let mut rem = byte_off;
    while rem > 0 {
        let step = rem.min(4092);
        push_inst(code, enc_add_x_imm12(rd, rd, step as u16));
        rem -= step;
    }
}

fn resolve_mem_base(
    code: &mut Vec<u8>,
    base_reg: u8,
    byte_off: usize,
    width: usize,
    addr_scratch: u8,
) -> (u8, u16) {
    if byte_off.is_multiple_of(width) && (byte_off / width) < 4096 {
        (base_reg, (byte_off / width) as u16)
    } else {
        emit_addr_plus_off(code, addr_scratch, base_reg, byte_off);
        (addr_scratch, 0)
    }
}

fn emit_load_fp_at(code: &mut Vec<u8>, dt: u8, is_f64: bool, base_reg: u8, byte_off: usize, scratch: u8) {
    let width = if is_f64 { 8 } else { 4 };
    let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, width, scratch);
    push_inst(
        code,
        if is_f64 {
            enc_ldr_d_uoff(dt, rn, uoff)
        } else {
            enc_ldr_s_uoff(dt, rn, uoff)
        },
    );
}

fn emit_store_fp_at(code: &mut Vec<u8>, dt: u8, is_f64: bool, base_reg: u8, byte_off: usize, scratch: u8) {
    let width = if is_f64 { 8 } else { 4 };
    let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, width, scratch);
    push_inst(
        code,
        if is_f64 {
            enc_str_d_uoff(dt, rn, uoff)
        } else {
            enc_str_s_uoff(dt, rn, uoff)
        },
    );
}

fn emit_load_sized_x(
    code: &mut Vec<u8>,
    dst_x: u8,
    base_reg: u8,
    byte_off: usize,
    bytes: u8,
    addr_scratch: u8,
    tmp_scratch: u8,
) {
    match bytes {
        0 => push_inst(code, enc_movz_x(dst_x, 0, 0)),
        1 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 1, addr_scratch);
            push_inst(code, enc_ldrb_w_uoff(dst_x, rn, uoff));
        }
        2 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 2, addr_scratch);
            push_inst(code, enc_ldrh_w_uoff(dst_x, rn, uoff));
        }
        4 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 4, addr_scratch);
            push_inst(code, enc_ldr_w_uoff(dst_x, rn, uoff));
        }
        8 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 8, addr_scratch);
            push_inst(code, enc_ldr_x_uoff(dst_x, rn, uoff));
        }
        n => {
            // Materialize base pointer in `addr_scratch` first in case `dst_x == base_reg`.
            emit_addr_plus_off(code, addr_scratch, base_reg, byte_off);
            push_inst(code, enc_movz_x(dst_x, 0, 0));
            let mut off = 0u8;
            while off < n {
                let rem = n - off;
                let step = if rem >= 4 {
                    push_inst(code, enc_ldr_w_uoff(tmp_scratch, addr_scratch, (off / 4) as u16));
                    4
                } else if rem >= 2 && off % 2 == 0 {
                    push_inst(code, enc_ldrh_w_uoff(tmp_scratch, addr_scratch, (off / 2) as u16));
                    2
                } else {
                    push_inst(code, enc_ldrb_w_uoff(tmp_scratch, addr_scratch, off as u16));
                    1
                };
                if off > 0 {
                    push_inst(code, enc_lsl_x_imm(tmp_scratch, tmp_scratch, off * 8));
                }
                push_inst(code, enc_orr_x(dst_x, dst_x, tmp_scratch));
                off += step;
            }
        }
    }
}

fn emit_store_sized_x(
    code: &mut Vec<u8>,
    src_x: u8,
    base_reg: u8,
    byte_off: usize,
    bytes: u8,
    addr_scratch: u8,
    tmp_scratch: u8,
) {
    match bytes {
        0 => {}
        1 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 1, addr_scratch);
            push_inst(code, enc_strb_w_uoff(src_x, rn, uoff));
        }
        2 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 2, addr_scratch);
            push_inst(code, enc_strh_w_uoff(src_x, rn, uoff));
        }
        4 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 4, addr_scratch);
            push_inst(code, enc_str_w_uoff(src_x, rn, uoff));
        }
        8 => {
            let (rn, uoff) = resolve_mem_base(code, base_reg, byte_off, 8, addr_scratch);
            push_inst(code, enc_str_x_uoff(src_x, rn, uoff));
        }
        n => {
            emit_addr_plus_off(code, addr_scratch, base_reg, byte_off);
            let mut off = 0u8;
            while off < n {
                let rem = n - off;
                let val_reg = if off == 0 {
                    src_x
                } else {
                    push_inst(code, enc_lsr_x_imm(tmp_scratch, src_x, off * 8));
                    tmp_scratch
                };
                let step = if rem >= 4 && off % 4 == 0 {
                    push_inst(code, enc_str_w_uoff(val_reg, addr_scratch, (off / 4) as u16));
                    4
                } else if rem >= 2 && off % 2 == 0 {
                    push_inst(code, enc_strh_w_uoff(val_reg, addr_scratch, (off / 2) as u16));
                    2
                } else {
                    push_inst(code, enc_strb_w_uoff(val_reg, addr_scratch, off as u16));
                    1
                };
                off += step;
            }
        }
    }
}

fn emit_copy_bytes(
    code: &mut Vec<u8>,
    dst_base: u8,
    dst_off: usize,
    src_base: u8,
    src_off: usize,
    total_bytes: usize,
) {
    emit_addr_plus_off(code, SCRATCH0, dst_base, dst_off);
    emit_addr_plus_off(code, SCRATCH1, src_base, src_off);
    let mut off = 0usize;
    while off < total_bytes {
        let rem = total_bytes - off;
        if rem >= 8 && off % 8 == 0 {
            let slot8 = (off / 8) as u16;
            if slot8 < 4096 {
                push_inst(code, enc_ldr_x_uoff(9, SCRATCH1, slot8));
                push_inst(code, enc_str_x_uoff(9, SCRATCH0, slot8));
            } else {
                emit_load_imm_w(code, 9, off as i32);
                push_inst(code, enc_add_x_lsl(10, SCRATCH1, 9, 0));
                push_inst(code, enc_ldr_x_uoff(10, 10, 0));
                push_inst(code, enc_add_x_lsl(9, SCRATCH0, 9, 0));
                push_inst(code, enc_str_x_uoff(10, 9, 0));
            }
            off += 8;
        } else if rem >= 4 && off % 4 == 0 && (off / 4) < 4096 {
            let slot4 = (off / 4) as u16;
            push_inst(code, enc_ldr_w_uoff(9, SCRATCH1, slot4));
            push_inst(code, enc_str_w_uoff(9, SCRATCH0, slot4));
            off += 4;
        } else if rem >= 2 && off % 2 == 0 && (off / 2) < 4096 {
            let slot2 = (off / 2) as u16;
            push_inst(code, enc_ldrh_w_uoff(9, SCRATCH1, slot2));
            push_inst(code, enc_strh_w_uoff(9, SCRATCH0, slot2));
            off += 2;
        } else if off < 4096 {
            push_inst(code, enc_ldrb_w_uoff(9, SCRATCH1, off as u16));
            push_inst(code, enc_strb_w_uoff(9, SCRATCH0, off as u16));
            off += 1;
        } else {
            emit_load_imm_w(code, 9, off as i32);
            push_inst(code, enc_add_x_lsl(10, SCRATCH1, 9, 0));
            push_inst(code, enc_ldrb_w_uoff(10, 10, 0));
            push_inst(code, enc_add_x_lsl(9, SCRATCH0, 9, 0));
            push_inst(code, enc_strb_w_uoff(10, 9, 0));
            off += 1;
        }
    }
}

fn emit_entry_src_addr(code: &mut Vec<u8>, rd: u8, agg_word_base: usize, entry: CallArgEntry) {
    emit_agg_addr_x(code, rd, agg_word_base, entry.reg_or_slot);
    if entry.is_deref() {
        push_inst(code, enc_ldr_x_uoff(rd, rd, 0));
    }
}

/// Emits `MirInst::CallExtern` using `ctx` (`CAbiSignature`) or a scalar fallback if `ctx` is empty.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_call_extern(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    target: TargetTriple,
    ctx: CAbiEmitContext<'_>,
    ext_idx: u16,
    dst: u16,
    ret_flags: u8,
    raw_call_args: &[CallArgEntry],
) {
    let (_, trimmed) = split_c_abi_sig_entry(raw_call_args);
    let sig = ctx
        .extern_imports
        .get(ext_idx as usize)
        .and_then(|imp| ctx.c_abi_sigs.get(imp.c_abi_sig_idx as usize))
        .cloned()
        .unwrap_or_else(|| {
            let has_sret = trimmed.iter().any(|e| e.kind == CallArgEntry::KIND_C_SRET);
            let user: Vec<CallArgEntry> = trimmed
                .iter()
                .copied()
                .filter(|e| e.kind != CallArgEntry::KIND_C_SRET)
                .collect();
            fallback_sig_from_entries(&user, has_sret, ret_flags, plan)
        });

    emit_c_abi_call(
        code,
        relocs,
        plan,
        pool,
        fp_spill_slot8_base,
        spill_word_base,
        agg_word_base,
        target,
        CAbiCallTarget::Extern { ext_idx },
        &sig,
        dst,
        ret_flags,
        trimmed,
    );
}

/// Emits C-ABI `MirInst::CallIndirect` when `raw_call_args` carries a trailing `CallArgEntry::KIND_C_ABI_SIG`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_c_abi_indirect_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    target: TargetTriple,
    ctx: CAbiEmitContext<'_>,
    fn_ptr_slot: u16,
    dst: u16,
    ret_flags: u8,
    raw_call_args: &[CallArgEntry],
) -> bool {
    let (Some(sig_idx), trimmed) = split_c_abi_sig_entry(raw_call_args) else {
        return false;
    };
    let Some(sig) = ctx.c_abi_sigs.get(sig_idx as usize) else {
        return false;
    };
    emit_c_abi_call(
        code,
        relocs,
        plan,
        pool,
        fp_spill_slot8_base,
        spill_word_base,
        agg_word_base,
        target,
        CAbiCallTarget::Indirect { fn_ptr_slot },
        sig,
        dst,
        ret_flags,
        trimmed,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn emit_c_abi_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    agg_word_base: usize,
    target: TargetTriple,
    call_target: CAbiCallTarget,
    sig: &CAbiSignature,
    dst: u16,
    ret_flags: u8,
    args: &[CallArgEntry],
) {
    let (sret_entry, user_args) =
        split_sret_and_user_args(args, sig.has_sret(), dst, ret_flags);
    let call_plan = plan_aapcs64_call(sig, target, &user_args, plan);

    // 1. Store all stack-passed arguments into `[SP + stack_off]` before populating GP/FP regs.
    for (&entry, &loc) in user_args.iter().zip(call_plan.arg_locs.iter()) {
        match loc {
            Aapcs64ArgLoc::StackBytes { stack_off, size } => {
                if entry.kind == CallArgEntry::KIND_C_BYVAL_COPY {
                    emit_entry_src_addr(code, 10, agg_word_base, entry);
                    emit_copy_bytes(code, 31, stack_off, 10, 0, size as usize);
                } else if entry.is_ptr() {
                    emit_entry_src_addr(code, 9, agg_word_base, entry);
                    emit_store_sized_x(code, 9, 31, stack_off, 8, SCRATCH0, SCRATCH1);
                } else if entry.is_fp() || plan.vreg_float_kind(entry.reg_or_slot).is_some() {
                    let is_f64 = if entry.is_fp() {
                        entry.is_wide64()
                    } else {
                        plan.vreg_float_kind(entry.reg_or_slot).unwrap_or(true)
                    };
                    let rd = read_fp_vreg(code, plan, fp_spill_slot8_base, entry.reg_or_slot, D_SCRATCH0);
                    emit_store_fp_at(code, rd, is_f64, 31, stack_off, SCRATCH0);
                } else {
                    let r = if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
                        read_vreg_64(code, plan, pool, spill_word_base, entry.reg_or_slot, SCRATCH1)
                    } else {
                        read_vreg(code, plan, pool, spill_word_base, entry.reg_or_slot, SCRATCH1)
                    };
                    emit_store_sized_x(code, r, 31, stack_off, size.min(8) as u8, SCRATCH0, 9);
                }
            }
            Aapcs64ArgLoc::HfaStack {
                stack_off,
                is_f64,
                count,
            } => {
                let bytes = (count as usize) * if is_f64 { 8 } else { 4 };
                emit_entry_src_addr(code, 10, agg_word_base, entry);
                emit_copy_bytes(code, 31, stack_off, 10, 0, bytes);
            }
            Aapcs64ArgLoc::ByValPtrStack { stack_off, .. } => {
                emit_entry_src_addr(code, 9, agg_word_base, entry);
                emit_store_sized_x(code, 9, 31, stack_off, 8, SCRATCH0, SCRATCH1);
            }
            _ => {}
        }
    }

    // 2. Load GP-register and FP-register arguments (`x0..x7` and `v0..v7`).
    for (&entry, &loc) in user_args.iter().zip(call_plan.arg_locs.iter()) {
        match loc {
            Aapcs64ArgLoc::DirectGp { reg, bytes } => {
                if entry.kind == CallArgEntry::KIND_C_BYVAL_COPY {
                    emit_entry_src_addr(code, SCRATCH0, agg_word_base, entry);
                    emit_load_sized_x(code, reg, SCRATCH0, 0, bytes, SCRATCH1, 9);
                } else if entry.is_ptr() {
                    emit_entry_src_addr(code, reg, agg_word_base, entry);
                } else {
                    read_vreg_into_64(code, plan, pool, spill_word_base, entry.reg_or_slot, reg);
                }
            }
            Aapcs64ArgLoc::DirectFp { reg, is_f64 } => {
                if entry.is_stack_slot() {
                    emit_entry_src_addr(code, SCRATCH0, agg_word_base, entry);
                    emit_load_fp_at(code, reg, is_f64, SCRATCH0, 0, SCRATCH1);
                } else {
                    read_fp_vreg_into(
                        code,
                        plan,
                        fp_spill_slot8_base,
                        is_f64,
                        entry.reg_or_slot,
                        reg,
                    );
                }
            }
            Aapcs64ArgLoc::PairGp {
                lo_reg,
                lo_bytes,
                hi_bytes,
            } => {
                emit_entry_src_addr(code, 10, agg_word_base, entry);
                emit_load_sized_x(code, lo_reg, 10, 0, lo_bytes, SCRATCH0, SCRATCH1);
                emit_load_sized_x(code, lo_reg + 1, 10, 8, hi_bytes, SCRATCH0, SCRATCH1);
            }
            Aapcs64ArgLoc::HfaReg {
                start_reg,
                is_f64,
                count,
            } => {
                emit_entry_src_addr(code, SCRATCH0, agg_word_base, entry);
                let step = if is_f64 { 8 } else { 4 };
                for k in 0..count {
                    emit_load_fp_at(
                        code,
                        start_reg + k,
                        is_f64,
                        SCRATCH0,
                        (k as usize) * step,
                        SCRATCH1,
                    );
                }
            }
            Aapcs64ArgLoc::ByValPtrGp { reg, .. } => {
                emit_entry_src_addr(code, reg, agg_word_base, entry);
            }
            _ => {}
        }
    }

    // 3. Populate `x8` (`sret`) LAST so `SCRATCH2` (`x8`) cannot be clobbered by prior helpers.
    if let Some(sret) = sret_entry {
        emit_entry_src_addr(code, 8, agg_word_base, sret);
    }

    // 4. Emit direct external `bl #0` relocation or indirect `ldr x9, [fn_ptr_slot]; blr x9`.
    match call_target {
        CAbiCallTarget::Extern { ext_idx } => {
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: ext_idx,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        CAbiCallTarget::Indirect { fn_ptr_slot } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, fn_ptr_slot);
            push_inst(code, enc_ldr_x_uoff(9, SCRATCH0, 0));
            push_inst(code, enc_blr(9));
        }
    }

    // 5. Unpack C ABI return value into `dst` (vreg or agg slot when `IS_PTR` / aggregate).
    match sig.ret {
        CAbiArgClass::Ignore | CAbiArgClass::IndirectSret { .. } => {}
        CAbiArgClass::DirectGp { bytes } => {
            if (ret_flags & CallArgEntry::IS_PTR) != 0 {
                emit_agg_addr_x(code, 10, agg_word_base, dst);
                emit_store_sized_x(code, 0, 10, 0, bytes, SCRATCH0, SCRATCH1);
            } else {
                write_vreg_from_64(code, plan, pool, spill_word_base, dst, 0);
            }
        }
        CAbiArgClass::DirectFp { is_f64 } => {
            if (ret_flags & CallArgEntry::IS_PTR) != 0 {
                emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst);
                emit_store_fp_at(code, 0, is_f64, SCRATCH0, 0, SCRATCH1);
            } else {
                write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, 0);
            }
        }
        CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
            emit_agg_addr_x(code, 10, agg_word_base, dst);
            emit_store_sized_x(code, 0, 10, 0, lo_bytes, SCRATCH0, SCRATCH1);
            emit_store_sized_x(code, 1, 10, 8, hi_bytes, SCRATCH0, SCRATCH1);
        }
        CAbiArgClass::Hfa { is_f64, count } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst);
            let step = if is_f64 { 8 } else { 4 };
            for k in 0..count {
                emit_store_fp_at(code, k, is_f64, SCRATCH0, (k as usize) * step, SCRATCH1);
            }
        }
        CAbiArgClass::IndirectByVal { .. } | CAbiArgClass::MixedGpFp { .. } => {}
    }
}

/// Captures `x8` (`sret`) and aggregate-in-register parameters into the callee staging buffer.
pub(super) fn emit_c_abi_prologue(
    code: &mut Vec<u8>,
    layout: &Aapcs64CalleeLayout,
    c_staging_byte_base: usize,
) {
    if let Some(off) = layout.sret_save_off {
        emit_store_sized_x(code, 8, 31, c_staging_byte_base + off, 8, SCRATCH0, SCRATCH1);
    }
    for (i, &maybe_off) in layout.param_unpack_offs.iter().enumerate() {
        let Some(off) = maybe_off else {
            continue;
        };
        let byte_off = c_staging_byte_base + off;
        match layout.param_locs[i] {
            Aapcs64ArgLoc::DirectGp { reg, .. } => {
                emit_store_sized_x(code, reg, 31, byte_off, 8, SCRATCH0, SCRATCH1);
            }
            Aapcs64ArgLoc::DirectFp { reg, is_f64 } => {
                emit_store_fp_at(code, reg, is_f64, 31, byte_off, SCRATCH0);
            }
            Aapcs64ArgLoc::PairGp { lo_reg, .. } => {
                emit_store_sized_x(code, lo_reg, 31, byte_off, 8, SCRATCH0, SCRATCH1);
                emit_store_sized_x(code, lo_reg + 1, 31, byte_off + 8, 8, SCRATCH0, SCRATCH1);
            }
            Aapcs64ArgLoc::HfaReg {
                start_reg,
                is_f64,
                count,
            } => {
                let step = if is_f64 { 8 } else { 4 };
                for k in 0..count {
                    emit_store_fp_at(
                        code,
                        start_reg + k,
                        is_f64,
                        31,
                        byte_off + (k as usize) * step,
                        SCRATCH0,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Lowers `MirInst::LoadParam` / `LoadParam64` for an `extern "C" fn` callee.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_callee_load_param(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    frame_bytes: usize,
    layout: &Aapcs64CalleeLayout,
    dst: u16,
    param_idx: u8,
    wide: bool,
) {
    let Some(&loc) = layout.param_locs.get(param_idx as usize) else {
        return;
    };
    match loc {
        Aapcs64ArgLoc::DirectGp { reg, .. } | Aapcs64ArgLoc::ByValPtrGp { reg, .. } => {
            if wide {
                write_vreg_from_64(code, plan, pool, spill_word_base, dst, reg);
            } else {
                write_vreg_from(code, plan, pool, spill_word_base, dst, reg);
            }
        }
        Aapcs64ArgLoc::StackBytes { stack_off, size }
        | Aapcs64ArgLoc::ByValPtrStack { stack_off, size, .. } => {
            let load_bytes = if wide { size.min(8) as u8 } else { size.min(4) as u8 };
            match plan.loc_of(dst) {
                RegLocation::Phys(idx) => {
                    let rd = phys_of(pool, idx);
                    emit_load_sized_x(
                        code,
                        rd,
                        31,
                        frame_bytes + stack_off,
                        load_bytes,
                        SCRATCH0,
                        SCRATCH1,
                    );
                }
                RegLocation::Spill(s) => {
                    emit_load_sized_x(
                        code,
                        SCRATCH2,
                        31,
                        frame_bytes + stack_off,
                        load_bytes,
                        SCRATCH0,
                        SCRATCH1,
                    );
                    if plan.is_wide_vreg(dst) {
                        emit_store_sized_x(
                            code,
                            SCRATCH2,
                            31,
                            spill_slot8_offset(spill_word_base, s) * 8,
                            8,
                            SCRATCH0,
                            SCRATCH1,
                        );
                    } else {
                        emit_store_sized_x(
                            code,
                            SCRATCH2,
                            31,
                            spill_word_offset(plan, spill_word_base, s) * 4,
                            4,
                            SCRATCH0,
                            SCRATCH1,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Lowers `MirFloatOp::LoadParam` for an `extern "C" fn` callee.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_callee_load_fp_param(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    fp_spill_slot8_base: usize,
    frame_bytes: usize,
    layout: &Aapcs64CalleeLayout,
    dst: u16,
    param_idx: u8,
    is_f64: bool,
) {
    let Some(&loc) = layout.param_locs.get(param_idx as usize) else {
        return;
    };
    match loc {
        Aapcs64ArgLoc::DirectFp { reg, .. } => {
            write_fp_vreg_from(code, plan, fp_spill_slot8_base, is_f64, dst, reg);
        }
        Aapcs64ArgLoc::StackBytes { stack_off, .. } => {
            let (dst_d, spill_slot) = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => (fp_phys_reg(idx), None),
                RegLocation::Spill(slot) => (D_SCRATCH0, Some(slot)),
            };
            emit_load_fp_at(code, dst_d, is_f64, 31, frame_bytes + stack_off, SCRATCH0);
            if let Some(s) = spill_slot {
                emit_store_fp_at(
                    code,
                    dst_d,
                    true,
                    31,
                    (fp_spill_slot8_base + s as usize) * 8,
                    SCRATCH0,
                );
            }
        }
        _ => {}
    }
}

/// Lowers `MirPtrOp::LoadParamPtr` for an `extern "C" fn` callee (including `sret` and unpacked aggregates).
pub(super) fn emit_callee_load_param_ptr(
    code: &mut Vec<u8>,
    agg_word_base: usize,
    frame_bytes: usize,
    c_staging_byte_base: usize,
    layout: &Aapcs64CalleeLayout,
    ptr_slot: u16,
    param_idx: u8,
) {
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
    let p = param_idx as usize;
    if p == layout.sig.params.len() {
        if let Some(off) = layout.sret_save_off {
            emit_load_sized_x(
                code,
                SCRATCH1,
                31,
                c_staging_byte_base + off,
                8,
                SCRATCH2,
                9,
            );
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        } else if let Some(off) = layout.ret_buf_off {
            emit_addr_plus_off(code, SCRATCH1, 31, c_staging_byte_base + off);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        return;
    }

    if let Some(off) = layout.param_unpack_offs.get(p).copied().flatten() {
        emit_addr_plus_off(code, SCRATCH1, 31, c_staging_byte_base + off);
        push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        return;
    }

    let Some(&loc) = layout.param_locs.get(p) else {
        return;
    };
    match loc {
        Aapcs64ArgLoc::ByValPtrGp { reg, .. } | Aapcs64ArgLoc::DirectGp { reg, .. } => {
            push_inst(code, enc_str_x_uoff(reg, SCRATCH0, 0));
        }
        Aapcs64ArgLoc::ByValPtrStack { stack_off, .. } => {
            emit_load_sized_x(
                code,
                SCRATCH1,
                31,
                frame_bytes + stack_off,
                8,
                SCRATCH2,
                9,
            );
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        Aapcs64ArgLoc::HfaStack { stack_off, .. }
        | Aapcs64ArgLoc::StackBytes { stack_off, .. } => {
            emit_addr_plus_off(code, SCRATCH1, 31, frame_bytes + stack_off);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        _ => {}
    }
}

/// Emits C-ABI return register packing prior to epilogue + `RET`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_callee_ret(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    fp_spill_slot8_base: usize,
    spill_word_base: usize,
    c_staging_byte_base: usize,
    layout: &Aapcs64CalleeLayout,
    src: u16,
) {
    match layout.sig.ret {
        CAbiArgClass::Ignore => {}
        CAbiArgClass::IndirectSret { .. } => {
            if let Some(off) = layout.sret_save_off {
                emit_load_sized_x(code, 0, 31, c_staging_byte_base + off, 8, SCRATCH0, SCRATCH1);
            }
        }
        CAbiArgClass::DirectGp { bytes } => {
            if let Some(off) = layout.ret_buf_off {
                emit_load_sized_x(
                    code,
                    0,
                    31,
                    c_staging_byte_base + off,
                    bytes,
                    SCRATCH0,
                    SCRATCH1,
                );
            } else {
                read_vreg_into_64(code, plan, pool, spill_word_base, src, 0);
            }
        }
        CAbiArgClass::DirectFp { is_f64 } => {
            if let Some(off) = layout.ret_buf_off {
                emit_load_fp_at(code, 0, is_f64, 31, c_staging_byte_base + off, SCRATCH0);
            } else {
                read_fp_vreg_into(code, plan, fp_spill_slot8_base, is_f64, src, 0);
            }
        }
        CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
            if let Some(off) = layout.ret_buf_off {
                let base = c_staging_byte_base + off;
                emit_load_sized_x(code, 0, 31, base, lo_bytes, SCRATCH0, SCRATCH1);
                emit_load_sized_x(code, 1, 31, base + 8, hi_bytes, SCRATCH0, SCRATCH1);
            } else {
                read_vreg_into_64(code, plan, pool, spill_word_base, src, 0);
            }
        }
        CAbiArgClass::Hfa { is_f64, count } => {
            if let Some(off) = layout.ret_buf_off {
                let base = c_staging_byte_base + off;
                let step = if is_f64 { 8 } else { 4 };
                for k in 0..count {
                    emit_load_fp_at(code, k, is_f64, 31, base + (k as usize) * step, SCRATCH0);
                }
            } else {
                read_fp_vreg_into(code, plan, fp_spill_slot8_base, is_f64, src, 0);
            }
        }
        CAbiArgClass::IndirectByVal { .. } | CAbiArgClass::MixedGpFp { .. } => {}
    }
}

#[cfg(test)]
mod tests;
