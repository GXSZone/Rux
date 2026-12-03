use super::enc::{
    emit_agg_addr_x, emit_ldr_sp_word, emit_load_imm_w, emit_str_sp_word, emit_str_sp_x,
    enc_add_x_from_sp_imm12, enc_add_x_imm12, enc_add_x_lsl, enc_cmp_w_imm12, enc_cmp_x_imm12,
    enc_csel_w, enc_csel_x, enc_ldr_w_uoff, enc_ldr_x_sp, enc_ldr_x_uoff, enc_movz_w,
    enc_str_w_uoff, enc_str_x_uoff, enc_umaddl, phys_of, push_inst, read_vreg, read_vreg_64,
    read_vreg_into, spill_slot8_offset, spill_word_offset, write_vreg_from, SCRATCH0, SCRATCH1,
    SCRATCH2,
};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirAtomicOp, MirFloatOp, MirFunction, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp, SysIntrinsic};

/// Ordered AAPCS64 parameter descriptor pre-scanned from `LoadParam` / `LoadParamPtr` / `MirFloatOp::LoadParam`.
#[derive(Debug, Clone)]
pub(super) struct AapcsParamTable {
    is_float: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AapcsParamLoc {
    GpReg(u8),
    FpReg(u8),
    Stack(usize),
}

impl AapcsParamTable {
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

    pub(super) fn loc_of(&self, param_idx: u8) -> AapcsParamLoc {
        let idx = param_idx as usize;
        let is_fp = idx < self.is_float.len() && self.is_float[idx];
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
                if gp_rank >= 8 {
                    stack_slot += 1;
                }
                gp_rank += 1;
            }
        }
        if is_fp {
            if fp_rank < 8 {
                AapcsParamLoc::FpReg(fp_rank as u8)
            } else {
                AapcsParamLoc::Stack(stack_slot)
            }
        } else if gp_rank < 8 {
            AapcsParamLoc::GpReg(gp_rank as u8)
        } else {
            AapcsParamLoc::Stack(stack_slot)
        }
    }

    pub(super) fn has_stack_params(&self, mir: &[MirInst]) -> bool {
        mir.iter().any(|inst| match *inst {
            MirInst::LoadParam { param_idx, .. }
            | MirInst::LoadParam64 { param_idx, .. }
            | MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx, .. })
            | MirInst::FloatOp(MirFloatOp::LoadParam { param_idx, .. }) => {
                matches!(self.loc_of(param_idx), AapcsParamLoc::Stack(_))
            }
            _ => false,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_select(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst: u16,
    cond_reg: u16,
    true_val: u16,
    false_val: u16,
) {
    let op_wide =
        plan.is_wide_vreg(dst) || plan.is_wide_vreg(true_val) || plan.is_wide_vreg(false_val);
    let rc = if plan.is_wide_vreg(cond_reg) {
        read_vreg_64(code, plan, pool, spill_word_base, cond_reg, SCRATCH0)
    } else {
        read_vreg(code, plan, pool, spill_word_base, cond_reg, SCRATCH0)
    };
    let rn = if op_wide {
        read_vreg_64(code, plan, pool, spill_word_base, true_val, SCRATCH1)
    } else {
        read_vreg(code, plan, pool, spill_word_base, true_val, SCRATCH1)
    };
    let rm = if op_wide {
        read_vreg_64(code, plan, pool, spill_word_base, false_val, SCRATCH2)
    } else {
        read_vreg(code, plan, pool, spill_word_base, false_val, SCRATCH2)
    };
    if plan.is_wide_vreg(cond_reg) {
        push_inst(code, enc_cmp_x_imm12(rc, 0));
    } else {
        push_inst(code, enc_cmp_w_imm12(rc, 0));
    }
    let (rd, spill_slot) = match plan.loc_of(dst) {
        RegLocation::Phys(idx) => (phys_of(pool, idx), None),
        RegLocation::Spill(s) => (SCRATCH0, Some(s)),
    };
    push_inst(
        code,
        if op_wide {
            enc_csel_x(rd, rn, rm, 0x1)
        } else {
            enc_csel_w(rd, rn, rm, 0x1)
        },
    );
    if let Some(s) = spill_slot {
        if plan.is_wide_vreg(dst) {
            emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
        } else {
            emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
        }
    }
}

pub(super) fn compute_min_agg_slots(mf: &MirFunction) -> usize {
    mf.insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::StackLoad { base_slot, .. } | MirInst::StackStore { base_slot, .. } => {
                Some(base_slot as usize + 1)
            }
            MirInst::StackLoad64 { base_slot, .. } | MirInst::StackStore64 { base_slot, .. } => {
                Some(base_slot as usize + 2)
            }
            MirInst::FnAddr { dst_slot, .. } | MirInst::VTableAddr { dst_slot, .. } => {
                Some(dst_slot as usize + 2)
            }
            MirInst::VTableLoadMethod {
                dst_fn_slot,
                vtable_ptr_slot,
                ..
            } => Some((dst_fn_slot as usize + 2).max(vtable_ptr_slot as usize + 2)),
            MirInst::CallIndirect { fn_ptr_slot, .. } => Some(fn_ptr_slot as usize + 2),
            MirInst::CallExtern {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            } => {
                let mut m = if (ret_flags & crate::mir::CallArgEntry::IS_PTR) != 0 {
                    Some(dst as usize + 2)
                } else {
                    None
                };
                for e in crate::mir::call_args_slice(&mf.call_args_pool, arg_start, arg_count) {
                    if e.kind != crate::mir::CallArgEntry::KIND_C_ABI_SIG && e.is_stack_slot() {
                        let need = e.reg_or_slot as usize + 2;
                        m = Some(m.map_or(need, |prev| prev.max(need)));
                    }
                }
                m
            }
            MirInst::AtomicOp(
                MirAtomicOp::Load { ptr_slot, .. }
                | MirAtomicOp::Store { ptr_slot, .. }
                | MirAtomicOp::Swap { ptr_slot, .. }
                | MirAtomicOp::Cas { ptr_slot, .. }
                | MirAtomicOp::Rmw { ptr_slot, .. },
            ) => Some(ptr_slot as usize + 2),
            MirInst::FloatOp(
                MirFloatOp::StackLoad {
                    base_slot, is_f64, ..
                }
                | MirFloatOp::StackStore {
                    base_slot, is_f64, ..
                },
            ) => Some(base_slot as usize + if is_f64 { 2 } else { 1 }),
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
                | MirVecOp::GetUnchecked { base_slot, .. }
                | MirVecOp::Set { base_slot, .. }
                | MirVecOp::SetUnchecked { base_slot, .. }
                | MirVecOp::GetSlotField { base_slot, .. }
                | MirVecOp::SetSlotField { base_slot, .. }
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
            MirInst::PtrOp(MirPtrOp::OffsetBytes { spec_idx, .. }) => mf
                .ptr_offsets
                .get(spec_idx as usize)
                .map(|s| (s.dst_ptr_slot as usize + 2).max(s.src_ptr_slot as usize + 2)),
            MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot,
                src_ptr_slot,
            }) => Some((dst_ptr_slot as usize + 2).max(src_ptr_slot as usize + 2)),
            MirInst::PtrOp(
                MirPtrOp::LoadFromPtrBytes { ptr_slot, .. }
                | MirPtrOp::StoreToPtrBytes { ptr_slot, .. }
                | MirPtrOp::LoadFloatFromPtr { ptr_slot, .. }
                | MirPtrOp::StoreFloatToPtr { ptr_slot, .. }
                | MirPtrOp::PtrFromInt {
                    dst_ptr_slot: ptr_slot,
                    ..
                }
                | MirPtrOp::PtrToInt { ptr_slot, .. },
            ) => Some(ptr_slot as usize + 2),
            MirInst::PtrOp(
                MirPtrOp::StackLoadBytes {
                    base_slot,
                    byte_offset,
                    width_bytes,
                    ..
                }
                | MirPtrOp::StackStoreBytes {
                    base_slot,
                    byte_offset,
                    width_bytes,
                    ..
                },
            ) => {
                let end_bytes = (byte_offset as usize).saturating_add(width_bytes.max(1) as usize);
                Some(base_slot as usize + end_bytes.div_ceil(4))
            }
            MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                dst_ptr_slot,
                src_ptr_slot,
                ..
            }) => Some((dst_ptr_slot as usize + 2).max(src_ptr_slot as usize + 2)),
            MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes { dst_ptr_slot, .. }) => {
                Some(dst_ptr_slot as usize + 2)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_slot_ptr_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    pop: MirPtrOp,
) {
    match pop {
        MirPtrOp::CopyFromPtr {
            dst_slot,
            ptr_slot,
            slot_count,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
            for k in 0..slot_count {
                if k < 4096 {
                    push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH1, k));
                } else {
                    emit_load_imm_w(code, SCRATCH2, (k as i32) * 4);
                    push_inst(code, enc_add_x_lsl(SCRATCH2, SCRATCH1, SCRATCH2, 0));
                    push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH2, 0));
                }
                let dst_word = agg_word_base + dst_slot as usize + k as usize;
                emit_str_sp_word(code, SCRATCH2, dst_word);
                if dst_word >= 4096 && k + 1 < slot_count {
                    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
                    push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
            }
        }
        MirPtrOp::CopyToPtr {
            ptr_slot,
            src_slot,
            slot_count,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
            for k in 0..slot_count {
                let src_word = agg_word_base + src_slot as usize + k as usize;
                emit_ldr_sp_word(code, SCRATCH2, src_word);
                if src_word >= 4096 {
                    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
                    push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
                if k < 4096 {
                    push_inst(code, enc_str_w_uoff(SCRATCH2, SCRATCH1, k));
                } else {
                    emit_load_imm_w(code, SCRATCH0, (k as i32) * 4);
                    push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH1, SCRATCH0, 0));
                    push_inst(code, enc_str_w_uoff(SCRATCH2, SCRATCH0, 0));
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
                read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH2);
                push_inst(code, enc_cmp_w_imm12(SCRATCH2, 0));
                push_inst(code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
            }
            emit_agg_addr_x(code, SCRATCH1, agg_word_base, base_slot);
            if has_index {
                push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        MirPtrOp::OffsetPtr {
            dst_ptr_slot,
            src_ptr_slot,
            word_offset,
            index_reg,
            has_index,
        } => {
            if has_index {
                read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH2);
                push_inst(code, enc_cmp_w_imm12(SCRATCH2, 0));
                push_inst(code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, src_ptr_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
            let mut rem = (word_offset as usize) * 4;
            while rem > 0 {
                let step = rem.min(4092);
                push_inst(code, enc_add_x_imm12(SCRATCH1, SCRATCH1, step as u16));
                rem -= step;
            }
            if has_index {
                push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, dst_ptr_slot);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        MirPtrOp::AddrOfVecElem {
            ptr_slot,
            vec_slot,
            index_reg,
            stride_slots,
        } => {
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH2);
            push_inst(code, enc_cmp_w_imm12(SCRATCH2, 0));
            push_inst(code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, vec_slot);
            push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
            emit_load_imm_w(code, SCRATCH0, (stride_slots.max(1) as i32) * 4);
            push_inst(code, enc_umaddl(SCRATCH1, SCRATCH2, SCRATCH0, SCRATCH1));
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
        _ => unreachable!("non-slot MirPtrOp dispatched in ptr::emit_byte_ptr_op"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_param(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    frame_bytes: usize,
    param_table: &AapcsParamTable,
    dst: u16,
    param_idx: u8,
) {
    match param_table.loc_of(param_idx) {
        AapcsParamLoc::GpReg(reg) => {
            write_vreg_from(code, plan, pool, spill_word_base, dst, reg);
        }
        AapcsParamLoc::FpReg(_) => match plan.loc_of(dst) {
            RegLocation::Phys(idx) => {
                push_inst(code, enc_movz_w(phys_of(pool, idx), 0, 0));
            }
            RegLocation::Spill(s) => {
                if plan.is_wide_vreg(dst) {
                    emit_str_sp_x(code, 31, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_word(code, 31, spill_word_offset(plan, spill_word_base, s));
                }
            }
        },
        AapcsParamLoc::Stack(stack_slot) => {
            let word_idx = (frame_bytes / 4) + stack_slot * 2;
            match plan.loc_of(dst) {
                RegLocation::Phys(idx) => {
                    emit_ldr_sp_word(code, phys_of(pool, idx), word_idx);
                }
                RegLocation::Spill(s) => {
                    emit_ldr_sp_word(code, SCRATCH2, word_idx);
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(code, SCRATCH2, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(code, SCRATCH2, spill_word_offset(plan, spill_word_base, s));
                    }
                }
            }
        }
    }
}

pub(super) fn emit_load_param_ptr(
    code: &mut Vec<u8>,
    agg_word_base: usize,
    frame_bytes: usize,
    param_table: &AapcsParamTable,
    ptr_slot: u16,
    param_idx: u8,
) {
    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
    match param_table.loc_of(param_idx) {
        AapcsParamLoc::GpReg(reg) => {
            push_inst(code, enc_str_x_uoff(reg, SCRATCH0, 0));
        }
        AapcsParamLoc::FpReg(_) => {
            push_inst(code, enc_str_x_uoff(31, SCRATCH0, 0));
        }
        AapcsParamLoc::Stack(stack_slot) => {
            let stack_byte_off = frame_bytes + stack_slot * 8;
            if stack_byte_off < 4096 * 8 && stack_byte_off % 8 == 0 {
                push_inst(code, enc_ldr_x_sp(SCRATCH1, (stack_byte_off / 8) as u16));
            } else {
                emit_load_imm_w(code, SCRATCH1, stack_byte_off as i32);
                push_inst(code, enc_add_x_from_sp_imm12(SCRATCH2, 0));
                push_inst(code, enc_add_x_lsl(SCRATCH2, SCRATCH2, SCRATCH1, 0));
                push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH2, 0));
            }
            push_inst(code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
        }
    }
}
