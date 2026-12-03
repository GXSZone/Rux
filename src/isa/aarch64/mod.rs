//! # DP5b `isa::aarch64` -- Native AArch64 (ARMv8-A A64) Machine-Code Encoder
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, and top-level `crate::isa`
//! contracts. Isolated from `syntax`, `sema`, `x86_64`, `link`, `emit`, and `service`.

mod asm;
mod atomic;
mod enc;
mod fp;
mod ptr;
mod sys;
mod verifier;
mod verifier_fp;
mod wide64;
pub use enc::*;
pub use verifier::{Arm64ExecReport, Arm64VerifierVm};

use enc::{
    emit_agg_addr_x, emit_binop_alu, emit_ldr_sp_word, emit_load_imm_w, emit_sp_add, emit_sp_sub,
    emit_str_sp_word, emit_str_sp_x, emit_vec_op, enc_add_x_from_sp_imm12, enc_add_x_imm12,
    enc_add_x_lsl, enc_b, enc_b_cond, enc_cbz_w, enc_cbz_x, enc_cmp_w_imm12, enc_cmp_w_reg,
    enc_cmp_x_imm12, enc_cmp_x_reg, enc_csel_w, enc_csel_x, enc_ldr_w_uoff, enc_ldr_x_sp,
    enc_ldr_x_uoff, enc_ldrb_w_uoff, enc_str_w_uoff, enc_str_x_sp, enc_str_x_uoff, enc_ubfm_w,
    enc_umaddl, patch_branches, phys_of, push_inst, read_vreg, read_vreg_64, read_vreg_into,
    read_vreg_into_64, spill_slot8_offset, spill_word_offset, write_vreg_from, BranchKind,
    BranchPatch, SCRATCH0, SCRATCH1, SCRATCH2,
};
#[cfg(test)]
use enc::enc_mov_w;

use crate::core::{BinaryOp, IsaKind};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{LinearScanRegAlloc, RegAllocPlan, RegLocation};
use crate::mir::{
    MirAtomicOp, MirFloatOp, MirFunction, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp,
    SysIntrinsic,
};
use std::collections::HashMap;

/// Leaf-function register pool (14 registers): `w12..w15`, `w19..w24`, `w9..w11`, `w25`.
const LEAF_POOL: [(u8, bool); 14] = [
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
    (9, false),
    (10, false),
    (11, false),
    (25, true),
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

// ============================================================================
// Function-Level AArch64 Code Generator
// ============================================================================

#[cfg(test)]
fn build_o0_plan(mir: &[MirInst]) -> RegAllocPlan {
    wide64::build_o0_plan(mir, &[], &[])
}

/// Encodes a single `MirFunction` into self-contained AArch64 `ObjectCode`.
pub fn emit_object(mf: &MirFunction, regalloc_o2: bool) -> ObjectCode {
    let mut plan = if regalloc_o2 {
        LinearScanRegAlloc::allocate_fn(mf, IsaKind::AArch64)
    } else {
        wide64::build_o0_plan(&mf.insts, &mf.inline_asms, &mf.call_args_pool)
    };
    if regalloc_o2 {
        wide64::ensure_o2_ptr_vregs(&mf.insts, &mf.inline_asms, &mf.call_args_pool, &mut plan);
    }
    emit_object_with_plan(mf, regalloc_o2, plan)
}

fn emit_object_with_plan(mf: &MirFunction, regalloc_o2: bool, plan: RegAllocPlan) -> ObjectCode {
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
    let uses_atomic_tmps = mf.insts.iter().any(|inst| {
        matches!(
            inst,
            MirInst::AtomicOp(
                MirAtomicOp::Swap { .. } | MirAtomicOp::Rmw { .. } | MirAtomicOp::Cas { .. }
            )
        )
    });
    if uses_atomic_tmps {
        for r in [26u8, 27u8] {
            if !saved_callee_regs.contains(&r) {
                saved_callee_regs.push(r);
            }
        }
    }
    let saved_fp_regs = fp::collect_callee_saved_fp_regs(&plan);

    let min_agg_slots = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::StackLoad { base_slot, .. } | MirInst::StackStore { base_slot, .. } => {
                Some(base_slot as usize + 1)
            }
            MirInst::StackLoad64 { base_slot, .. } | MirInst::StackStore64 { base_slot, .. } => {
                Some(base_slot as usize + 2)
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
        .unwrap_or(0);
    let agg_slots = mf.agg_slots.max(min_agg_slots);

    let param_table = fp::AapcsParamTable::scan(&mf.insts);
    let has_stack_params = param_table.has_stack_params(&mf.insts);
    let extra_out_slots = fp::max_call_extra_out_slots(&mf.insts, &mf.call_args_pool, &plan);
    let _ = has_stack_params;

    let save_lr = plan.has_calls;
    let saved_reg_count = usize::from(save_lr) + saved_callee_regs.len();
    let fp_save_slot8_base = extra_out_slots + saved_reg_count;
    let fp_spill_slot8_base = fp_save_slot8_base + saved_fp_regs.len();
    let spill_word_base = (fp_spill_slot8_base + plan.fp_spill_slots) * 2;
    let gp_spill_words = if plan.has_64bit_vreg {
        plan.spill_slots * 2
    } else {
        plan.spill_slots
    };
    let agg_word_base = spill_word_base + gp_spill_words;
    let raw_frame_bytes = (agg_word_base + agg_slots) * 4;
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
        for (i, &dreg) in saved_fp_regs.iter().enumerate() {
            fp::emit_str_d_sp(&mut code, dreg, fp_save_slot8_base + i);
        }
    }

    for vreg in wide64::collect_undef_read_vregs(
        &mf.insts,
        &plan.fp_vregs,
        &mf.inline_asms,
        &mf.call_args_pool,
    ) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => push_inst(&mut code, enc_movz_w(phys_of(pool, idx), 0, 0)),
            RegLocation::Spill(s) => {
                if frame_bytes > 0 {
                    if plan.is_wide_vreg(vreg) {
                        emit_str_sp_x(&mut code, 31, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            &mut code,
                            31,
                            spill_word_offset(&plan, spill_word_base, s),
                        );
                    }
                }
            }
        }
    }

    let emit_epilogue_and_ret = |code: &mut Vec<u8>| {
        if frame_bytes > 0 {
            for (i, &dreg) in saved_fp_regs.iter().enumerate().rev() {
                fp::emit_ldr_d_sp(code, dreg, fp_save_slot8_base + i);
            }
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

    let mut use_counts = vec![
        0u16;
        wide64::max_vreg_in(&mf.insts, &plan.fp_vregs, &mf.inline_asms, &mf.call_args_pool) + 1
    ];
    for &inst in &mf.insts {
        wide64::visit_inst_vregs(
            inst,
            &plan.fp_vregs,
            &mf.inline_asms,
            &mf.call_args_pool,
            |r| use_counts[r as usize] = use_counts[r as usize].saturating_add(1),
            |_| {},
        );
    }

    let mut pc = 0usize;
    while pc < mf.insts.len() {
        let inst = mf.insts[pc];

        // Peephole Branch Fusion: fuse single-use `BinOp/BinOp64(cmp) + JumpIfZero` into direct `cmp + b.cond`.
        if regalloc_o2 {
            let cmp_pair = match inst {
                MirInst::BinOp { op, dst, lhs, rhs } => Some((false, op, dst, lhs, rhs)),
                MirInst::BinOp64 { op, dst, lhs, rhs } => Some((true, op, dst, lhs, rhs)),
                _ => None,
            };
            if let Some((
                is_wide,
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
            )) = cmp_pair
            {
                if let Some(&MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                }) = mf.insts.get(pc + 1)
                {
                    if cond_reg == dst && use_counts[dst as usize] == 1 {
                        if is_wide {
                            let rl = read_vreg_64(&mut code, &plan, pool, spill_word_base, lhs, SCRATCH0);
                            let rr = read_vreg_64(&mut code, &plan, pool, spill_word_base, rhs, SCRATCH1);
                            push_inst(&mut code, enc_cmp_x_reg(rl, rr));
                        } else {
                            let rl = read_vreg(&mut code, &plan, pool, spill_word_base, lhs, SCRATCH0);
                            let rr = read_vreg(&mut code, &plan, pool, spill_word_base, rhs, SCRATCH1);
                            push_inst(&mut code, enc_cmp_w_reg(rl, rr));
                        }
                        let inv_cond = match op {
                            BinaryOp::Eq => 0x1, // NE
                            BinaryOp::Ne => 0x0, // EQ
                            BinaryOp::Lt => 0xA, // GE
                            BinaryOp::Le => 0xC, // GT
                            BinaryOp::Gt => 0xD, // LE
                            BinaryOp::Ge => 0xB, // LT
                            _ => sys::unsigned_inv_cond(op).unwrap(),
                        };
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
                RegLocation::Phys(idx) => emit_load_imm_w(&mut code, phys_of(pool, idx), imm),
                RegLocation::Spill(s) => {
                    emit_load_imm_w(&mut code, SCRATCH0, imm);
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(&mut code, SCRATCH0, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            &mut code,
                            SCRATCH0,
                            spill_word_offset(&plan, spill_word_base, s),
                        );
                    }
                }
            },

            MirInst::LoadParam { dst, param_idx } => match param_table.loc_of(param_idx) {
                fp::AapcsParamLoc::GpReg(reg) => {
                    write_vreg_from(&mut code, &plan, pool, spill_word_base, dst, reg);
                }
                fp::AapcsParamLoc::FpReg(_) => {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            push_inst(&mut code, enc_movz_w(phys_of(pool, idx), 0, 0));
                        }
                        RegLocation::Spill(s) => {
                            if plan.is_wide_vreg(dst) {
                                emit_str_sp_x(
                                    &mut code,
                                    31,
                                    spill_slot8_offset(spill_word_base, s),
                                );
                            } else {
                                emit_str_sp_word(
                                    &mut code,
                                    31,
                                    spill_word_offset(&plan, spill_word_base, s),
                                );
                            }
                        }
                    }
                }
                fp::AapcsParamLoc::Stack(stack_slot) => {
                    let word_idx = (frame_bytes / 4) + stack_slot * 2;
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            emit_ldr_sp_word(&mut code, phys_of(pool, idx), word_idx);
                        }
                        RegLocation::Spill(s) => {
                            emit_ldr_sp_word(&mut code, SCRATCH2, word_idx);
                            if plan.is_wide_vreg(dst) {
                                emit_str_sp_x(
                                    &mut code,
                                    SCRATCH2,
                                    spill_slot8_offset(spill_word_base, s),
                                );
                            } else {
                                emit_str_sp_word(
                                    &mut code,
                                    SCRATCH2,
                                    spill_word_offset(&plan, spill_word_base, s),
                                );
                            }
                        }
                    }
                }
            },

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
                write_vreg_from(&mut code, &plan, pool, spill_word_base, dst, SCRATCH0);
            }

            MirInst::SliceLen { dst, src } => {
                read_vreg_into(&mut code, &plan, pool, spill_word_base, src, SCRATCH0);
                push_inst(&mut code, enc_ubfm_w(SCRATCH0, SCRATCH0, 0, 15)); // uxth w9, w9 (0x5300_3D29)
                write_vreg_from(&mut code, &plan, pool, spill_word_base, dst, SCRATCH0);
            }

            MirInst::SliceLoadByte { dst, slice, index } => {
                read_vreg_into(&mut code, &plan, pool, spill_word_base, slice, SCRATCH0); // w9 = slice
                read_vreg_into(&mut code, &plan, pool, spill_word_base, index, SCRATCH1); // w10 = index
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
                write_vreg_from(&mut code, &plan, pool, spill_word_base, dst, SCRATCH0);
            }

            MirInst::MoveReg { dst, src } => {
                if let Some(is_f64) = plan
                    .vreg_float_kind(dst)
                    .or_else(|| plan.vreg_float_kind(src))
                {
                    fp::emit_fp_move_reg(&mut code, &plan, fp_spill_slot8_base, is_f64, dst, src);
                } else if plan.is_wide_vreg(dst) || plan.is_wide_vreg(src) {
                    wide64::emit_wide_move_reg(&mut code, &plan, pool, spill_word_base, dst, src);
                } else if dst != src {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            read_vreg_into(&mut code, &plan, pool, spill_word_base, src, phys_of(pool, idx));
                        }
                        RegLocation::Spill(s) => {
                            let rs = read_vreg(&mut code, &plan, pool, spill_word_base, src, SCRATCH0);
                            emit_str_sp_word(
                                &mut code,
                                rs,
                                spill_word_offset(&plan, spill_word_base, s),
                            );
                        }
                    }
                }
            }

            MirInst::BinOp { op, dst, lhs, rhs } => {
                let rl = read_vreg(&mut code, &plan, pool, spill_word_base, lhs, SCRATCH0);
                let rr = read_vreg(&mut code, &plan, pool, spill_word_base, rhs, SCRATCH1);
                let (rd, spill_slot) = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                    RegLocation::Spill(s) => (SCRATCH0, Some(s)),
                };

                match op {
                    BinaryOp::UDiv
                    | BinaryOp::URem
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe
                    | BinaryOp::UShr => sys::emit_unsigned_binop(&mut code, op, rd, rl, rr),
                    _ => emit_binop_alu(&mut code, op, rd, rl, rr),
                }

                if let Some(s) = spill_slot {
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(&mut code, rd, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            &mut code,
                            rd,
                            spill_word_offset(&plan, spill_word_base, s),
                        );
                    }
                }
            }

            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let (rd, spill_slot) = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                    RegLocation::Spill(s) => (SCRATCH0, Some(s)),
                };

                let base_word = agg_word_base + (base_slot as usize);
                if !has_index {
                    emit_ldr_sp_word(&mut code, rd, base_word);
                } else {
                    read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, SCRATCH1);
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
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(&mut code, rd, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            &mut code,
                            rd,
                            spill_word_offset(&plan, spill_word_base, s),
                        );
                    }
                }
            }

            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let rs = read_vreg(&mut code, &plan, pool, spill_word_base, src, SCRATCH2);
                let base_word = agg_word_base + (base_slot as usize);
                if !has_index {
                    emit_str_sp_word(&mut code, rs, base_word);
                } else {
                    read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, SCRATCH1);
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
                            push_inst(&mut code, enc_add_x_imm12(SCRATCH0, SCRATCH0, step as u16));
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
                arg_start,
                arg_count,
                ..
            } => {
                let callee_name = mf
                    .callees
                    .get(callee_idx as usize)
                    .cloned()
                    .unwrap_or_default();
                fp::emit_mixed_call(
                    &mut code,
                    &mut relocs,
                    &plan,
                    pool,
                    fp_spill_slot8_base,
                    spill_word_base,
                    agg_word_base,
                    callee_name,
                    dst,
                    mf.call_args(arg_start, arg_count),
                );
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
                        read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, 1);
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
                        read_vreg_into(&mut code, &plan, pool, spill_word_base, size_reg, 0);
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
                            read_vreg_into(&mut code, &plan, pool, spill_word_base, idx_reg, 0);
                        }
                        sys::emit_m2b_sys_intrinsic(&mut code, &mut relocs, agg_word_base, op);
                    }
                }
                write_vreg_from(&mut code, &plan, pool, spill_word_base, dst, 0);
            }

            MirInst::VecOp(vop) => match vop {
                MirVecOp::GetUnchecked { .. }
                | MirVecOp::SetUnchecked { .. }
                | MirVecOp::GetSlotField { .. }
                | MirVecOp::SetSlotField { .. } => sys::emit_fast_vec_op(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    vop,
                ),
                _ => emit_vec_op(
                    &mut code,
                    &mut relocs,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    &mf.strings,
                    vop,
                ),
            },

            MirInst::PrintInt { src, newline } => {
                read_vreg_into(&mut code, &plan, pool, spill_word_base, src, 0);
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
                if plan.is_wide_vreg(cond_reg) {
                    let rt = read_vreg_64(&mut code, &plan, pool, spill_word_base, cond_reg, SCRATCH0);
                    let inst_offset = code.len();
                    push_inst(&mut code, enc_cbz_x(rt, 0));
                    patches.push(BranchPatch {
                        inst_offset,
                        target_label,
                        kind: BranchKind::CbzX { rt },
                    });
                } else {
                    let rt = read_vreg(&mut code, &plan, pool, spill_word_base, cond_reg, SCRATCH0);
                    let inst_offset = code.len();
                    push_inst(&mut code, enc_cbz_w(rt, 0));
                    patches.push(BranchPatch {
                        inst_offset,
                        target_label,
                        kind: BranchKind::Cbz { rt },
                    });
                }
            }

            MirInst::Ret { src } => {
                if let Some(is_f64) = plan.vreg_float_kind(src) {
                    fp::read_fp_vreg_into(&mut code, &plan, fp_spill_slot8_base, is_f64, src, 0);
                } else {
                    read_vreg_into_64(&mut code, &plan, pool, spill_word_base, src, 0);
                }
                emit_epilogue_and_ret(&mut code);
            }

            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
                    match param_table.loc_of(param_idx) {
                        fp::AapcsParamLoc::GpReg(reg) => {
                            push_inst(&mut code, enc_str_x_uoff(reg, SCRATCH0, 0));
                        }
                        fp::AapcsParamLoc::FpReg(_) => {
                            push_inst(&mut code, enc_str_x_uoff(31, SCRATCH0, 0));
                        }
                        fp::AapcsParamLoc::Stack(stack_slot) => {
                            let stack_byte_off = frame_bytes + stack_slot * 8;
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
                        }
                    }
                }
                MirPtrOp::CopyFromPtr {
                    dst_slot,
                    ptr_slot,
                    slot_count,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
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
                            emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
                            push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                        }
                    }
                }
                MirPtrOp::CopyToPtr {
                    ptr_slot,
                    src_slot,
                    slot_count,
                } => {
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    for k in 0..slot_count {
                        let src_word = agg_word_base + src_slot as usize + k as usize;
                        emit_ldr_sp_word(&mut code, SCRATCH2, src_word);
                        if src_word >= 4096 {
                            emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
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
                        read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, SCRATCH2);
                        push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                        push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH1, agg_word_base, base_slot);
                    if has_index {
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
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
                        read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, SCRATCH2);
                        push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                        push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, src_ptr_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    let mut rem = (word_offset as usize) * 4;
                    while rem > 0 {
                        let step = rem.min(4092);
                        push_inst(&mut code, enc_add_x_imm12(SCRATCH1, SCRATCH1, step as u16));
                        rem -= step;
                    }
                    if has_index {
                        push_inst(&mut code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, 2));
                    }
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, dst_ptr_slot);
                    push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
                MirPtrOp::AddrOfVecElem {
                    ptr_slot,
                    vec_slot,
                    index_reg,
                    stride_slots,
                } => {
                    read_vreg_into(&mut code, &plan, pool, spill_word_base, index_reg, SCRATCH2);
                    push_inst(&mut code, enc_cmp_w_imm12(SCRATCH2, 0));
                    push_inst(&mut code, enc_csel_w(SCRATCH2, SCRATCH2, 31, 0xA));
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, vec_slot);
                    push_inst(&mut code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
                    emit_load_imm_w(&mut code, SCRATCH0, (stride_slots.max(1) as i32) * 4);
                    push_inst(
                        &mut code,
                        enc_umaddl(SCRATCH1, SCRATCH2, SCRATCH0, SCRATCH1),
                    );
                    emit_agg_addr_x(&mut code, SCRATCH0, agg_word_base, ptr_slot);
                    push_inst(&mut code, enc_str_x_uoff(SCRATCH1, SCRATCH0, 0));
                }
                MirPtrOp::OffsetBytes { .. }
                | MirPtrOp::LoadFromPtrBytes { .. }
                | MirPtrOp::StoreToPtrBytes { .. }
                | MirPtrOp::LoadFloatFromPtr { .. }
                | MirPtrOp::StoreFloatToPtr { .. }
                | MirPtrOp::StackLoadBytes { .. }
                | MirPtrOp::StackStoreBytes { .. }
                | MirPtrOp::PtrFromInt { .. }
                | MirPtrOp::PtrToInt { .. }
                | MirPtrOp::CopyPtrSlot { .. } => {
                    ptr::emit_byte_ptr_op(
                        &mut code,
                        &plan,
                        pool,
                        fp_spill_slot8_base,
                        spill_word_base,
                        agg_word_base,
                        &mf.ptr_offsets,
                        pop,
                    );
                }
            },
            MirInst::FloatOp(fop) => fp::emit_float_op(
                &mut code,
                &mut relocs,
                &plan,
                pool,
                fp_spill_slot8_base,
                spill_word_base,
                agg_word_base,
                frame_bytes,
                &param_table,
                &mf.float_consts,
                fop,
            ),
            MirInst::LoadImm64 { dst, lo, hi } => {
                wide64::emit_load_imm64(&mut code, &plan, pool, spill_word_base, dst, lo, hi);
            }
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                wide64::emit_binop64(&mut code, &plan, pool, spill_word_base, op, dst, lhs, rhs);
            }
            MirInst::IntCvt {
                dst,
                src,
                src_bits,
                dst_bits,
                signed,
            } => {
                wide64::emit_int_cvt(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    dst,
                    src,
                    src_bits,
                    dst_bits,
                    signed,
                );
            }
            MirInst::LoadParam64 { dst, param_idx } => {
                wide64::emit_load_param64(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    frame_bytes,
                    &param_table,
                    dst,
                    param_idx,
                );
            }
            MirInst::StackLoad64 {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                wide64::emit_stack_load64(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                );
            }
            MirInst::StackStore64 {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                wide64::emit_stack_store64(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                );
            }
            MirInst::PrintInt64 {
                src,
                signed,
                newline,
            } => {
                wide64::emit_print_int64(
                    &mut code,
                    &mut relocs,
                    &plan,
                    pool,
                    spill_word_base,
                    src,
                    signed,
                    newline,
                );
            }
            MirInst::AtomicOp(aop) => {
                atomic::emit_atomic_op(
                    &mut code,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    aop,
                );
            }
            MirInst::InlineAsm { spec_idx } => {
                let spec = &mf.inline_asms[spec_idx as usize];
                asm::emit_inline_asm(&mut code, &plan, pool, spill_word_base, spec);
            }
            MirInst::Intrinsic(iop) => {
                ptr::emit_intrinsic_op(
                    &mut code,
                    &mut relocs,
                    &plan,
                    pool,
                    spill_word_base,
                    agg_word_base,
                    iop,
                );
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                let op_wide = plan.is_wide_vreg(dst)
                    || plan.is_wide_vreg(true_val)
                    || plan.is_wide_vreg(false_val);
                let rc = if plan.is_wide_vreg(cond_reg) {
                    read_vreg_64(&mut code, &plan, pool, spill_word_base, cond_reg, SCRATCH0)
                } else {
                    read_vreg(&mut code, &plan, pool, spill_word_base, cond_reg, SCRATCH0)
                };
                let rn = if op_wide {
                    read_vreg_64(&mut code, &plan, pool, spill_word_base, true_val, SCRATCH1)
                } else {
                    read_vreg(&mut code, &plan, pool, spill_word_base, true_val, SCRATCH1)
                };
                let rm = if op_wide {
                    read_vreg_64(&mut code, &plan, pool, spill_word_base, false_val, SCRATCH2)
                } else {
                    read_vreg(&mut code, &plan, pool, spill_word_base, false_val, SCRATCH2)
                };
                if plan.is_wide_vreg(cond_reg) {
                    push_inst(&mut code, enc_cmp_x_imm12(rc, 0));
                } else {
                    push_inst(&mut code, enc_cmp_w_imm12(rc, 0));
                }
                let (rd, spill_slot) = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                    RegLocation::Spill(s) => (SCRATCH0, Some(s)),
                };
                push_inst(
                    &mut code,
                    if op_wide {
                        enc_csel_x(rd, rn, rm, 0x1)
                    } else {
                        enc_csel_w(rd, rn, rm, 0x1)
                    },
                );
                if let Some(s) = spill_slot {
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(&mut code, rd, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            &mut code,
                            rd,
                            spill_word_offset(&plan, spill_word_base, s),
                        );
                    }
                }
            }
        }
        pc += 1;
    }

    if !matches!(mf.insts.last(), Some(MirInst::Ret { .. })) {
        push_inst(&mut code, enc_movz_w(0, 0, 0));
        emit_epilogue_and_ret(&mut code);
    }

    patch_branches(&mut code, &label_offsets, &patches);

    ObjectCode {
        symbol_name: mf.symbol_name.clone(),
        code,
        relocs,
        strings: mf.strings.clone(),
        regalloc: plan,
    }
}

#[cfg(test)]
mod fp_tests;
#[cfg(test)]
mod tests;
