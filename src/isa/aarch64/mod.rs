//! # DP5b `isa::aarch64` -- Native AArch64 (ARMv8-A A64) Machine-Code Encoder
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, and top-level `crate::isa`
//! contracts. Isolated from `syntax`, `sema`, `x86_64`, `link`, `emit`, and `service`.

mod enc;
mod fp;
mod ptr;
mod sys;
mod verifier;
mod verifier_fp;
pub use enc::*;
pub use verifier::{Arm64ExecReport, Arm64VerifierVm};

use enc::{
    emit_agg_addr_x, emit_binop_alu, emit_ldr_sp_word, emit_load_imm_w, emit_sp_add, emit_sp_sub,
    emit_str_sp_word, emit_vec_op, enc_add_x_from_sp_imm12, enc_add_x_imm12, enc_add_x_lsl,
    enc_b, enc_b_cond, enc_cbz_w, enc_cmp_w_imm12, enc_cmp_w_reg, enc_csel_w, enc_ldr_w_uoff,
    enc_ldr_x_sp, enc_ldr_x_uoff, enc_ldrb_w_uoff, enc_str_w_uoff, enc_str_x_sp, enc_str_x_uoff,
    enc_ubfm_w, enc_umaddl, patch_branches, phys_of, push_inst, read_vreg, read_vreg_into,
    write_vreg_from, BranchKind, BranchPatch, SCRATCH0, SCRATCH1, SCRATCH2,
};
#[cfg(test)]
use enc::enc_mov_w;

use crate::core::{BinaryOp, IsaKind};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{LinearScanRegAlloc, RegAllocPlan, RegLocation};
use crate::mir::{
    MirFloatOp, MirFunction, MirInst, MirPtrOp, MirVecOp, SysIntrinsic, MAX_CALL_ARGS,
};
use std::collections::HashMap;

/// Leaf-function register pool (10 registers): `w12..w15` (caller-saved) + `w19..w24` (callee-saved).
const LEAF_POOL: [(u8, bool); 10] = [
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

fn visit_inst_vregs(
    inst: MirInst,
    fp_vregs: &HashMap<u16, bool>,
    mut on_read: impl FnMut(u16),
    mut on_def: impl FnMut(u16),
) {
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. } => on_def(dst),
        MirInst::MoveReg { dst, src } => {
            if !fp_vregs.contains_key(&dst) && !fp_vregs.contains_key(&src) {
                on_read(src);
                on_def(dst);
            }
        }
        MirInst::SliceLen { dst, src } => {
            on_read(src);
            on_def(dst);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            on_read(slice);
            on_read(index);
            on_def(dst);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } => {
            on_read(lhs);
            on_read(rhs);
            on_def(dst);
        }
        MirInst::StackLoad {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_def(dst);
        }
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_read(src);
        }
        MirInst::Call {
            dst,
            args,
            arg_count,
            ptr_arg_mask,
            ..
        } => {
            for (idx, &a) in args
                .iter()
                .take((arg_count as usize).min(MAX_CALL_ARGS))
                .enumerate()
            {
                if (ptr_arg_mask & (1u16 << idx)) == 0 && !fp_vregs.contains_key(&a) {
                    on_read(a);
                }
            }
            if !fp_vregs.contains_key(&dst) {
                on_def(dst);
            }
        }
        MirInst::PtrOp(pop) => match pop {
            MirPtrOp::AddrOfSlot {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::OffsetPtr {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::AddrOfVecElem { index_reg, .. }
            | MirPtrOp::OffsetBytes {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::StoreToPtrBytes { src: index_reg, .. }
            | MirPtrOp::StackStoreBytes { src: index_reg, .. }
            | MirPtrOp::PtrFromInt {
                addr_reg: index_reg,
                ..
            } => on_read(index_reg),
            MirPtrOp::LoadFromPtrBytes { dst, .. }
            | MirPtrOp::StackLoadBytes { dst, .. }
            | MirPtrOp::PtrToInt { dst, .. } => on_def(dst),
            _ => {}
        },
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => on_read(index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => on_read(size_reg),
                SysIntrinsic::CliArgAt { idx_reg, .. } => on_read(idx_reg),
                SysIntrinsic::FsWrite { .. }
                | SysIntrinsic::FsSize { .. }
                | SysIntrinsic::FsReadAll { .. }
                | SysIntrinsic::CliArgCount { .. }
                | SysIntrinsic::AssertFail { .. } => {}
            }
            on_def(dst);
        }
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Init { .. }
            | MirVecOp::InitStaticStr { .. }
            | MirVecOp::PopOption { .. }
            | MirVecOp::PushSlots { .. }
            | MirVecOp::PrintDynStr { .. }
            | MirVecOp::AllocZero { .. }
            | MirVecOp::Free { .. } => {}
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                on_read(val_reg)
            }
            MirVecOp::Get { dst, index_reg, .. } | MirVecOp::GetByte { dst, index_reg, .. } => {
                on_read(index_reg);
                on_def(dst);
            }
            MirVecOp::Set {
                index_reg, val_reg, ..
            } => {
                on_read(index_reg);
                on_read(val_reg);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                on_read(index_reg);
            }
        },
        MirInst::PrintInt { src, .. } => on_read(src),
        MirInst::Ret { src } => {
            if !fp_vregs.contains_key(&src) {
                on_read(src);
            }
        }
        MirInst::JumpIfZero { cond_reg, .. } => on_read(cond_reg),
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::Cmp { dst, .. } => on_def(dst),
            MirFloatOp::Cvt { kind, dst, src } => {
                if !fp::cvt_src_is_float(kind) {
                    on_read(src);
                }
                if fp::cvt_dst_float_kind(kind).is_none() {
                    on_def(dst);
                }
            }
            MirFloatOp::StackLoad {
                index_reg,
                has_index: true,
                ..
            }
            | MirFloatOp::StackStore {
                index_reg,
                has_index: true,
                ..
            } => on_read(index_reg),
            _ => {}
        },
        MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => {}
        MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => on_def(dst),
        MirInst::BinOp64 { dst, lhs, rhs, .. } => { on_read(lhs); on_read(rhs); on_def(dst); }
        MirInst::IntCvt { dst, src, .. } => { on_read(src); on_def(dst); }
        MirInst::StackLoad64 { dst, index_reg, has_index, .. } => {
            if has_index { on_read(index_reg); }
            on_def(dst);
        }
        MirInst::StackStore64 { index_reg, has_index, src, .. } => {
            if has_index { on_read(index_reg); }
            on_read(src);
        }
        MirInst::PrintInt64 { src, .. } => on_read(src),
        MirInst::AtomicOp(aop) => match aop {
            crate::mir::MirAtomicOp::Load { dst, .. } => on_def(dst),
            crate::mir::MirAtomicOp::Store { val_reg, .. } => on_read(val_reg),
            crate::mir::MirAtomicOp::Swap { dst, val_reg, .. }
            | crate::mir::MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                on_read(val_reg);
                on_def(dst);
            }
            crate::mir::MirAtomicOp::Cas { dst_old, dst_ok, expected_reg, new_reg, .. } => {
                on_read(expected_reg);
                on_read(new_reg);
                on_def(dst_old);
                on_def(dst_ok);
            }
            crate::mir::MirAtomicOp::Fence { .. } => {}
        },
        MirInst::InlineAsm { .. } => {}
    }
}

fn max_vreg_in(mir: &[MirInst], fp_vregs: &HashMap<u16, bool>) -> usize {
    let mut max_r = 0usize;
    let mut max_w = 0usize;
    for &inst in mir {
        visit_inst_vregs(
            inst,
            fp_vregs,
            |r| max_r = max_r.max(r as usize),
            |d| max_w = max_w.max(d as usize),
        );
    }
    max_r.max(max_w)
}

fn build_o0_plan(mir: &[MirInst]) -> RegAllocPlan {
    let has_calls = mir.iter().any(|i| {
        matches!(
            i,
            MirInst::Call { .. }
                | MirInst::SysCall { .. }
                | MirInst::VecOp(
                    MirVecOp::Push { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PushByte { .. }
                        | MirVecOp::PrintDynStr { .. }
                        | MirVecOp::AllocZero { .. }
                        | MirVecOp::Free { .. }
                )
                | MirInst::PrintInt { .. }
                | MirInst::PrintStr { .. }
                | MirInst::FloatOp(MirFloatOp::Print { .. })
        )
    });

    let fp_vregs = fp::collect_fp_vregs(mir);
    let mut fp_keys: Vec<u16> = fp_vregs.keys().copied().collect();
    fp_keys.sort_unstable();
    let mut fp_locations = HashMap::with_capacity(fp_keys.len());
    for (slot, vreg) in fp_keys.iter().enumerate() {
        fp_locations.insert(*vreg, RegLocation::Spill(slot as u16));
    }
    let fp_spill_slots = fp_keys.len();

    let max_vreg = max_vreg_in(mir, &fp_vregs);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            &fp_vregs,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }

    let mut locations = HashMap::new();
    let mut count = 0usize;
    for vreg in 0..=max_vreg {
        if !fp_vregs.contains_key(&(vreg as u16)) && (seen_use[vreg] || seen_def[vreg]) {
            locations.insert(vreg as u16, RegLocation::Spill(count as u16));
            count += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots: count,
        phys_assigned_count: 0,
        spilled_count: count,
        fp_locations,
        used_fp_pool_indices: Vec::new(),
        fp_spill_slots,
        fp_vregs,
        ..Default::default()
    }
}

fn collect_undef_read_vregs(mir: &[MirInst], fp_vregs: &HashMap<u16, bool>) -> Vec<u16> {
    let max_vreg = max_vreg_in(mir, fp_vregs);
    let mut defined = vec![false; max_vreg + 1];
    let mut read = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            fp_vregs,
            |r| read[r as usize] = true,
            |d| defined[d as usize] = true,
        );
    }
    (0..=max_vreg)
        .filter(|&r| !fp_vregs.contains_key(&(r as u16)) && read[r] && !defined[r])
        .map(|r| r as u16)
        .collect()
}

fn ensure_o2_ptr_vregs(mir: &[MirInst], plan: &mut RegAllocPlan) {
    let full_fp = fp::collect_fp_vregs(mir);
    let mut fp_missing: Vec<(u16, bool)> = full_fp
        .into_iter()
        .filter(|(v, _)| !plan.fp_vregs.contains_key(v))
        .collect();
    fp_missing.sort_unstable_by_key(|(v, _)| *v);
    for (v, is_f64) in fp_missing {
        plan.fp_vregs.insert(v, is_f64);
        plan.locations.remove(&v);
        if !plan.fp_locations.contains_key(&v) {
            plan.fp_locations
                .insert(v, RegLocation::Spill(plan.fp_spill_slots as u16));
            plan.fp_spill_slots += 1;
        }
    }

    let max_vreg = max_vreg_in(mir, &plan.fp_vregs);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            &plan.fp_vregs,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }
    for vreg in 0..=max_vreg {
        let v = vreg as u16;
        if (seen_use[vreg] || seen_def[vreg])
            && !plan.fp_vregs.contains_key(&v)
            && !plan.locations.contains_key(&v)
        {
            plan.locations
                .insert(v, RegLocation::Spill(plan.spill_slots as u16));
            plan.spill_slots += 1;
            plan.spilled_count += 1;
        }
    }
}

/// Encodes a single `MirFunction` into self-contained AArch64 `ObjectCode`.
pub fn emit_object(mf: &MirFunction, regalloc_o2: bool) -> ObjectCode {
    let mut plan = if regalloc_o2 {
        LinearScanRegAlloc::allocate(&mf.insts, IsaKind::AArch64)
    } else {
        build_o0_plan(&mf.insts)
    };
    if regalloc_o2 {
        ensure_o2_ptr_vregs(&mf.insts, &mut plan);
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
    let saved_fp_regs = fp::collect_callee_saved_fp_regs(&plan);

    let min_agg_slots = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::StackLoad { base_slot, .. } | MirInst::StackStore { base_slot, .. } => {
                Some(base_slot as usize + 1)
            }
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
                | MirVecOp::Set { base_slot, .. }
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
            MirInst::PtrOp(
                MirPtrOp::OffsetBytes {
                    dst_ptr_slot,
                    src_ptr_slot,
                    ..
                }
                | MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot,
                    src_ptr_slot,
                },
            ) => Some((dst_ptr_slot as usize + 2).max(src_ptr_slot as usize + 2)),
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
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let agg_slots = mf.agg_slots.max(min_agg_slots);

    let param_table = fp::AapcsParamTable::scan(&mf.insts);
    let has_stack_params = param_table.has_stack_params(&mf.insts);
    let extra_out_slots = fp::max_call_extra_out_slots(&mf.insts, &plan);
    let _ = has_stack_params;

    let save_lr = plan.has_calls;
    let saved_reg_count = usize::from(save_lr) + saved_callee_regs.len();
    let fp_save_slot8_base = extra_out_slots + saved_reg_count;
    let fp_spill_slot8_base = fp_save_slot8_base + saved_fp_regs.len();
    let spill_word_base = (fp_spill_slot8_base + plan.fp_spill_slots) * 2;
    let agg_word_base = spill_word_base + plan.spill_slots;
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

    for vreg in collect_undef_read_vregs(&mf.insts, &plan.fp_vregs) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => push_inst(&mut code, enc_movz_w(phys_of(pool, idx), 0, 0)),
            RegLocation::Spill(s) => {
                if frame_bytes > 0 {
                    emit_str_sp_word(&mut code, 31, spill_word_base + (s as usize));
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

    let mut use_counts = vec![0u16; max_vreg_in(&mf.insts, &plan.fp_vregs) + 1];
    for &inst in &mf.insts {
        visit_inst_vregs(
            inst,
            &plan.fp_vregs,
            |r| use_counts[r as usize] = use_counts[r as usize].saturating_add(1),
            |_| {},
        );
    }

    let mut pc = 0usize;
    while pc < mf.insts.len() {
        let inst = mf.insts[pc];

        // Peephole Branch Fusion: fuse single-use `BinOp(cmp) + JumpIfZero` into direct `cmp + b.cond`.
        if regalloc_o2 {
            if let MirInst::BinOp {
                op:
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
            } = inst
            {
                if let Some(&MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                }) = mf.insts.get(pc + 1)
                {
                    if cond_reg == dst && use_counts[dst as usize] == 1 {
                        let rl = read_vreg(&mut code, &plan, pool, spill_word_base, lhs, SCRATCH0);
                        let rr = read_vreg(&mut code, &plan, pool, spill_word_base, rhs, SCRATCH1);
                        let inv_cond = match op {
                            BinaryOp::Eq => 0x1, // NE
                            BinaryOp::Ne => 0x0, // EQ
                            BinaryOp::Lt => 0xA, // GE
                            BinaryOp::Le => 0xC, // GT
                            BinaryOp::Gt => 0xD, // LE
                            BinaryOp::Ge => 0xB, // LT
                            _ => sys::unsigned_inv_cond(op).unwrap(),
                        };
                        push_inst(&mut code, enc_cmp_w_reg(rl, rr));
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
                    emit_str_sp_word(&mut code, SCRATCH0, spill_word_base + (s as usize));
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
                            emit_str_sp_word(&mut code, 31, spill_word_base + (s as usize));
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
                            emit_str_sp_word(&mut code, SCRATCH2, spill_word_base + (s as usize));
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
                } else if dst != src {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            read_vreg_into(&mut code, &plan, pool, spill_word_base, src, phys_of(pool, idx));
                        }
                        RegLocation::Spill(s) => {
                            let rs = read_vreg(&mut code, &plan, pool, spill_word_base, src, SCRATCH0);
                            emit_str_sp_word(&mut code, rs, spill_word_base + (s as usize));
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
                    emit_str_sp_word(&mut code, rd, spill_word_base + (s as usize));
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
                    emit_str_sp_word(&mut code, rd, spill_word_base + (s as usize));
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
                args,
                arg_count,
                ptr_arg_mask,
                deref_arg_mask,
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
                    &args,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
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

            MirInst::VecOp(vop) => emit_vec_op(
                &mut code,
                &mut relocs,
                &plan,
                pool,
                spill_word_base,
                agg_word_base,
                &mf.strings,
                vop,
            ),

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
                let rt = read_vreg(&mut code, &plan, pool, spill_word_base, cond_reg, SCRATCH0);
                let inst_offset = code.len();
                push_inst(&mut code, enc_cbz_w(rt, 0));
                patches.push(BranchPatch {
                    inst_offset,
                    target_label,
                    kind: BranchKind::Cbz { rt },
                });
            }

            MirInst::Ret { src } => {
                if let Some(is_f64) = plan.vreg_float_kind(src) {
                    fp::read_fp_vreg_into(&mut code, &plan, fp_spill_slot8_base, is_f64, src, 0);
                } else {
                    read_vreg_into(&mut code, &plan, pool, spill_word_base, src, 0);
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
            MirInst::LoadImm64 { .. }
            | MirInst::BinOp64 { .. }
            | MirInst::IntCvt { .. }
            | MirInst::LoadParam64 { .. }
            | MirInst::StackLoad64 { .. }
            | MirInst::StackStore64 { .. }
            | MirInst::PrintInt64 { .. }
            | MirInst::AtomicOp(_)
            | MirInst::InlineAsm { .. } => {
                unreachable!("Wave A3 AArch64 lowering is not wired in T0");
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
