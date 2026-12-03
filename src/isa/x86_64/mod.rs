//! # DP5a `isa::x86_64` -- Native x86-64 Machine-Code Encoder (Win64 & SysV64 Dual ABI)
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, and top-level `crate::isa`
//! contracts. Isolated from `syntax`, `sema`, `aarch64`, `link`, `emit`, and `service`.

use crate::core::{AbiKind, BinaryOp, IsaKind};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{LinearScanRegAlloc, RegAllocPlan, RegLocation};
use crate::mir::{
    MirFloatOp, MirFunction, MirInst, MirPtrOp, MirVecOp, SysIntrinsic, MAX_CALL_ARGS,
};
use std::collections::{HashMap, HashSet};

mod enc;
mod fp;
mod ptr;
mod sys;

use enc::*;

/// Visits all GP virtual register reads and definitions of a single MIR instruction.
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

/// Builds a direct stack-spill allocation plan for `-O0` compilation.
fn build_spill_only_plan(mir: &[MirInst]) -> RegAllocPlan {
    let has_calls = mir.iter().any(|inst| {
        matches!(
            inst,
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
    let mut spill_slots = 0usize;
    for vreg in 0..=max_vreg {
        if !fp_vregs.contains_key(&(vreg as u16)) && (seen_use[vreg] || seen_def[vreg]) {
            locations.insert(vreg as u16, RegLocation::Spill(spill_slots as u16));
            spill_slots += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots,
        phys_assigned_count: 0,
        spilled_count: spill_slots,
        fp_locations,
        used_fp_pool_indices: Vec::new(),
        fp_spill_slots,
        fp_vregs,
        ..Default::default()
    }
}

/// Collects virtual registers read without any defining instruction (e.g. implicit unit `Ret { src: 0 }`).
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

/// Encodes a single `MirFunction` into self-contained x86-64 `ObjectCode`.
pub fn emit_object(mf: &MirFunction, abi: AbiKind, regalloc_o2: bool) -> ObjectCode {
    let mut plan = if regalloc_o2 {
        LinearScanRegAlloc::allocate(&mf.insts, IsaKind::X86_64)
    } else {
        build_spill_only_plan(&mf.insts)
    };
    if regalloc_o2 {
        ensure_o2_ptr_vregs(&mf.insts, &mut plan);
    }
    emit_object_with_plan(mf, abi, regalloc_o2, plan)
}

fn emit_object_with_plan(
    mf: &MirFunction,
    abi: AbiKind,
    regalloc_o2: bool,
    plan: RegAllocPlan,
) -> ObjectCode {
    let has_calls = plan.has_calls;
    let pool: &[PhysReg] = if has_calls { &CALL_POOL } else { &LEAF_POOL };

    let saved_regs: Vec<PhysReg> = plan
        .used_pool_indices
        .iter()
        .filter_map(|&idx| pool.get(idx as usize).copied())
        .filter(|r| r.callee_saved)
        .collect();
    let saved_xmms = fp::compute_win64_saved_xmms(abi, &plan);
    let call_save_xmms = fp::compute_sysv_call_saved_xmms(abi, &plan);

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

    let param_regs = arg_regs(abi);
    let param_table = fp::ParamAbiTable::scan(&mf.insts);
    let has_stack_params = param_table.has_stack_params(&mf.insts, abi, param_regs);
    let extra_out_slots = fp::max_call_extra_out_slots(&mf.insts, abi, param_regs, &plan);

    let pushed_cs = saved_regs.len();
    let spill_slots = plan.spill_slots;
    let has_fp_frame =
        plan.fp_spill_slots > 0 || !saved_xmms.is_empty() || !call_save_xmms.is_empty();
    let omit_frame = !has_calls
        && !has_stack_params
        && pushed_cs == 0
        && spill_slots == 0
        && agg_slots == 0
        && !has_fp_frame;

    let shadow = if has_calls && abi == AbiKind::Win64 {
        32usize
    } else {
        0usize
    };
    let cs_bytes = (pushed_cs * 8) as i32;
    let gp_spill_end = cs_bytes as usize + spill_slots * 4;
    let fp_spill_base = if has_fp_frame {
        (gp_spill_end + 7) & !7
    } else {
        gp_spill_end
    };
    let fp_spill_end = fp_spill_base + plan.fp_spill_slots * 8;
    let xmm_save_base = if has_fp_frame {
        (fp_spill_end + 15) & !15
    } else {
        fp_spill_end
    };
    let xmm_save_end = xmm_save_base + saved_xmms.len() * 16;
    let call_xmm_base = if has_fp_frame {
        (xmm_save_end + 7) & !7
    } else {
        xmm_save_end
    };
    let call_xmm_end = call_xmm_base + call_save_xmms.len() * 8;
    let agg_end = call_xmm_end + agg_slots * 4;
    let effective_spill_slots = (call_xmm_end - cs_bytes as usize) / 4;

    let local_bytes = (agg_end - cs_bytes as usize) + shadow + extra_out_slots * 8;
    let total_unaligned = pushed_cs * 8 + local_bytes;
    let aligned_total = (total_unaligned + 15) & !15;
    let sub_rsp = if omit_frame {
        0
    } else {
        aligned_total - pushed_cs * 8
    };
    let layout = fp::FrameLayout {
        cs_bytes,
        fp_spill_base,
        xmm_save_base,
        call_xmm_base,
        agg_end,
    };

    let undef_vregs = collect_undef_read_vregs(&mf.insts, &plan.fp_vregs);
    let mut use_counts = vec![0u16; max_vreg_in(&mf.insts, &plan.fp_vregs) + 1];
    for &inst in &mf.insts {
        visit_inst_vregs(
            inst,
            &plan.fp_vregs,
            |r| use_counts[r as usize] = use_counts[r as usize].saturating_add(1),
            |_| {},
        );
    }

    let share_epilogue = !omit_frame && (!saved_regs.is_empty() || !saved_xmms.is_empty());
    let mut short_pcs: HashSet<usize> = HashSet::new();
    let mut code = Vec::with_capacity(mf.insts.len() * 8 + 32);
    let mut relocs = Vec::new();

    for pass in 0..2 {
        code.clear();
        relocs.clear();
        let mut label_offsets: HashMap<u16, usize> = HashMap::new();
        let mut fixups: Vec<BranchFixup> = Vec::new();
        let mut epilogue_fixups: Vec<(usize, usize)> = Vec::new();

        // 1. Emit 16-byte-aligned stack frame prologue (with Win64 32B shadow space when non-leaf).
        if !omit_frame {
            code.push(0x55); // push rbp
            code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
            for &reg in &saved_regs {
                emit_push64(&mut code, reg);
            }
            emit_sub_rsp(&mut code, sub_rsp);
            if !saved_xmms.is_empty() {
                fp::emit_save_xmms_win64(&mut code, &layout, &saved_xmms);
            }
        }

        // Zero-initialize any virtual registers read before an explicit definition.
        for &vreg in &undef_vregs {
            match plan.loc_of(vreg) {
                RegLocation::Phys(idx) => emit_mov_reg_imm32(&mut code, pool[idx as usize], 0),
                RegLocation::Spill(slot) => {
                    if !omit_frame {
                        emit_store_rbp_imm32(&mut code, spill_disp(cs_bytes, slot), 0);
                    }
                }
            }
        }

    // 2. Encode each MIR instruction sequentially (with O2 condition-branch peephole fusion).
    let mut pc = 0usize;
    while pc < mf.insts.len() {
        let inst = mf.insts[pc];

        // Peephole Branch Fusion: fuse single-use `BinOp(cmp) + JumpIfZero` into direct `cmp + jcc`.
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
                        load_vreg(&mut code, &plan, pool, cs_bytes, EAX, lhs);
                        load_vreg(&mut code, &plan, pool, cs_bytes, ECX, rhs);
                        let inv_jcc = match op {
                            BinaryOp::Eq => 0x85, // jne
                            BinaryOp::Ne => 0x84, // je
                            BinaryOp::Lt => 0x8D, // jge
                            BinaryOp::Le => 0x8F, // jg
                            BinaryOp::Gt => 0x8E, // jle
                            BinaryOp::Ge => 0x8C, // jl
                            _ => sys::unsigned_inv_jcc(op).unwrap(),
                        };
                        code.extend_from_slice(&[0x39, 0xC8]); // cmp eax, ecx
                        emit_branch(
                            &mut code,
                            &label_offsets,
                            &mut fixups,
                            &short_pcs,
                            pc,
                            target_label,
                            Some(inv_jcc),
                        );
                        pc += 2;
                        continue;
                    }
                }
            }
        }

        match inst {
            MirInst::LoadImm { dst, imm } => match plan.loc_of(dst) {
                RegLocation::Phys(idx) => emit_mov_reg_imm32(&mut code, pool[idx as usize], imm),
                RegLocation::Spill(slot) => {
                    emit_store_rbp_imm32(&mut code, spill_disp(cs_bytes, slot), imm);
                }
            },

            MirInst::LoadParam { dst, param_idx } => {
                match param_table.loc_of(abi, param_idx, param_regs) {
                    fp::ParamSlotLoc::GpReg(preg) => {
                        store_vreg(&mut code, &plan, pool, cs_bytes, dst, preg);
                    }
                    fp::ParamSlotLoc::FpReg(_) => {
                        emit_mov_reg_imm32(&mut code, EAX, 0);
                        store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                    }
                    fp::ParamSlotLoc::Stack(stack_slot) => {
                        let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
                        let disp = 16 + in_shadow + (stack_slot as i32) * 8;
                        emit_load_rbp(&mut code, EAX, disp);
                        store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                    }
                }
            }

            MirInst::LoadByteSlice { dst, str_idx } => {
                code.push(0xB8); // mov eax, imm32
                let imm_off = code.len();
                code.extend_from_slice(&0u32.to_le_bytes());
                relocs.push(CodeReloc {
                    call_offset: imm_off,
                    target: RelocTarget::ByteSliceHandle { str_idx },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::SliceLen { dst, src } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                code.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x00, 0x00]); // and eax, 0xFFFF
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::SliceLoadByte { dst, slice, index } => {
                // Scratch registers `rax`, `rcx`, `rdx` are disjoint from both `LEAF_POOL` and `CALL_POOL`.
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, slice);
                load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index);
                code.extend_from_slice(&[
                    0x0F, 0xB7, 0xD0, // movzx edx, ax        ; edx = len (slice & 0xFFFF)
                    0x39, 0xD1, // cmp ecx, edx         ; unsigned compare index vs len
                    0x73, 0x00, // jae .out_of_bounds   ; disp8 patched below
                ]);
                let jae_after = code.len();
                code.extend_from_slice(&[
                    0xC1, 0xE8, 0x10, // shr eax, 16          ; eax = rodata_off_u16
                    0x01, 0xC8, // add eax, ecx         ; rax = zero-extended (rodata_off + index)
                ]);
                let lea_start_off = code.len();
                code.extend_from_slice(&[0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00]); // lea rcx, [rip + 0]
                relocs.push(CodeReloc {
                    call_offset: lea_start_off,
                    target: RelocTarget::ImageBaseAddr,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                code.extend_from_slice(&[
                    0x0F, 0xB6, 0x04, 0x01, // movzx eax, byte ptr [rcx + rax]
                    0xEB, 0x02, // jmp .done (+2)
                ]);
                let oob_pos = code.len();
                code[jae_after - 1] = (oob_pos - jae_after) as u8;
                code.extend_from_slice(&[0x31, 0xC0]); // .out_of_bounds: xor eax, eax
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::MoveReg { dst, src } => {
                if let Some(is_f64) = plan
                    .vreg_float_kind(dst)
                    .or_else(|| plan.vreg_float_kind(src))
                {
                    fp::emit_fp_move_reg(&mut code, &plan, &layout, is_f64, dst, src);
                } else if dst != src {
                    match (plan.loc_of(dst), plan.loc_of(src)) {
                        (RegLocation::Phys(d), RegLocation::Phys(s)) => {
                            emit_mov_rr32(&mut code, pool[d as usize], pool[s as usize]);
                        }
                        (RegLocation::Phys(d), RegLocation::Spill(s)) => {
                            emit_load_rbp(&mut code, pool[d as usize], spill_disp(cs_bytes, s));
                        }
                        (RegLocation::Spill(d), RegLocation::Phys(s)) => {
                            emit_store_rbp(&mut code, spill_disp(cs_bytes, d), pool[s as usize]);
                        }
                        (RegLocation::Spill(d), RegLocation::Spill(s)) => {
                            if d != s {
                                emit_load_rbp(&mut code, EAX, spill_disp(cs_bytes, s));
                                emit_store_rbp(&mut code, spill_disp(cs_bytes, d), EAX);
                            }
                        }
                    }
                }
            }

            MirInst::BinOp { op, dst, lhs, rhs } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, lhs);
                load_vreg(&mut code, &plan, pool, cs_bytes, ECX, rhs);
                match op {
                    BinaryOp::UDiv
                    | BinaryOp::URem
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe
                    | BinaryOp::UShr => sys::emit_unsigned_binop(&mut code, op),
                    _ => emit_binop_alu(&mut code, op),
                }
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let disp = layout.agg_slot_disp(base_slot);
                if has_index {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                    code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                    if (-128..=127).contains(&disp) {
                        code.extend_from_slice(&[0x8B, 0x44, 0x8D, disp as i8 as u8]);
                    } else {
                        code.extend_from_slice(&[0x8B, 0x84, 0x8D]); // mov eax, [rbp + rcx*4 + disp32]
                        code.extend_from_slice(&disp.to_le_bytes());
                    }
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                } else {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            emit_load_rbp(&mut code, pool[idx as usize], disp);
                        }
                        RegLocation::Spill(slot) => {
                            emit_load_rbp(&mut code, EAX, disp);
                            emit_store_rbp(&mut code, spill_disp(cs_bytes, slot), EAX);
                        }
                    }
                }
            }

            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let disp = layout.agg_slot_disp(base_slot);
                if has_index {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                    code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                    if (-128..=127).contains(&disp) {
                        code.extend_from_slice(&[0x89, 0x44, 0x8D, disp as i8 as u8]);
                    } else {
                        code.extend_from_slice(&[0x89, 0x84, 0x8D]); // mov [rbp + rcx*4 + disp32], eax
                        code.extend_from_slice(&disp.to_le_bytes());
                    }
                } else {
                    match plan.loc_of(src) {
                        RegLocation::Phys(idx) => {
                            emit_store_rbp(&mut code, disp, pool[idx as usize]);
                        }
                        RegLocation::Spill(slot) => {
                            emit_load_rbp(&mut code, EAX, spill_disp(cs_bytes, slot));
                            emit_store_rbp(&mut code, disp, EAX);
                        }
                    }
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
                    abi,
                    &plan,
                    pool,
                    &layout,
                    param_regs,
                    shadow,
                    &call_save_xmms,
                    callee_name,
                    dst,
                    &args,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
                );
            }

            MirInst::SysCall { dst, op } => {
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_save_xmms(&mut code, &layout, &call_save_xmms);
                }
                match op {
                    SysIntrinsic::FsWrite {
                        path_str,
                        content_str,
                    } => {
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let lea2 = emit_lea_arg1_rip(&mut code, abi);
                        let content_len = mf
                            .strings
                            .get(content_str as usize)
                            .map(|s| s.len())
                            .unwrap_or(0) as i32;
                        emit_mov_reg_imm32(&mut code, param_regs[2], content_len);
                        let call_offset = emit_call_rel32(&mut code);
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsWrite {
                                path_str,
                                content_str,
                            },
                            addr_load_offset: Some(lea1),
                            aux_addr_load_offset: Some(lea2),
                        });
                    }
                    SysIntrinsic::FsSize { path_str } => {
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let call_offset = emit_call_rel32(&mut code);
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsSize { path_str },
                            addr_load_offset: Some(lea1),
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::FsReadByte {
                        path_str,
                        index_reg,
                    } => {
                        load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[1], index_reg);
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let call_offset = emit_call_rel32(&mut code);
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsReadByte { path_str },
                            addr_load_offset: Some(lea1),
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::OsAllocPage { size_reg } => {
                        load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[0], size_reg);
                        let call_offset = emit_call_rel32(&mut code);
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
                        sys::emit_m2b_sys_intrinsic(
                            &mut code,
                            &mut relocs,
                            abi,
                            &plan,
                            pool,
                            cs_bytes,
                            effective_spill_slots,
                            agg_slots,
                            param_regs,
                            op,
                        );
                    }
                }
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_restore_xmms(&mut code, &layout, &call_save_xmms);
                }
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::VecOp(vop) => {
                let saves_xmm = !call_save_xmms.is_empty()
                    && matches!(
                        vop,
                        MirVecOp::Push { .. }
                            | MirVecOp::PushSlots { .. }
                            | MirVecOp::PushByte { .. }
                            | MirVecOp::PrintDynStr { .. }
                            | MirVecOp::AllocZero { .. }
                            | MirVecOp::Free { .. }
                    );
                if saves_xmm {
                    fp::emit_sysv_call_save_xmms(&mut code, &layout, &call_save_xmms);
                }
                emit_vec_op(
                    &mut code,
                    &mut relocs,
                    abi,
                    &plan,
                    pool,
                    cs_bytes,
                    effective_spill_slots,
                    agg_slots,
                    &mf.strings,
                    vop,
                );
                if saves_xmm {
                    fp::emit_sysv_call_restore_xmms(&mut code, &layout, &call_save_xmms);
                }
            }

            MirInst::PrintInt { src, newline } => {
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_save_xmms(&mut code, &layout, &call_save_xmms);
                }
                load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[0], src);
                let call_offset = emit_call_rel32(&mut code);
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
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_restore_xmms(&mut code, &layout, &call_save_xmms);
                }
            }

            MirInst::PrintStr { str_idx, newline } => {
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_save_xmms(&mut code, &layout, &call_save_xmms);
                }
                let base_len = mf
                    .strings
                    .get(str_idx as usize)
                    .map(|s| s.len())
                    .unwrap_or(0);
                let byte_len = (base_len + usize::from(newline)) as i32;
                let lea_off = emit_lea_arg0_rip(&mut code, abi);
                if (1..=127).contains(&byte_len) && !param_regs[1].ext {
                    code.push(0x6A);
                    code.push(byte_len as u8);
                    emit_pop64(&mut code, param_regs[1]);
                } else {
                    emit_mov_reg_imm32(&mut code, param_regs[1], byte_len);
                }
                let call_offset = emit_call_rel32(&mut code);
                relocs.push(CodeReloc {
                    call_offset,
                    target: RelocTarget::RuntimePrintStr { str_idx, newline },
                    addr_load_offset: Some(lea_off),
                    aux_addr_load_offset: None,
                });
                if !call_save_xmms.is_empty() {
                    fp::emit_sysv_call_restore_xmms(&mut code, &layout, &call_save_xmms);
                }
            }

            MirInst::Label(lbl) => {
                label_offsets.insert(lbl, code.len());
            }

            MirInst::Jump(target_label) => {
                // Skip unconditional jump when it targets an immediately following label.
                let falls_through = mf.insts[pc + 1..]
                    .iter()
                    .take_while(|i| matches!(i, MirInst::Label(_)))
                    .any(|i| matches!(i, MirInst::Label(l) if *l == target_label));
                if !falls_through {
                    emit_branch(
                        &mut code,
                        &label_offsets,
                        &mut fixups,
                        &short_pcs,
                        pc,
                        target_label,
                        None,
                    );
                }
            }

            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                match plan.loc_of(cond_reg) {
                    RegLocation::Phys(idx) => emit_test_rr32(&mut code, pool[idx as usize]),
                    RegLocation::Spill(slot) => {
                        emit_cmp_rbp_zero(&mut code, spill_disp(cs_bytes, slot));
                    }
                }
                emit_branch(
                    &mut code,
                    &label_offsets,
                    &mut fixups,
                    &short_pcs,
                    pc,
                    target_label,
                    Some(0x84),
                );
            }

            MirInst::Ret { src } => {
                if let Some(is_f64) = plan.vreg_float_kind(src) {
                    fp::load_fp_vreg(&mut code, &plan, &layout, is_f64, fp::XMM0, src);
                } else {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                }
                if share_epilogue && pc + 1 < mf.insts.len() {
                    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                    let next_ip = code.len();
                    epilogue_fixups.push((next_ip - 4, next_ip));
                } else {
                    for (disp_offset, next_ip) in epilogue_fixups.drain(..) {
                        let rel = (code.len() as isize - next_ip as isize) as i32;
                        code[disp_offset..disp_offset + 4].copy_from_slice(&rel.to_le_bytes());
                    }
                    if !omit_frame && !saved_xmms.is_empty() {
                        fp::emit_restore_xmms_win64(&mut code, &layout, &saved_xmms);
                    }
                    emit_epilogue(&mut code, omit_frame, &saved_regs, sub_rsp);
                }
            }

            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::LoadParamPtr {
                    ptr_slot,
                    param_idx,
                } => {
                    let ptr_disp = layout.agg_slot_disp(ptr_slot);
                    match param_table.loc_of(abi, param_idx, param_regs) {
                        fp::ParamSlotLoc::GpReg(preg) => {
                            let rex = 0x48 | if preg.ext { 0x04 } else { 0 };
                            code.extend_from_slice(&[rex, 0x89]); // mov [rbp + ptr_disp], preg64
                            emit_rbp_disp(&mut code, preg.hw, ptr_disp);
                        }
                        fp::ParamSlotLoc::FpReg(_) => {
                            code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x89]);
                            emit_rbp_disp(&mut code, EAX.hw, ptr_disp);
                        }
                        fp::ParamSlotLoc::Stack(stack_slot) => {
                            let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
                            let param_disp = 16 + in_shadow + (stack_slot as i32) * 8;
                            code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + param_disp]
                            emit_rbp_disp(&mut code, EAX.hw, param_disp);
                            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + ptr_disp], rax
                            emit_rbp_disp(&mut code, EAX.hw, ptr_disp);
                        }
                    }
                }
                MirPtrOp::CopyFromPtr {
                    dst_slot,
                    ptr_slot,
                    slot_count,
                } => {
                    let preserve_r10 = !has_calls
                        && regalloc_o2
                        && plan.used_pool_indices.contains(&0);
                    if preserve_r10 {
                        emit_push64(&mut code, R10D);
                    }
                    let ptr_disp = layout.agg_slot_disp(ptr_slot);
                    code.extend_from_slice(&[0x4C, 0x8B]); // mov r10, [rbp + ptr_disp]
                    emit_rbp_disp(&mut code, R10D.hw, ptr_disp);
                    for k in 0..slot_count {
                        let off = (k as i32) * 4;
                        if off == 0 {
                            code.extend_from_slice(&[0x41, 0x8B, 0x02]); // mov eax, [r10]
                        } else if off <= 127 {
                            code.extend_from_slice(&[0x41, 0x8B, 0x42, off as u8]);
                        } else {
                            code.extend_from_slice(&[0x41, 0x8B, 0x82]);
                            code.extend_from_slice(&off.to_le_bytes());
                        }
                        let ddisp = layout.agg_slot_disp(dst_slot + k);
                        emit_store_rbp(&mut code, ddisp, EAX);
                    }
                    if preserve_r10 {
                        emit_pop64(&mut code, R10D);
                    }
                }
                MirPtrOp::CopyToPtr {
                    ptr_slot,
                    src_slot,
                    slot_count,
                } => {
                    let preserve_r10 = !has_calls
                        && regalloc_o2
                        && plan.used_pool_indices.contains(&0);
                    if preserve_r10 {
                        emit_push64(&mut code, R10D);
                    }
                    let ptr_disp = layout.agg_slot_disp(ptr_slot);
                    code.extend_from_slice(&[0x4C, 0x8B]); // mov r10, [rbp + ptr_disp]
                    emit_rbp_disp(&mut code, R10D.hw, ptr_disp);
                    for k in 0..slot_count {
                        let sdisp = layout.agg_slot_disp(src_slot + k);
                        emit_load_rbp(&mut code, EAX, sdisp);
                        let off = (k as i32) * 4;
                        if off == 0 {
                            code.extend_from_slice(&[0x41, 0x89, 0x02]); // mov [r10], eax
                        } else if off <= 127 {
                            code.extend_from_slice(&[0x41, 0x89, 0x42, off as u8]);
                        } else {
                            code.extend_from_slice(&[0x41, 0x89, 0x82]);
                            code.extend_from_slice(&off.to_le_bytes());
                        }
                    }
                    if preserve_r10 {
                        emit_pop64(&mut code, R10D);
                    }
                }
                MirPtrOp::AddrOfSlot {
                    ptr_slot,
                    base_slot,
                    index_reg,
                    has_index,
                } => {
                    let sdisp = layout.agg_slot_disp(base_slot);
                    let pdisp = layout.agg_slot_disp(ptr_slot);
                    if !has_index {
                        code.extend_from_slice(&[0x48, 0x8D]); // lea rax, [rbp + sdisp]
                        emit_rbp_disp(&mut code, EAX.hw, sdisp);
                    } else {
                        load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                        code.extend_from_slice(&[0x31, 0xC9, 0x85, 0xC0, 0x0F, 0x48, 0xC1]); // xor ecx, ecx; test eax, eax; cmovs eax, ecx
                        code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                        if (-128..=127).contains(&sdisp) {
                            code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x8D, sdisp as i8 as u8]);
                        } else {
                            code.extend_from_slice(&[0x48, 0x8D, 0x84, 0x8D]);
                            code.extend_from_slice(&sdisp.to_le_bytes());
                        }
                    }
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + pdisp], rax
                    emit_rbp_disp(&mut code, EAX.hw, pdisp);
                }
                MirPtrOp::OffsetPtr {
                    dst_ptr_slot,
                    src_ptr_slot,
                    word_offset,
                    index_reg,
                    has_index,
                } => {
                    let src_pdisp = layout.agg_slot_disp(src_ptr_slot);
                    let dst_pdisp = layout.agg_slot_disp(dst_ptr_slot);
                    let byte_off = (word_offset as i32) * 4;
                    if !has_index {
                        code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + src_pdisp]
                        emit_rbp_disp(&mut code, EAX.hw, src_pdisp);
                        if byte_off != 0 {
                            if byte_off <= 127 {
                                code.extend_from_slice(&[0x48, 0x8D, 0x40, byte_off as u8]);
                            } else {
                                code.extend_from_slice(&[0x48, 0x8D, 0x80]);
                                code.extend_from_slice(&byte_off.to_le_bytes());
                            }
                        }
                    } else {
                        load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                        code.extend_from_slice(&[0x31, 0xC0, 0x85, 0xC9, 0x0F, 0x48, 0xC8]); // xor eax, eax; test ecx, ecx; cmovs ecx, eax
                        code.extend_from_slice(&[0x48, 0x63, 0xC9]); // movsxd rcx, ecx
                        code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + src_pdisp]
                        emit_rbp_disp(&mut code, EAX.hw, src_pdisp);
                        if byte_off == 0 {
                            code.extend_from_slice(&[0x48, 0x8D, 0x04, 0x88]); // lea rax, [rax + rcx*4]
                        } else if byte_off <= 127 {
                            code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x88, byte_off as u8]);
                        } else {
                            code.extend_from_slice(&[0x48, 0x8D, 0x84, 0x88]);
                            code.extend_from_slice(&byte_off.to_le_bytes());
                        }
                    }
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + dst_pdisp], rax
                    emit_rbp_disp(&mut code, EAX.hw, dst_pdisp);
                }
                MirPtrOp::AddrOfVecElem {
                    ptr_slot,
                    vec_slot,
                    index_reg,
                    stride_slots,
                } => {
                    let vdisp = layout.agg_slot_disp(vec_slot);
                    let pdisp = layout.agg_slot_disp(ptr_slot);
                    let elem_bytes = (stride_slots.max(1) as i32) * 4;
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                    code.extend_from_slice(&[0x31, 0xC9, 0x85, 0xC0, 0x0F, 0x48, 0xC1]); // clamp non-neg
                    code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                    if elem_bytes <= 127 {
                        code.extend_from_slice(&[0x48, 0x6B, 0xC9, elem_bytes as u8]); // imul rcx, rcx, imm8
                    } else {
                        code.extend_from_slice(&[0x48, 0x69, 0xC9]); // imul rcx, rcx, imm32
                        code.extend_from_slice(&elem_bytes.to_le_bytes());
                    }
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + vdisp]
                    emit_rbp_disp(&mut code, EAX.hw, vdisp);
                    code.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + pdisp], rax
                    emit_rbp_disp(&mut code, EAX.hw, pdisp);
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
                    ptr::emit_byte_ptr_op(&mut code, &plan, pool, &layout, pop);
                }
            },
            MirInst::FloatOp(fop) => fp::emit_float_op(
                &mut code,
                &mut relocs,
                abi,
                &plan,
                pool,
                &layout,
                param_regs,
                &param_table,
                &call_save_xmms,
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
                unreachable!("Wave A3 x86_64 lowering is not wired in T0");
            }
        }
        pc += 1;
    }

    if !matches!(mf.insts.last(), Some(MirInst::Ret { .. })) {
        emit_mov_reg_imm32(&mut code, EAX, 0);
        for (disp_offset, next_ip) in epilogue_fixups.drain(..) {
            let rel = (code.len() as isize - next_ip as isize) as i32;
            code[disp_offset..disp_offset + 4].copy_from_slice(&rel.to_le_bytes());
        }
        if !omit_frame && !saved_xmms.is_empty() {
            fp::emit_restore_xmms_win64(&mut code, &layout, &saved_xmms);
        }
        emit_epilogue(&mut code, omit_frame, &saved_regs, sub_rsp);
    }

    if pass == 0 {
        let mut found_short = false;
        for fixup in &fixups {
            if !fixup.is_short {
                if let Some(&target_off) = label_offsets.get(&fixup.target_label) {
                    let rel = target_off as isize - fixup.next_ip as isize;
                    if (0..=127).contains(&rel) && short_pcs.insert(fixup.pc) {
                        found_short = true;
                    }
                }
            }
        }
        if found_short {
            continue;
        }
    }

    // 3. Patch local branch displacements (`rel8` or `rel32 = target_offset - next_ip`).
    for fixup in fixups {
        if let Some(&target_off) = label_offsets.get(&fixup.target_label) {
            let rel = (target_off as isize - fixup.next_ip as isize) as i32;
            if fixup.is_short {
                debug_assert!((-128..=127).contains(&rel));
                code[fixup.disp_offset] = rel as i8 as u8;
            } else {
                code[fixup.disp_offset..fixup.disp_offset + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }
    }
    break;
    }

    ObjectCode {
        symbol_name: mf.symbol_name.clone(),
        code,
        relocs,
        strings: mf.strings.clone(),
        regalloc: plan,
    }
}

#[cfg(test)]
mod tests;
