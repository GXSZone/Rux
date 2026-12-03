use super::enc::BranchFixup;
use super::fp::FrameLayout;
use crate::core::AbiKind;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{MirAtomicOp, MirFloatOp, MirFunction, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp, SysIntrinsic};
use std::collections::{HashMap, HashSet};

pub(super) fn try_finish_or_patch_branches(
    pass: usize,
    code: &mut [u8],
    fixups: Vec<BranchFixup>,
    label_offsets: &HashMap<u16, usize>,
    short_pcs: &mut HashSet<usize>,
) -> bool {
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
            return false;
        }
    }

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
    true
}

pub(super) struct X64FrameMetrics {
    pub(super) omit_frame: bool,
    pub(super) shadow: usize,
    pub(super) cs_bytes: i32,
    pub(super) effective_spill_slots: usize,
    pub(super) sub_rsp: usize,
    pub(super) layout: FrameLayout,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_frame_metrics(
    abi: AbiKind,
    plan: &RegAllocPlan,
    has_calls: bool,
    has_stack_params: bool,
    pushed_cs: usize,
    saved_xmms_len: usize,
    call_save_xmms_len: usize,
    agg_slots: usize,
    extra_out_slots: usize,
) -> X64FrameMetrics {
    let spill_slots = plan.spill_slots;
    let has_fp_frame =
        plan.fp_spill_slots > 0 || saved_xmms_len > 0 || call_save_xmms_len > 0;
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
    let gp_spill_stride = if plan.has_64bit_vreg { 8 } else { 4 };
    let gp_spill_end = cs_bytes as usize + spill_slots * gp_spill_stride;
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
    let xmm_save_end = xmm_save_base + saved_xmms_len * 16;
    let call_xmm_base = if has_fp_frame {
        (xmm_save_end + 7) & !7
    } else {
        xmm_save_end
    };
    let call_xmm_end = call_xmm_base + call_save_xmms_len * 8;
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
    let layout = FrameLayout {
        cs_bytes,
        fp_spill_base,
        xmm_save_base,
        call_xmm_base,
        agg_end,
    };
    X64FrameMetrics {
        omit_frame,
        shadow,
        cs_bytes,
        effective_spill_slots,
        sub_rsp,
        layout,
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
            MirInst::FnAddr { dst_slot, .. } => Some(dst_slot as usize + 2),
            MirInst::CallIndirect { fn_ptr_slot, .. } => Some(fn_ptr_slot as usize + 2),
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
