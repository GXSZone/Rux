use super::a3_opt::find_max_vreg;
use crate::mir::{call_args_slice, CallArgEntry, MirFloatOp, MirInst, MirPtrOffsetSpec, MirPtrOp, MirVecOp, SysIntrinsic};
use std::collections::{HashMap, HashSet};

pub(super) fn pass_promote_loop_scalar_slots(
    mir: &[MirInst],
    call_args_pool: &[CallArgEntry],
    ptr_offsets: &[MirPtrOffsetSpec],
) -> Vec<MirInst> {
    let mut lbl_pos: HashMap<u16, usize> = HashMap::new();
    let mut has_loop = false;
    for (idx, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(l) => {
                lbl_pos.insert(l, idx);
            }
            MirInst::Jump(l) => {
                if lbl_pos.get(&l).is_some_and(|&pos| pos < idx) {
                    has_loop = true;
                    break;
                }
            }
            _ => {}
        }
    }
    if !has_loop {
        return mir.to_vec();
    }

    let mut forbidden: HashSet<u16> = HashSet::new();
    let mut min_addr_slot: Option<u16> = None;
    let mut s32_slots: HashSet<u16> = HashSet::new();
    let mut s64_slots: HashSet<u16> = HashSet::new();
    let mark_range = |set: &mut HashSet<u16>, base: u16, count: u16| {
        for s in base..base.saturating_add(count.max(1)) {
            set.insert(s);
        }
    };
    let mark_addr = |min_slot: &mut Option<u16>, s: u16| {
        *min_slot = Some(min_slot.map_or(s, |cur| cur.min(s)));
    };

    for &inst in mir {
        match inst {
            MirInst::InlineAsm { .. } => return mir.to_vec(),
            MirInst::VecOp(vop) => match vop {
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
                | MirVecOp::Free { base_slot, .. } => mark_range(&mut forbidden, base_slot, 4),
                MirVecOp::PopOption {
                    base_slot,
                    dst_opt_slot,
                } => {
                    mark_range(&mut forbidden, base_slot, 4);
                    mark_range(&mut forbidden, dst_opt_slot, 4);
                }
                MirVecOp::PushSlots {
                    base_slot,
                    src_slot,
                    stride_slots,
                }
                | MirVecOp::SetSlots {
                    base_slot,
                    src_slot,
                    stride_slots,
                    ..
                } => {
                    mark_range(&mut forbidden, base_slot, 4);
                    mark_range(&mut forbidden, src_slot, stride_slots);
                }
                MirVecOp::GetSlots {
                    dst_slot,
                    base_slot,
                    stride_slots,
                    ..
                } => {
                    mark_range(&mut forbidden, base_slot, 4);
                    mark_range(&mut forbidden, dst_slot, stride_slots);
                }
            },
            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::PtrFromInt { .. } => return mir.to_vec(),
                MirPtrOp::LoadParamPtr { ptr_slot, .. }
                | MirPtrOp::LoadFromPtrBytes { ptr_slot, .. }
                | MirPtrOp::StoreToPtrBytes { ptr_slot, .. }
                | MirPtrOp::LoadFloatFromPtr { ptr_slot, .. }
                | MirPtrOp::StoreFloatToPtr { ptr_slot, .. }
                | MirPtrOp::PtrToInt { ptr_slot, .. } => mark_range(&mut forbidden, ptr_slot, 2),
                MirPtrOp::CopyFromPtr {
                    dst_slot,
                    ptr_slot,
                    slot_count,
                } => {
                    mark_range(&mut forbidden, ptr_slot, 2);
                    mark_range(&mut forbidden, dst_slot, slot_count);
                }
                MirPtrOp::CopyToPtr {
                    ptr_slot,
                    src_slot,
                    slot_count,
                } => {
                    mark_range(&mut forbidden, ptr_slot, 2);
                    mark_range(&mut forbidden, src_slot, slot_count);
                }
                MirPtrOp::AddrOfSlot {
                    ptr_slot,
                    base_slot,
                    ..
                } => {
                    mark_range(&mut forbidden, ptr_slot, 2);
                    mark_addr(&mut min_addr_slot, base_slot);
                }
                MirPtrOp::OffsetPtr {
                    dst_ptr_slot,
                    src_ptr_slot,
                    ..
                }
                | MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot,
                    src_ptr_slot,
                } => {
                    mark_range(&mut forbidden, dst_ptr_slot, 2);
                    mark_range(&mut forbidden, src_ptr_slot, 2);
                }
                MirPtrOp::AddrOfVecElem {
                    ptr_slot, vec_slot, ..
                } => {
                    mark_range(&mut forbidden, ptr_slot, 2);
                    mark_range(&mut forbidden, vec_slot, 4);
                }
                MirPtrOp::OffsetBytes { spec_idx, .. } => {
                    let Some(spec) = ptr_offsets.get(spec_idx as usize) else {
                        return mir.to_vec();
                    };
                    mark_range(&mut forbidden, spec.dst_ptr_slot, 2);
                    mark_range(&mut forbidden, spec.src_ptr_slot, 2);
                }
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
                } => {
                    let s0 = base_slot.saturating_add((byte_offset / 4) as u16);
                    let eb = byte_offset.saturating_add((width_bytes as u32).max(1));
                    let s1 = base_slot.saturating_add(eb.div_ceil(4) as u16);
                    mark_range(&mut forbidden, s0, s1.saturating_sub(s0).max(1));
                }
            },
            MirInst::SysCall { op, .. } => match op {
                SysIntrinsic::FsWrite {
                    path_str,
                    content_str,
                } => {
                    mark_range(&mut forbidden, path_str, 4);
                    mark_range(&mut forbidden, content_str, 4);
                }
                SysIntrinsic::FsSize { path_str } | SysIntrinsic::FsReadByte { path_str, .. } => {
                    mark_range(&mut forbidden, path_str, 4);
                }
                SysIntrinsic::FsReadAll {
                    path_slot,
                    dst_vec_slot,
                    ..
                } => {
                    mark_range(&mut forbidden, path_slot, 4);
                    mark_range(&mut forbidden, dst_vec_slot, 4);
                }
                SysIntrinsic::CliArgAt { dst_str_slot, .. } => {
                    mark_range(&mut forbidden, dst_str_slot, 4);
                }
                SysIntrinsic::CliArgCount { .. }
                | SysIntrinsic::OsAllocPage { .. }
                | SysIntrinsic::AssertFail { .. } => {}
            },
            MirInst::AtomicOp(aop) => match aop {
                crate::mir::MirAtomicOp::Load { ptr_slot, .. }
                | crate::mir::MirAtomicOp::Store { ptr_slot, .. }
                | crate::mir::MirAtomicOp::Swap { ptr_slot, .. }
                | crate::mir::MirAtomicOp::Cas { ptr_slot, .. }
                | crate::mir::MirAtomicOp::Rmw { ptr_slot, .. } => {
                    mark_range(&mut forbidden, ptr_slot, 2)
                }
                crate::mir::MirAtomicOp::Fence { .. } => {}
            },
            MirInst::Intrinsic(iop) => match iop {
                crate::mir::MirIntrinsicOp::MemCopy {
                    dst_ptr_slot,
                    src_ptr_slot,
                    ..
                } => {
                    mark_range(&mut forbidden, dst_ptr_slot, 2);
                    mark_range(&mut forbidden, src_ptr_slot, 2);
                }
                crate::mir::MirIntrinsicOp::MemWriteBytes { dst_ptr_slot, .. } => {
                    mark_range(&mut forbidden, dst_ptr_slot, 2);
                }
                _ => {}
            },
            MirInst::FloatOp(
                MirFloatOp::StackLoad {
                    base_slot,
                    has_index,
                    ..
                }
                | MirFloatOp::StackStore {
                    base_slot,
                    has_index,
                    ..
                },
            ) => {
                mark_range(&mut forbidden, base_slot, 2);
                if has_index {
                    mark_addr(&mut min_addr_slot, base_slot);
                }
            }
            MirInst::FnAddr { dst_slot, .. } | MirInst::VTableAddr { dst_slot, .. } => {
                mark_range(&mut forbidden, dst_slot, 2);
            }
            MirInst::VTableLoadMethod {
                dst_fn_slot,
                vtable_ptr_slot,
                ..
            } => {
                mark_range(&mut forbidden, dst_fn_slot, 2);
                mark_range(&mut forbidden, vtable_ptr_slot, 2);
            }
            MirInst::CallIndirect {
                fn_ptr_slot,
                arg_start,
                arg_count,
                ..
            } => {
                mark_range(&mut forbidden, fn_ptr_slot, 2);
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if entry.is_stack_slot() {
                        mark_range(&mut forbidden, entry.reg_or_slot, 2);
                        if !entry.is_deref() {
                            mark_addr(&mut min_addr_slot, entry.reg_or_slot);
                        }
                    }
                }
            }
            MirInst::Call {
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallExtern {
                arg_start,
                arg_count,
                ..
            } => {
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if entry.is_stack_slot() {
                        mark_range(&mut forbidden, entry.reg_or_slot, 2);
                        if !entry.is_deref() {
                            mark_addr(&mut min_addr_slot, entry.reg_or_slot);
                        }
                    }
                }
            }
            MirInst::StackLoad {
                base_slot,
                has_index,
                ..
            }
            | MirInst::StackStore {
                base_slot,
                has_index,
                ..
            } => {
                if has_index {
                    mark_range(&mut forbidden, base_slot, 1);
                    mark_addr(&mut min_addr_slot, base_slot);
                } else {
                    s32_slots.insert(base_slot);
                }
            }
            MirInst::StackLoad64 {
                base_slot,
                has_index,
                ..
            }
            | MirInst::StackStore64 {
                base_slot,
                has_index,
                ..
            } => {
                if has_index {
                    mark_range(&mut forbidden, base_slot, 2);
                    mark_addr(&mut min_addr_slot, base_slot);
                } else {
                    s64_slots.insert(base_slot);
                }
            }
            _ => {}
        }
    }

    let slot_ok = |s: u16, forbid: &HashSet<u16>, min_addr: Option<u16>| {
        !forbid.contains(&s) && min_addr.is_none_or(|m| s < m)
    };
    let mut next_reg = find_max_vreg(mir, call_args_pool).saturating_add(1);
    let mut map32: HashMap<u16, u16> = HashMap::new();
    let mut map64: HashMap<u16, u16> = HashMap::new();

    let mut s32_sorted: Vec<u16> = s32_slots.iter().copied().collect();
    s32_sorted.sort_unstable();
    for s in s32_sorted {
        if slot_ok(s, &forbidden, min_addr_slot)
            && !s64_slots.contains(&s)
            && (s == 0 || !s64_slots.contains(&(s - 1)))
        {
            map32.insert(s, next_reg);
            next_reg = next_reg.saturating_add(1);
        }
    }

    let mut s64_sorted: Vec<u16> = s64_slots.iter().copied().collect();
    s64_sorted.sort_unstable();
    for s in s64_sorted {
        if slot_ok(s, &forbidden, min_addr_slot)
            && slot_ok(s + 1, &forbidden, min_addr_slot)
            && !s32_slots.contains(&s)
            && !s32_slots.contains(&(s + 1))
            && (s == 0 || !s64_slots.contains(&(s - 1)))
            && !s64_slots.contains(&(s + 1))
        {
            map64.insert(s, next_reg);
            next_reg = next_reg.saturating_add(1);
        }
    }

    if map32.is_empty() && map64.is_empty() {
        return mir.to_vec();
    }

    let insert_pos = mir
        .iter()
        .take_while(|i| {
            matches!(
                i,
                MirInst::LoadParam { .. }
                    | MirInst::LoadParam64 { .. }
                    | MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. })
                    | MirInst::FloatOp(MirFloatOp::LoadParam { .. })
            )
        })
        .count();

    let mut out = Vec::with_capacity(mir.len() + map32.len() + map64.len());
    let mut init32: Vec<u16> = map32.values().copied().collect();
    init32.sort_unstable();
    let mut init64: Vec<u16> = map64.values().copied().collect();
    init64.sort_unstable();

    for (idx, &inst) in mir.iter().enumerate() {
        if idx == insert_pos {
            for r in &init32 {
                out.push(MirInst::LoadImm { dst: *r, imm: 0 });
            }
            for r in &init64 {
                out.push(MirInst::LoadImm64 { dst: *r, lo: 0, hi: 0 });
            }
        }
        match inst {
            MirInst::StackLoad {
                dst,
                base_slot,
                has_index: false,
                ..
            } if map32.contains_key(&base_slot) => {
                out.push(MirInst::MoveReg {
                    dst,
                    src: map32[&base_slot],
                });
            }
            MirInst::StackStore {
                base_slot,
                has_index: false,
                src,
                ..
            } if map32.contains_key(&base_slot) => {
                out.push(MirInst::MoveReg {
                    dst: map32[&base_slot],
                    src,
                });
            }
            MirInst::StackLoad64 {
                dst,
                base_slot,
                has_index: false,
                ..
            } if map64.contains_key(&base_slot) => {
                out.push(MirInst::MoveReg {
                    dst,
                    src: map64[&base_slot],
                });
            }
            MirInst::StackStore64 {
                base_slot,
                has_index: false,
                src,
                ..
            } if map64.contains_key(&base_slot) => {
                out.push(MirInst::MoveReg {
                    dst: map64[&base_slot],
                    src,
                });
            }
            other => out.push(other),
        }
    }
    out
}
