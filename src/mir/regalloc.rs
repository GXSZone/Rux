//! # DP4 `mir::regalloc` — Poletto-Sarkar Linear-Scan Register Allocator
//!
//! Parameterized solely by `(IsaKind, has_calls)` with loop back-edge live-range extension.

use crate::core::IsaKind;
use crate::mir::{MirInst, MirVecOp, SysIntrinsic, MAX_CALL_ARGS};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegLocation {
    Phys(u8),
    Spill(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveInterval {
    pub vreg: u16,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RegAllocPlan {
    pub has_calls: bool,
    pub locations: HashMap<u16, RegLocation>,
    pub used_pool_indices: Vec<u8>,
    pub spill_slots: usize,
    pub phys_assigned_count: usize,
    pub spilled_count: usize,
}

impl RegAllocPlan {
    #[inline]
    pub fn loc_of(&self, vreg: u16) -> RegLocation {
        self.locations
            .get(&vreg)
            .copied()
            .unwrap_or(RegLocation::Spill(0))
    }
}

pub struct LinearScanRegAlloc;

impl LinearScanRegAlloc {
    /// Allocates physical registers or spill slots:
    /// - `x86_64`: 7 regs for leaf (`r10d, r11d, ebx, r12d..r15d`), 5 callee-saved for non-leaf (`ebx, r12d..r15d`)
    /// - `AArch64`: 10 regs for leaf (`w12..w15, w19..w24`), 6 callee-saved for non-leaf (`w19..w24`)
    pub fn allocate(mir: &[MirInst], isa: IsaKind) -> RegAllocPlan {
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
            )
        });
        let pool_size = match (isa, has_calls) {
            (IsaKind::X86_64, false) => 7,
            (IsaKind::X86_64, true) => 5,
            (IsaKind::AArch64, false) => 10,
            (IsaKind::AArch64, true) => 6,
        };

        let mut intervals = Self::live_intervals(mir);
        intervals.sort_by_key(|iv| (iv.start, iv.vreg));

        let mut free_regs: Vec<u8> = (0..pool_size as u8).rev().collect();
        let mut active: Vec<(LiveInterval, u8)> = Vec::new();
        let mut locations = HashMap::new();
        let mut used_mask = 0u32;
        let mut next_spill = 0u16;
        let mut phys_assigned_count = 0usize;
        let mut spilled_count = 0usize;

        for cur in &intervals {
            active.retain(|&(iv, pr)| {
                if iv.end < cur.start {
                    free_regs.push(pr);
                    false
                } else {
                    true
                }
            });
            free_regs.sort_by(|a, b| b.cmp(a));

            if let Some(pr) = free_regs.pop() {
                locations.insert(cur.vreg, RegLocation::Phys(pr));
                used_mask |= 1u32 << pr;
                phys_assigned_count += 1;
                active.push((*cur, pr));
                active.sort_by_key(|(iv, _)| iv.end);
            } else if let Some(&(cand, cpr)) = active.last() {
                if cand.end > cur.end {
                    active.pop();
                    let s = next_spill;
                    next_spill = next_spill.saturating_add(1);
                    locations.insert(cand.vreg, RegLocation::Spill(s));
                    phys_assigned_count = phys_assigned_count.saturating_sub(1);
                    spilled_count += 1;

                    locations.insert(cur.vreg, RegLocation::Phys(cpr));
                    phys_assigned_count += 1;
                    active.push((*cur, cpr));
                    active.sort_by_key(|(iv, _)| iv.end);
                } else {
                    let s = next_spill;
                    next_spill = next_spill.saturating_add(1);
                    locations.insert(cur.vreg, RegLocation::Spill(s));
                    spilled_count += 1;
                }
            } else {
                let s = next_spill;
                next_spill = next_spill.saturating_add(1);
                locations.insert(cur.vreg, RegLocation::Spill(s));
                spilled_count += 1;
            }
        }

        let used_pool_indices = (0..pool_size as u8)
            .filter(|&i| (used_mask & (1u32 << i)) != 0)
            .collect();

        RegAllocPlan {
            has_calls,
            locations,
            used_pool_indices,
            spill_slots: next_spill as usize,
            phys_assigned_count,
            spilled_count,
        }
    }

    fn live_intervals(mir: &[MirInst]) -> Vec<LiveInterval> {
        let mut bounds: HashMap<u16, (usize, usize)> = HashMap::new();
        let mut lbl_pos = HashMap::new();
        let mut loops = Vec::new();

        for (i, &inst) in mir.iter().enumerate() {
            if let MirInst::Label(l) = inst {
                lbl_pos.insert(l, i);
            }
        }

        let mut touch = |r: u16, p: usize| {
            bounds
                .entry(r)
                .and_modify(|(s, e)| {
                    if p < *s {
                        *s = p;
                    }
                    if p > *e {
                        *e = p;
                    }
                })
                .or_insert((p, p));
        };

        for (i, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. } => touch(dst, i),
                MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                    touch(src, i);
                    touch(dst, i);
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    touch(slice, i);
                    touch(index, i);
                    touch(dst, i);
                }
                MirInst::BinOp { dst, lhs, rhs, .. } => {
                    touch(lhs, i);
                    touch(rhs, i);
                    touch(dst, i);
                }
                MirInst::StackLoad {
                    dst,
                    index_reg,
                    has_index,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(dst, i);
                }
                MirInst::StackStore {
                    index_reg,
                    has_index,
                    src,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(src, i);
                }
                MirInst::Call {
                    dst,
                    args,
                    arg_count,
                    ptr_arg_mask,
                    ..
                } => {
                    for (idx, a) in args
                        .iter()
                        .take((arg_count as usize).min(MAX_CALL_ARGS))
                        .enumerate()
                    {
                        if (ptr_arg_mask & (1u16 << idx)) == 0 {
                            touch(*a, i);
                        }
                    }
                    touch(dst, i);
                }
                MirInst::PtrOp(pop) => match pop {
                    crate::mir::MirPtrOp::AddrOfSlot {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::OffsetPtr {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                        touch(index_reg, i);
                    }
                    _ => {}
                },
                MirInst::SysCall { dst, op } => {
                    match op {
                        SysIntrinsic::FsReadByte { index_reg, .. } => touch(index_reg, i),
                        SysIntrinsic::OsAllocPage { size_reg } => touch(size_reg, i),
                        SysIntrinsic::CliArgAt { idx_reg, .. } => touch(idx_reg, i),
                        _ => {}
                    }
                    touch(dst, i);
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
                        touch(val_reg, i);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        touch(index_reg, i);
                        touch(dst, i);
                    }
                    MirVecOp::Set {
                        index_reg, val_reg, ..
                    } => {
                        touch(index_reg, i);
                        touch(val_reg, i);
                    }
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => {
                        touch(index_reg, i);
                    }
                },
                MirInst::PrintInt { src, .. } | MirInst::Ret { src } => touch(src, i),
                MirInst::Jump(l) => {
                    if let Some(&t) = lbl_pos.get(&l) {
                        if t <= i {
                            loops.push((t, i));
                        }
                    }
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => {
                    touch(cond_reg, i);
                    if let Some(&t) = lbl_pos.get(&target_label) {
                        if t <= i {
                            loops.push((t, i));
                        }
                    }
                }
                MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::FloatOp(_) => {}
            }
        }

        let mut out: Vec<LiveInterval> = bounds
            .into_iter()
            .map(|(vreg, (start, end))| LiveInterval { vreg, start, end })
            .collect();
        for iv in &mut out {
            loop {
                let mut ext = false;
                for &(ls, le) in &loops {
                    if iv.start <= ls && iv.end >= ls && iv.end < le {
                        iv.end = le;
                        ext = true;
                    }
                }
                if !ext {
                    break;
                }
            }
        }
        out
    }
}
