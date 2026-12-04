//! Loop and branch optimizations for `mir::opt` with [`OptCostBudget`] gating:
//! - Cost-gated scalar loop unrolling (`pass_short_loop_unroll_with_budget`)
//! - Inlining cost-budget gating (`inline_fits_cost_budget`)
//! - Loop-invariant code motion (LICM) for constants, unmodified stack loads, and pure ALU ops
//! - Bounds-check elimination (BCE): `MirVecOp::{Get, Set}` -> `{GetUnchecked, SetUnchecked}`
//! - Branchless `MirInst::Select` conversion for small pure 32-bit ALU diamonds

use super::a3_opt::{compute_live_out, find_max_vreg, inst_defined_vregs, visit_inst_uses};
pub(super) use super::bce::pass_bce;
use super::OptCostBudget;
use crate::core::BinaryOp;
use crate::mir::vm::MirVm;
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, MirAsmSpec, MirFloatOp, MirInst,
    MirIntrinsicOp, MirOptStats, MirPtrOffsetSpec, MirPtrOp, MirVecOp,
};
use std::collections::{HashMap, HashSet};

const LEGACY_PURE_ALU_MAX_ITERS: usize = 40;
const LEGACY_PURE_ALU_MAX_FN_INSTS: usize = 32;
const MAX_UNROLL_EXPANDED_INSTS: usize = 450;
const MAX_FN_INSTS_AFTER_UNROLL: usize = 2_000;
const MAX_LICM_CONSTS_PER_LOOP: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AffVal {
    Unknown,
    Const(i32),
    IvPlus(i32),
}

/// Evaluates whether inlining a callee of `callee_insts` into a caller with `caller_growth`
/// fits within `budget` without causing binary bloat.
#[allow(dead_code)]
#[inline]
pub(super) fn inline_fits_cost_budget(
    callee_insts: usize,
    caller_growth: usize,
    is_always: bool,
    budget: &OptCostBudget,
) -> bool {
    if is_always {
        return caller_growth.saturating_add(callee_insts) <= MAX_FN_INSTS_AFTER_UNROLL;
    }
    callee_insts <= budget.max_inline_callee_insts
        && caller_growth.saturating_add(callee_insts) <= budget.max_fn_growth_insts
}

pub(super) fn label_positions_and_refs(mir: &[MirInst]) -> (Vec<usize>, Vec<usize>) {
    let mut max_lbl = 0u16;
    for &inst in mir {
        if let MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } = inst {
            max_lbl = max_lbl.max(l);
        }
    }
    let cap = max_lbl as usize + 1;
    let (mut pos, mut refs) = (vec![usize::MAX; cap], vec![0usize; cap]);
    for (idx, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(l) => pos[l as usize] = idx,
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => refs[l as usize] += 1,
            _ => {}
        }
    }
    (pos, refs)
}

pub(super) fn find_natural_loops(mir: &[MirInst], lbl_pos: &[usize]) -> Vec<(usize, usize, u16)> {
    let mut loops = Vec::new();
    for (back_idx, &inst) in mir.iter().enumerate() {
        if let MirInst::Jump(l) = inst {
            let head = lbl_pos.get(l as usize).copied().unwrap_or(usize::MAX);
            if head < back_idx {
                loops.push((head, back_idx, l));
            }
        }
    }
    loops
}

pub(super) fn has_external_jump_into_loop(
    mir: &[MirInst],
    lbl_pos: &[usize],
    head: usize,
    back: usize,
) -> bool {
    for (idx, &inst) in mir.iter().enumerate() {
        if idx >= head && idx <= back {
            continue;
        }
        if let MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } = inst {
            let target = lbl_pos.get(l as usize).copied().unwrap_or(usize::MAX);
            if target >= head && target <= back {
                return true;
            }
        }
    }
    false
}

pub(super) fn collect_block_entry_consts(mir: &[MirInst], before_idx: usize) -> HashMap<u16, i32> {
    let mut start = 0usize;
    for i in (0..before_idx).rev() {
        if matches!(
            mir[i],
            MirInst::Label(_) | MirInst::Jump(_) | MirInst::JumpIfZero { .. } | MirInst::Ret { .. }
                | MirInst::InlineAsm { .. } | MirInst::Intrinsic(MirIntrinsicOp::Abort)
                | MirInst::StdRt { op: crate::mir::StdRtOp::PanicAbort | crate::mir::StdRtOp::UnwindRaise, .. }
        ) {
            start = i + 1;
            break;
        }
    }
    let mut consts = HashMap::new();
    for &inst in &mir[start..before_idx] {
        match inst {
            MirInst::LoadImm { dst, imm } => { consts.insert(dst, imm); }
            MirInst::MoveReg { dst, src } => {
                if let Some(&v) = consts.get(&src) { consts.insert(dst, v); } else { consts.remove(&dst); }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                if let (Some(&lv), Some(&rv)) = (consts.get(&lhs), consts.get(&rhs)) {
                    consts.insert(dst, MirVm::eval_binop(op, lv, rv));
                } else {
                    consts.remove(&dst);
                }
            }
            other => {
                for d in inst_defined_vregs(other, None) { consts.remove(&d); }
            }
        }
    }
    consts
}

pub(super) fn collect_modified_vregs(slice: &[MirInst]) -> HashSet<u16> {
    let mut mods = HashSet::new();
    for &inst in slice {
        for d in inst_defined_vregs(inst, None) {
            mods.insert(d);
        }
    }
    mods
}

fn inst_safe_for_unroll(inst: MirInst) -> bool {
    match inst {
        MirInst::LoadImm { .. } | MirInst::MoveReg { .. } | MirInst::Select { .. }
        | MirInst::BinOp { .. } | MirInst::LoadImm64 { .. } | MirInst::BinOp64 { .. }
        | MirInst::IntCvt { .. } => true,
        MirInst::StackLoad { has_index, .. } | MirInst::StackStore { has_index, .. }
        | MirInst::StackLoad64 { has_index, .. } | MirInst::StackStore64 { has_index, .. } => !has_index,
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::Print { .. } => false,
            MirFloatOp::StackLoad { has_index, .. } | MirFloatOp::StackStore { has_index, .. } => !has_index,
            _ => true,
        },
        _ => false,
    }
}

fn is_pure_reg_32_fn(mir: &[MirInst]) -> bool {
    mir.len() <= LEGACY_PURE_ALU_MAX_FN_INSTS
        && mir.iter().all(|&inst| {
            matches!(
                inst,
                MirInst::LoadImm { .. } | MirInst::LoadParam { .. } | MirInst::MoveReg { .. }
                    | MirInst::Select { .. } | MirInst::BinOp { .. } | MirInst::Label(_)
                    | MirInst::Jump(_) | MirInst::JumpIfZero { .. } | MirInst::Ret { .. }
            )
        })
}

fn try_analyze_short_loop(
    mir: &[MirInst],
    lbl_pos: &[usize],
    lbl_refs: &[usize],
    head: usize,
    back: usize,
    l_head: u16,
    iter_cap: usize,
) -> Option<(usize, usize, u16, usize)> {
    if lbl_refs.get(l_head as usize).copied().unwrap_or(0) != 1
        || has_external_jump_into_loop(mir, lbl_pos, head, back)
    {
        return None;
    }

    let (mut exit_jz_idx, mut l_exit) = (None, 0u16);
    for (idx, &inst) in mir.iter().enumerate().take(back).skip(head + 1) {
        match inst {
            MirInst::Label(_) | MirInst::Jump(_) | MirInst::Ret { .. } => return None,
            MirInst::JumpIfZero { target_label, .. } => {
                if exit_jz_idx.is_some() { return None; }
                exit_jz_idx = Some(idx);
                l_exit = target_label;
            }
            other if !inst_safe_for_unroll(other) => return None,
            _ => {}
        }
    }
    let jz_idx = exit_jz_idx?;
    let exit_pos = lbl_pos.get(l_exit as usize).copied().unwrap_or(usize::MAX);
    if exit_pos <= back || exit_pos == usize::MAX {
        return None;
    }

    let (cond_block, body_block) = (&mir[head + 1..jz_idx], &mir[jz_idx + 1..back]);
    let MirInst::JumpIfZero { cond_reg, .. } = mir[jz_idx] else { return None; };
    let loop_mods = collect_modified_vregs(&mir[head + 1..back]);
    let entry_consts = collect_block_entry_consts(mir, head);
    let mut cond_consts: HashMap<u16, i32> = entry_consts
        .iter()
        .filter(|(r, _)| !loop_mods.contains(r))
        .map(|(&r, &v)| (r, v))
        .collect();

    let mut cmp_inst: Option<(usize, BinaryOp, u16, u16)> = None;
    for (ci, &inst) in cond_block.iter().enumerate() {
        match inst {
            MirInst::LoadImm { dst, imm } => { cond_consts.insert(dst, imm); }
            MirInst::MoveReg { dst, src } => {
                if let Some(&v) = cond_consts.get(&src) { cond_consts.insert(dst, v); } else { cond_consts.remove(&dst); }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                if dst == cond_reg
                    && matches!(
                        op,
                        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                            | BinaryOp::ULt | BinaryOp::ULe | BinaryOp::UGt | BinaryOp::UGe
                            | BinaryOp::Ne | BinaryOp::Eq
                    )
                {
                    cmp_inst = Some((ci, op, lhs, rhs));
                }
                if let (Some(&lv), Some(&rv)) = (cond_consts.get(&lhs), cond_consts.get(&rhs)) {
                    cond_consts.insert(dst, MirVm::eval_binop(op, lv, rv));
                } else {
                    cond_consts.remove(&dst);
                }
            }
            other => {
                for d in inst_defined_vregs(other, None) { cond_consts.remove(&d); }
            }
        }
    }

    let (cmp_ci, cmp_op, lhs, rhs) = cmp_inst?;
    if cond_block[cmp_ci + 1..].iter().any(|&i| inst_defined_vregs(i, None).contains(&cond_reg)) {
        return None;
    }

    let (iv_reg, iv_is_lhs, limit_val) = if let Some(&rv) = cond_consts.get(&rhs) {
        (loop_mods.contains(&lhs) && entry_consts.contains_key(&lhs)).then_some((lhs, true, rv))?
    } else if let Some(&lv) = cond_consts.get(&lhs) {
        (loop_mods.contains(&rhs) && entry_consts.contains_key(&rhs)).then_some((rhs, false, lv))?
    } else {
        return None;
    };
    if cond_block.iter().any(|&i| inst_defined_vregs(i, None).contains(&iv_reg)) {
        return None;
    }

    let mut aff: HashMap<u16, AffVal> = HashMap::new();
    for (&r, &v) in &entry_consts {
        if !loop_mods.contains(&r) { aff.insert(r, AffVal::Const(v)); }
    }
    for (&r, &v) in &cond_consts {
        if !body_block.iter().any(|&i| inst_defined_vregs(i, None).contains(&r)) {
            aff.insert(r, AffVal::Const(v));
        }
    }
    aff.insert(iv_reg, AffVal::IvPlus(0));

    for &inst in body_block {
        match inst {
            MirInst::LoadImm { dst, imm } => { aff.insert(dst, AffVal::Const(imm)); }
            MirInst::MoveReg { dst, src } => {
                let v = aff.get(&src).copied().unwrap_or(AffVal::Unknown);
                aff.insert(dst, v);
            }
            MirInst::BinOp { op, dst, lhs: l, rhs: r } => {
                let (al, ar) = (aff.get(&l).copied().unwrap_or(AffVal::Unknown), aff.get(&r).copied().unwrap_or(AffVal::Unknown));
                let res = match (op, al, ar) {
                    (BinaryOp::Add, AffVal::IvPlus(d), AffVal::Const(c))
                    | (BinaryOp::Add, AffVal::Const(c), AffVal::IvPlus(d)) => AffVal::IvPlus(d.wrapping_add(c)),
                    (BinaryOp::Sub, AffVal::IvPlus(d), AffVal::Const(c)) => AffVal::IvPlus(d.wrapping_sub(c)),
                    (_, AffVal::Const(a), AffVal::Const(b)) => AffVal::Const(MirVm::eval_binop(op, a, b)),
                    _ => AffVal::Unknown,
                };
                aff.insert(dst, res);
            }
            other => {
                for d in inst_defined_vregs(other, None) { aff.insert(d, AffVal::Unknown); }
            }
        }
    }

    let AffVal::IvPlus(step) = aff.get(&iv_reg).copied().unwrap_or(AffVal::Unknown) else { return None; };
    if step == 0 { return None; }
    let mut cur = entry_consts.get(&iv_reg).copied()?;
    let mut iters = 0usize;
    while iters <= iter_cap {
        let (lval, rval) = if iv_is_lhs { (cur, limit_val) } else { (limit_val, cur) };
        if MirVm::eval_binop(cmp_op, lval, rval) == 0 { break; }
        cur = cur.wrapping_add(step);
        iters += 1;
    }
    if iters > iter_cap || iters * (cond_block.len() + body_block.len()) + cond_block.len() + 1 > MAX_UNROLL_EXPANDED_INSTS {
        return None;
    }
    Some((jz_idx, back, l_exit, iters))
}

fn unroll_loops_inner(mir: &[MirInst], iter_cap: usize, max_growth: usize, stats: &mut MirOptStats) -> Vec<MirInst> {
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);
    let loops = find_natural_loops(mir, &lbl_pos);
    if loops.is_empty() { return mir.to_vec(); }

    let (mut replacements, mut covered_until, mut total_len, mut net_growth) = (Vec::new(), 0usize, mir.len(), 0usize);
    for (head, back, l_head) in loops {
        if head < covered_until { continue; }
        if let Some((jz_idx, _, l_exit, iters)) = try_analyze_short_loop(mir, &lbl_pos, &lbl_refs, head, back, l_head, iter_cap) {
            let (cond_len, body_len, old_len) = (jz_idx - (head + 1), back - (jz_idx + 1), back - head + 1);
            let need_exit_jump = usize::from(mir.get(back + 1) != Some(&MirInst::Label(l_exit)));
            let new_len = iters * (cond_len + body_len) + cond_len + need_exit_jump;
            let loop_growth = new_len.saturating_sub(old_len);
            if iters > 0 && (net_growth + loop_growth > max_growth || total_len + loop_growth > MAX_FN_INSTS_AFTER_UNROLL) {
                continue;
            }
            net_growth += loop_growth;
            total_len = total_len + new_len - old_len;
            replacements.push((head, jz_idx, back, l_exit, iters));
            covered_until = back + 1;
        }
    }
    if replacements.is_empty() { return mir.to_vec(); }

    let (mut out, mut cursor) = (Vec::with_capacity(total_len + 8), 0usize);
    for (head, jz_idx, back, l_exit, iters) in replacements {
        out.extend_from_slice(&mir[cursor..head]);
        let (cond_block, body_block) = (&mir[head + 1..jz_idx], &mir[jz_idx + 1..back]);
        for _ in 0..iters {
            out.extend_from_slice(cond_block);
            out.extend_from_slice(body_block);
        }
        out.extend_from_slice(cond_block);
        if mir.get(back + 1) != Some(&MirInst::Label(l_exit)) {
            out.push(MirInst::Jump(l_exit));
        }
        stats.branches_folded += iters + 1;
        cursor = back + 1;
    }
    out.extend_from_slice(&mir[cursor..]);
    out
}

/// Strictly budget-gated short loop unrolling respecting [`OptCostBudget`].
pub(super) fn pass_short_loop_unroll_with_budget(
    mir: &[MirInst],
    budget: &OptCostBudget,
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let iter_cap = if budget.max_unroll_factor <= 1 || budget.max_fn_growth_insts == 0 { 0 } else { budget.max_unroll_factor };
    unroll_loops_inner(mir, iter_cap, budget.max_fn_growth_insts, stats)
}

/// Unrolls short loops under `OptCostBudget::release_default()` while preserving
/// zero-bloat behaviour on sample binaries and full unrolling for small pure-ALU kernels.
pub(super) fn pass_short_loop_unroll(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
    if is_pure_reg_32_fn(mir) {
        let (lbl_pos, _) = label_positions_and_refs(mir);
        if find_natural_loops(mir, &lbl_pos).len() == 1 {
            return unroll_loops_inner(mir, LEGACY_PURE_ALU_MAX_ITERS, MAX_UNROLL_EXPANDED_INSTS, stats);
        }
    }
    pass_short_loop_unroll_with_budget(mir, &OptCostBudget::release_default(), stats)
}

#[inline]
fn mark_slot_range(set: &mut HashSet<u16>, base: u16, count: u16) {
    for off in 0..count.max(1) {
        set.insert(base.saturating_add(off));
    }
}

pub(super) fn loop_memory_effects(
    slice: &[MirInst],
    ptr_offsets: &[MirPtrOffsetSpec],
) -> (bool, bool, HashSet<u16>) {
    let (mut has_opaque_mem, mut has_dyn_stack_store) = (false, false);
    let mut written_slots = HashSet::new();

    for &inst in slice {
        match inst {
            MirInst::Call { .. } | MirInst::CallIndirect { .. } | MirInst::CallExtern { .. }
            | MirInst::SysCall { .. } | MirInst::InlineAsm { .. } | MirInst::AtomicOp(_)
            | MirInst::StdRt { .. } | MirInst::SimdOp(_)
            | MirInst::Intrinsic(MirIntrinsicOp::MemCopy { .. } | MirIntrinsicOp::MemWriteBytes { .. } | MirIntrinsicOp::Abort) => {
                has_opaque_mem = true;
            }
            MirInst::FnAddr { dst_slot, .. } | MirInst::VTableAddr { dst_slot, .. }
            | MirInst::VTableLoadMethod { dst_fn_slot: dst_slot, .. } => mark_slot_range(&mut written_slots, dst_slot, 2),
            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::CopyFromPtr { dst_slot, slot_count, .. } => mark_slot_range(&mut written_slots, dst_slot, slot_count),
                MirPtrOp::LoadParamPtr { ptr_slot, .. } | MirPtrOp::AddrOfSlot { ptr_slot, .. }
                | MirPtrOp::OffsetPtr { dst_ptr_slot: ptr_slot, .. } | MirPtrOp::AddrOfVecElem { ptr_slot, .. }
                | MirPtrOp::PtrFromInt { dst_ptr_slot: ptr_slot, .. } | MirPtrOp::CopyPtrSlot { dst_ptr_slot: ptr_slot, .. } => {
                    mark_slot_range(&mut written_slots, ptr_slot, 2);
                    if matches!(pop, MirPtrOp::AddrOfSlot { .. }) { has_opaque_mem = true; }
                }
                MirPtrOp::OffsetBytes { spec_idx, .. } => {
                    if let Some(spec) = ptr_offsets.get(spec_idx as usize) {
                        mark_slot_range(&mut written_slots, spec.dst_ptr_slot, 2);
                    } else {
                        has_opaque_mem = true;
                    }
                }
                MirPtrOp::CopyToPtr { .. } | MirPtrOp::StoreToPtrBytes { .. } | MirPtrOp::StoreFloatToPtr { .. } => has_opaque_mem = true,
                MirPtrOp::StackStoreBytes { base_slot, byte_offset, width_bytes, .. } => {
                    let s0 = base_slot.saturating_add((byte_offset / 4) as u16);
                    let s1 = base_slot.saturating_add(byte_offset.saturating_add((width_bytes as u32).max(1)).div_ceil(4) as u16);
                    mark_slot_range(&mut written_slots, s0, s1.saturating_sub(s0).max(1));
                }
                MirPtrOp::LoadFromPtrBytes { .. } | MirPtrOp::LoadFloatFromPtr { .. }
                | MirPtrOp::StackLoadBytes { .. } | MirPtrOp::PtrToInt { .. } => {}
            },
            MirInst::StackStore { base_slot, has_index, .. } => {
                if has_index { has_dyn_stack_store = true; } else { written_slots.insert(base_slot); }
            }
            MirInst::StackStore64 { base_slot, has_index, .. } => {
                if has_index { has_dyn_stack_store = true; } else { mark_slot_range(&mut written_slots, base_slot, 2); }
            }
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot, has_index, is_f64, .. }) => {
                if has_index { has_dyn_stack_store = true; } else { mark_slot_range(&mut written_slots, base_slot, if is_f64 { 2 } else { 1 }); }
            }
            MirInst::VecOp(vop) => match vop {
                MirVecOp::Init { base_slot } | MirVecOp::InitStaticStr { base_slot, .. }
                | MirVecOp::Push { base_slot, .. } | MirVecOp::PushSlots { base_slot, .. }
                | MirVecOp::PushByte { base_slot, .. } | MirVecOp::AllocZero { base_slot, .. }
                | MirVecOp::Free { base_slot, .. } => mark_slot_range(&mut written_slots, base_slot, 4),
                MirVecOp::PopOption { base_slot, dst_opt_slot } => {
                    mark_slot_range(&mut written_slots, base_slot, 4);
                    mark_slot_range(&mut written_slots, dst_opt_slot, 2);
                }
                MirVecOp::GetSlots { dst_slot, stride_slots, .. } => mark_slot_range(&mut written_slots, dst_slot, stride_slots),
                _ => {}
            },
            _ => {}
        }
    }
    (has_opaque_mem, has_dyn_stack_store, written_slots)
}

/// Hoists loop-invariant instructions out of single-entry natural loops under [`OptCostBudget`].
pub(super) fn pass_licm_with_budget(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    ptr_offsets: &[MirPtrOffsetSpec],
    budget: &OptCostBudget,
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);
    let mut loops = find_natural_loops(mir, &lbl_pos);
    if loops.is_empty() { return mir.to_vec(); }
    loops.sort_by_key(|&(h, b, _)| b - h);

    let max_v = find_max_vreg(mir, call_args_pool) as usize + 1;
    let mut def_count = vec![0usize; max_v];
    for &inst in mir {
        for d in inst_defined_vregs(inst, inline_asms) { def_count[d as usize] += 1; }
    }

    let mut hoisted_mask = vec![false; mir.len()];
    let mut insert_before: HashMap<usize, Vec<MirInst>> = HashMap::new();
    let const_cap = if budget.max_fn_growth_insts == 0 { 2 } else { MAX_LICM_CONSTS_PER_LOOP };

    for (head, back, l_head) in loops {
        if lbl_refs.get(l_head as usize).copied().unwrap_or(0) != 1
            || has_external_jump_into_loop(mir, &lbl_pos, head, back)
        {
            continue;
        }
        let (has_opaque_mem, has_dyn_store, written_slots) = loop_memory_effects(&mir[head..=back], ptr_offsets);
        let mem_clean = !has_opaque_mem && !has_dyn_store;
        let mut loop_defs = HashSet::new();
        for (idx, &inst) in mir.iter().enumerate().take(back + 1).skip(head) {
            if !hoisted_mask[idx] {
                for d in inst_defined_vregs(inst, inline_asms) { loop_defs.insert(d); }
            }
        }

        let (mut const_budget, mut read_before, mut loop_hoisted) = (const_cap, vec![false; max_v], Vec::new());
        for idx in (head + 1)..back {
            let inst = mir[idx];
            if !hoisted_mask[idx] {
                let can_hoist = match inst {
                    MirInst::LoadImm { dst, .. } | MirInst::LoadImm64 { dst, .. } => {
                        if const_budget > 0 && def_count[dst as usize] == 1 && !read_before[dst as usize] {
                            const_budget -= 1;
                            true
                        } else {
                            false
                        }
                    }
                    MirInst::StackLoad { dst, base_slot, has_index: false, .. } => {
                        mem_clean && !written_slots.contains(&base_slot) && def_count[dst as usize] == 1 && !read_before[dst as usize]
                    }
                    MirInst::BinOp { op, dst, lhs, rhs }
                        if !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem) =>
                    {
                        def_count[dst as usize] == 1 && !read_before[dst as usize] && !loop_defs.contains(&lhs) && !loop_defs.contains(&rhs)
                    }
                    _ => false,
                };
                if can_hoist {
                    hoisted_mask[idx] = true;
                    for d in inst_defined_vregs(inst, inline_asms) { loop_defs.remove(&d); }
                    loop_hoisted.push(inst);
                    stats.copies_propagated += 1;
                    continue;
                }
            }
            visit_inst_uses(inst, inline_asms, call_args_pool, |u| {
                if (u as usize) < read_before.len() { read_before[u as usize] = true; }
            });
        }
        if !loop_hoisted.is_empty() {
            insert_before.entry(head).or_default().extend(loop_hoisted);
        }
    }

    if insert_before.is_empty() { return mir.to_vec(); }
    let mut out = Vec::with_capacity(mir.len() + 16);
    for (idx, &inst) in mir.iter().enumerate() {
        if let Some(pre) = insert_before.get(&idx) { out.extend_from_slice(pre); }
        if !hoisted_mask[idx] { out.push(inst); }
    }
    out
}

pub(super) fn pass_licm(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    ptr_offsets: &[MirPtrOffsetSpec],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    pass_licm_with_budget(mir, inline_asms, call_args_pool, ptr_offsets, &OptCostBudget::release_default(), stats)
}

fn is_pure_32bit_alu_inst(inst: MirInst, non32_vregs: &[bool]) -> bool {
    let is32 = |r: u16| !non32_vregs.get(r as usize).copied().unwrap_or(true);
    match inst {
        MirInst::LoadImm { dst, .. } => is32(dst),
        MirInst::MoveReg { dst, src } => is32(dst) && is32(src),
        MirInst::Select { dst, cond_reg, true_val, false_val } => is32(dst) && is32(cond_reg) && is32(true_val) && is32(false_val),
        MirInst::BinOp { op, dst, lhs, rhs } => {
            !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem) && is32(dst) && is32(lhs) && is32(rhs)
        }
        _ => false,
    }
}

fn collect_non32_vregs(
    mir: &[MirInst],
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
    reg_cap: usize,
) -> Vec<bool> {
    let mut non32 = vec![false; reg_cap];
    let mut mark = |r: u16| {
        if (r as usize) < reg_cap { non32[r as usize] = true; }
    };
    for &inst in mir {
        match inst {
            MirInst::FloatOp(fop) => {
                if let Some(d) = super::float_fold::float_op_dst(fop) {
                    if super::float_fold::float_op_gp_dst(fop).is_none() { mark(d); }
                }
                let (u1, u2) = super::float_fold::float_op_uses(fop);
                if let Some(r) = u1 {
                    if !matches!(fop, MirFloatOp::Cvt { kind, .. } if super::float_fold::cvt_src_is_gp(kind))
                        && !matches!(fop, MirFloatOp::StackLoad { .. } | MirFloatOp::StackStore { .. })
                    { mark(r); }
                }
                if let Some(r) = u2 {
                    if !matches!(fop, MirFloatOp::StackStore { .. }) { mark(r); }
                }
                if let MirFloatOp::StackStore { src, .. } = fop { mark(src); }
            }
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr { dst, .. }) => mark(dst),
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr { src, .. }) => mark(src),
            MirInst::Call { dst, arg_start, arg_count, ret_flags, .. }
            | MirInst::CallIndirect { dst, arg_start, arg_count, ret_flags, .. }
            | MirInst::CallExtern { dst, arg_start, arg_count, ret_flags, .. } => {
                if (ret_flags & (CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64)) != 0 { mark(dst); }
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if !entry.is_stack_slot() && (entry.is_fp() || entry.is_wide64()) { mark(entry.reg_or_slot); }
                }
            }
            MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } | MirInst::StackLoad64 { dst, .. } => mark(dst),
            MirInst::StackStore64 { src, .. } | MirInst::PrintInt64 { src, .. } => mark(src),
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                mark(lhs);
                mark(rhs);
                if !matches!(op, BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::ULt | BinaryOp::ULe | BinaryOp::UGt | BinaryOp::UGe) {
                    mark(dst);
                }
            }
            MirInst::IntCvt { dst, src, src_bits, dst_bits, .. } => {
                if src_bits == 64 { mark(src); }
                if dst_bits == 64 { mark(dst); }
            }
            MirInst::InlineAsm { spec_idx } => {
                if let Some(spec) = inline_asms.get(spec_idx as usize) {
                    for op in &spec.operands { mark(op.vreg); }
                }
            }
            MirInst::Intrinsic(iop) => match iop {
                MirIntrinsicOp::MemCopy { count_reg, .. } | MirIntrinsicOp::MemWriteBytes { count_reg, .. } => mark(count_reg),
                MirIntrinsicOp::BitOp { op, is_64: true, dst, src, .. } => {
                    mark(src);
                    if matches!(op, BitIntrinsicKind::Bswap | BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) { mark(dst); }
                }
                MirIntrinsicOp::BlackBox { dst, src, is_64: true } => { mark(src); mark(dst); }
                _ => {}
            },
            MirInst::StdRt { op, dst, a, b, c } => op.visit_vregs(dst, a, b, c, |r, _| mark(r)),
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for &inst in mir {
            match inst {
                MirInst::MoveReg { dst, src } if non32[src as usize] && !non32[dst as usize] => {
                    non32[dst as usize] = true;
                    changed = true;
                }
                MirInst::Select { dst, true_val, false_val, .. }
                    if (non32[true_val as usize] || non32[false_val as usize]) && !non32[dst as usize] =>
                {
                    non32[dst as usize] = true;
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed { break; }
    }
    non32
}

fn remap_branch_slice(slice: &[MirInst], next_reg: &mut u16, out: &mut Vec<MirInst>) -> HashMap<u16, u16> {
    let mut map: HashMap<u16, u16> = HashMap::new();
    let get = |r: u16, m: &HashMap<u16, u16>| m.get(&r).copied().unwrap_or(r);
    let mut def = |r: u16, m: &mut HashMap<u16, u16>| -> u16 {
        let nr = *next_reg;
        *next_reg += 1;
        m.insert(r, nr);
        nr
    };
    for &inst in slice {
        match inst {
            MirInst::LoadImm { dst, imm } => {
                let nd = def(dst, &mut map);
                out.push(MirInst::LoadImm { dst: nd, imm });
            }
            MirInst::MoveReg { dst, src } => {
                let (ns, nd) = (get(src, &map), def(dst, &mut map));
                out.push(MirInst::MoveReg { dst: nd, src: ns });
            }
            MirInst::Select { dst, cond_reg, true_val, false_val } => {
                let (nc, nt, nf, nd) = (get(cond_reg, &map), get(true_val, &map), get(false_val, &map), def(dst, &mut map));
                out.push(MirInst::Select { dst: nd, cond_reg: nc, true_val: nt, false_val: nf });
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let (nl, nr, nd) = (get(lhs, &map), get(rhs, &map), def(dst, &mut map));
                out.push(MirInst::BinOp { op, dst: nd, lhs: nl, rhs: nr });
            }
            _ => {}
        }
    }
    map
}

fn try_fold_select_diamond(
    cond_reg: u16,
    then_slice: &[MirInst],
    else_slice: Option<&[MirInst]>,
    live_at_join: &super::flat::RegBitSet,
    non32: &[bool],
    next_reg: &mut u16,
    out: &mut Vec<MirInst>,
) -> bool {
    if !then_slice.iter().all(|&x| is_pure_32bit_alu_inst(x, non32))
        || else_slice.is_some_and(|es| !es.iter().all(|&x| is_pure_32bit_alu_inst(x, non32)))
    {
        return false;
    }
    let mut live_defs = HashSet::new();
    for &x in then_slice.iter().chain(else_slice.unwrap_or(&[]).iter()) {
        for d in inst_defined_vregs(x, None) {
            if live_at_join.contains(d) { live_defs.insert(d); }
        }
    }
    if live_defs.len() != 1 { return false; }
    let out_d = *live_defs.iter().next().unwrap();
    let true_val = remap_branch_slice(then_slice, next_reg, out).get(&out_d).copied().unwrap_or(out_d);
    let false_val = else_slice
        .and_then(|es| remap_branch_slice(es, next_reg, out).get(&out_d).copied())
        .unwrap_or(out_d);
    out.push(MirInst::Select { dst: out_d, cond_reg, true_val, false_val });
    true
}

/// Converts small pure 32-bit ALU `if`/`if-else` diamonds into branchless `MirInst::Select`.
pub(super) fn pass_branchless_select(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    if mir.len() < 3 { return mir.to_vec(); }
    let max_v = find_max_vreg(mir, call_args_pool);
    if max_v >= 64_000 { return mir.to_vec(); }
    let non32 = collect_non32_vregs(mir, inline_asms.unwrap_or(&[]), call_args_pool, (max_v as usize) + 1);
    let live_out = compute_live_out(mir, inline_asms, call_args_pool);
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);

    let (mut next_reg, mut out, mut i) = (max_v.saturating_add(1), Vec::with_capacity(mir.len() + 16), 0usize);
    while i < mir.len() {
        if next_reg >= 64_000 {
            out.extend_from_slice(&mir[i..]);
            break;
        }
        if let MirInst::JumpIfZero { cond_reg, target_label } = mir[i] {
            if !non32.get(cond_reg as usize).copied().unwrap_or(true) {
                let target_pos = lbl_pos.get(target_label as usize).copied().unwrap_or(usize::MAX);
                if target_pos > i + 1 && target_pos < mir.len() {
                    if lbl_refs.get(target_label as usize).copied().unwrap_or(0) == 1 {
                        if let MirInst::Jump(l_done) = mir[target_pos - 1] {
                            let done_pos = lbl_pos.get(l_done as usize).copied().unwrap_or(usize::MAX);
                            if done_pos > target_pos && done_pos < mir.len()
                                && (target_pos - 1 - (i + 1)) <= 4 && (done_pos - (target_pos + 1)) <= 4
                                && try_fold_select_diamond(cond_reg, &mir[i + 1..target_pos - 1], Some(&mir[target_pos + 1..done_pos]), &live_out[done_pos], &non32, &mut next_reg, &mut out)
                            {
                                stats.branches_folded += 1;
                                i = done_pos;
                                continue;
                            }
                        }
                    }
                    if (target_pos - (i + 1)) <= 4
                        && try_fold_select_diamond(cond_reg, &mir[i + 1..target_pos], None, &live_out[target_pos], &non32, &mut next_reg, &mut out)
                    {
                        stats.branches_folded += 1;
                        i = target_pos;
                        continue;
                    }
                }
            }
        }
        out.push(mir[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_opt_cost_budget_gates_unroll_and_inline() {
        let loop_mir = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::LoadImm { dst: 1, imm: 8 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 3, lhs: 0, rhs: 1 },
            MirInst::JumpIfZero { cond_reg: 3, target_label: 1 },
            MirInst::StackLoad { dst: 4, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 4, rhs: 2 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 2 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ];
        let mut s1 = MirOptStats::default();
        assert_eq!(pass_short_loop_unroll(&loop_mir, &mut s1).len(), loop_mir.len());

        let mut s2 = MirOptStats::default();
        assert_eq!(pass_short_loop_unroll_with_budget(&loop_mir, &OptCostBudget::size_strict(), &mut s2).len(), loop_mir.len());

        let mut s3 = MirOptStats::default();
        let custom = OptCostBudget { max_unroll_factor: 8, max_fn_growth_insts: 64, max_inline_callee_insts: 28, vectorize_min_trip: 8 };
        let unrolled_custom = pass_short_loop_unroll_with_budget(&loop_mir, &custom, &mut s3);
        assert!(!unrolled_custom.iter().any(|i| matches!(i, MirInst::Jump(_))));

        assert!(inline_fits_cost_budget(20, 10, false, &OptCostBudget::release_default()));
        assert!(!inline_fits_cost_budget(40, 10, false, &OptCostBudget::release_default()));
        assert!(!inline_fits_cost_budget(20, 0, false, &OptCostBudget::size_strict()));
    }
}
